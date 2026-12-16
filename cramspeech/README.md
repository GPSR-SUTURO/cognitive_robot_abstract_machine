# cramspeech

Speech for CRAM. It listens to a microphone, finds where somebody spoke and paused
with the Silero voice activity model, and transcribes each utterance with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). The command `nlp-listen` publishes
every heard sentence on ROS, and `PlanModel` turns a heard instruction into plans.

## Listening on ROS

```bash
source /opt/ros/jazzy/setup.bash   # rclpy and std_msgs come from the ROS installation
nlp-listen --list-devices          # the input devices, the default one starred
nlp-listen --device <name>         # any unique part of a listed name
nlp-listen --echo                  # the robot also says every heard sentence back
```

`nlp-listen` listens from its start until it is stopped with Ctrl+C or SIGTERM. Each utterance
it heard words in goes out as a `std_msgs/String`:

| Topic | For | Published |
|---|---|---|
| `whisper_out` | anyone who acts on what was said | always |
| `/tts_text` | the robot's `tts_node`, which says the sentence back | only with `--echo` |

Options: `--model-size` (`tiny`, `base`, `small`, default `small`), `--compute-type`
(`int8`, `float16`, `float32`, default `int8`) and `--language` (`en`, `de`, default `en`).
`nlp-listen --help` lists them.

## From Python

```python
from cramspeech.microphone import Microphone
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import WhisperTranscriber

recognizer = SpeechRecognizer(microphone=Microphone(device=6), transcriber=WhisperTranscriber())

print(recognizer.hear(duration=5.0).text)                # records for 5 s
print(recognizer.hear_next_utterance(timeout=10.0).text) # waits for one utterance
for transcript in recognizer.hear_utterances():          # every utterance, until you stop
    print(transcript.text)
```

`hear_next_utterance` raises `NothingHeard` when nobody starts speaking within the timeout. All
listening raises `MicrophoneStopped` when the device stops delivering audio.

## Plans from an instruction

`PlanModel` turns a spoken instruction into a plan with a language model in GGUF format, run by
[llama.cpp](https://github.com/ggml-org/llama.cpp). Before it names a room or a place, the model
looks it up with the world query tool, which takes one EQL query such as
`query_world(eql="an(entity(item).where(contains(item.names, 'apple')))")`:

```python
from pathlib import Path

from cramspeech.inference.plan_model import PlanModel
from cramspeech.inference.world_reader import WorldGraphReader
from cramspeech.planning_core.exceptions import PlanLanguageError

plan_model = PlanModel(model_path=Path("plan-q4.gguf"))
snapshot = WorldGraphReader(world=world).read_snapshot(world_identifier="arena")

transcript = recognizer.hear_next_utterance(timeout=10.0)
conversation = plan_model.plan_instruction(
    instruction=transcript.text,
    snapshot=snapshot,  # the world, what stands open, and where the robot is and what it holds
)
if isinstance(conversation, PlanLanguageError):  # a turn was cut off
    raise conversation
for exchange in conversation.exchanges:          # what the model looked up
    print(exchange.turn.queries, exchange.responses)
print(conversation.plan_turn.plan.to_python_text())
```

- `WorldGraphReader` needs the extra `world`. The world has to hold exactly one robot. Furniture
  counts as open once one of its doors or drawers is almost fully open
  (`minimum_opening_ratio`), and the model only reads `[open]` or `[closed]`.
- An answer about objects ends with what the robot holds, such as `holding: cup_1`.
- Each turn is held by a grammar to calls of the world query tool or a plan in the plan
  language. A plan names only the robot location and the rooms, places and objects an answer
  showed, and may name any object by its word.
- After `maximum_query_turn_count` turns of queries, the model has to give the plan.
- The model is loaded on the first instruction and then kept.
- A turn that reaches `maximum_turn_token_count` is cut off, and `plan_instruction` returns why
  its text is no tool call and no plan instead of the conversation.

## Training data

`gpsr-export-dataset` draws GPSR instructions in ProcTHOR houses and on the CRAM maps
`KitchenEnvironment` and `ApartmentEnvironment`, plans each with A*, and writes one episode per
line: the world, the instruction with its goal and plan, and the conversation of a planner that
looks up every location before it names it.

```bash
gpsr-export-dataset --archive-directory data/procthor_houses/_archives \
    --output-directory data/gpsr_planner_dataset --seed 0 --workers 8
```

- It writes `train` (8000 episodes), `validation` (400), `test` (400) and `out_of_distribution`
  (250, the two CRAM maps), each as `<split>.jsonl`, and the frozen `benchmark.jsonl`: 200
  episodes in validation houses of its own and 50 on the CRAM maps. `manifest.json` holds, per
  split, the SHA-256 digest of the file and counts of episodes, distinct sentences, command
  families, situations, styles, query strategies and queries.
- A query uses only words the model has read: the instruction, the robot location and the
  answers so far, or the fixed capabilities of a place. A refusal comes after the planner looked.
- The queries first ask for every object, room and place the instruction names, in its order and
  whether or not the map is right, since a model cannot know that before it has asked. Then they
  ask for what else the plan needs. No conversation has more than 8 turns of queries.
- A plan goes to the operator before it hands over or says anything to them, since nothing tells
  the model where they are.
- Each episode has one of four query strategies: one query per turn, all lookups the instruction
  allows in one turn, queries for a place in the room the instruction names, or a first query
  that finds nothing. The model sees that mistake but does not learn to write it.
- No house and no instruction is in two splits. The same seed writes the same bytes, whatever
  `--workers` is: the splits are drawn in shards of 100 episodes, which the workers share.
- `--preview 5` logs five training conversations and writes nothing.
- It needs the extra `world`. Reading the files back with `TaskBundle.read_json_lines` does not.

## Evaluation

`InteractiveEpisodeEvaluator` lets a planner plan the episodes of a split with the world query
tool and runs each plan on the truth of its world. `GeneralQuestionSuite` asks 30 questions
without the planning header, to show whether training made the model forget what it knew:

```python
from pathlib import Path

from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_dataset.dataset import TaskBundle
from cramspeech.plan_training.evaluation import (
    GeneralQuestionSuite,
    InteractiveEpisodeEvaluator,
)

plan_model = PlanModel(model_path=Path("plan-q4.gguf"))
episodes = TaskBundle.read_json_lines(path=Path("data/gpsr_planner_dataset/benchmark.jsonl"))
summary = InteractiveEpisodeEvaluator(planner=plan_model).evaluate_episodes(episodes=episodes)
print(summary.goal_success_share, summary.mean_reward, summary.mean_query_count)
print(GeneralQuestionSuite.from_resource().measure_correct_share(answerer=plan_model))
```

- A plan may name a room, place or object identifier only where the robot stands or after an
  answer showed it.
- A plan may make as many queries as the oracle conversation of its episode without losing reward.
- `gpsr-evaluate` does the same for a GGUF file and writes the result as JSON.

## Training

Fine-tuning takes three steps. The first two run in the workspace environment and write the files
the third one needs:

```bash
mkdir -p ~/gpsr_training

# 1. The unchanged base model asks and answers general questions.
gpsr-general-chat --model-path qwen2.5-3b-instruct-q4_k_m.gguf --chat-count 800 \
    --output-path ~/gpsr_training/general_chats.jsonl

# 2. The oracle conversations of 4500 training episodes plus 15% general chats, and the
#    conversations of the validation split.
gpsr-training-chats --dataset-directory data/gpsr_planner_dataset \
    --general-chat-path ~/gpsr_training/general_chats.jsonl \
    --output-path ~/gpsr_training/chats.jsonl
gpsr-training-chats --dataset-directory data/gpsr_planner_dataset --split validation \
    --episode-count 400 --general-chat-share 0 \
    --general-chat-path ~/gpsr_training/general_chats.jsonl \
    --output-path ~/gpsr_training/validation_chats.jsonl
```

The third step can run on another computer. It needs this repository, the two files of chats,
[uv](https://docs.astral.sh/uv), a graphics card of NVIDIA or AMD with a working driver, and
about 40 GB of free disk space:

```bash
# 3. Once, from the repository root: uv finds the NVIDIA card and installs the PyTorch for it.
uv venv --python 3.12 --seed ~/gpsr_training/environment
source ~/gpsr_training/environment/bin/activate
uv pip install --torch-backend auto -r cramspeech/training_requirements.in
uv pip install --no-deps -e cramspeech

# 4. QLoRA for at most 1320 steps, which is about two passes over the chats, then GGUF.
cd ~/gpsr_training
source environment/bin/activate
python -m cramspeech.plan_training.sft
```

It reads `chats.jsonl` and `validation_chats.jsonl` in the current folder and writes `fine_tuning/`.
Every setting has a default, and `--help` lists them.

- Three things keep the model from learning the chats by heart. Every 100 steps the run measures the
  loss on the validation chats, which the model never learns. It stops after three measurements
  without a lower loss, and it saves the adapter of the lowest one, not the last one. LoRA dropout
  and weight decay also hold it back.
- For an AMD card, install with `--torch-backend rocm7.2` and
  `--override <(printf "%s\n" "triton; sys_platform == 'never'" "xformers; sys_platform == 'never'")`,
  since those two packages only work with CUDA.
- The run detects the graphics card. On NVIDIA, Unsloth chooses the fastest way to batch the
  chats. On AMD, batches are padded, since the other way crashes on ROCm.
- Add `--maximum-step-count 20 --run-directory trial_run --no-export-gguf` for a trial run of a few
  minutes.
- If the card runs out of memory, use `--training-batch-size 2 --gradient-accumulation-steps 4`,
  which learns the same number of chats per step.
- A chat longer than `--maximum-sequence-length` is left out, never cut. The log says how many were.

Measure the model in the workspace environment. The result counts why plans fail and how often
each kind of episode succeeds, and lists every failed episode with the expected plan:

```bash
gpsr-evaluate --dataset-directory data/gpsr_planner_dataset --split validation \
    --model-path fine_tuning/merged_model_gguf/Qwen2.5-3B-Instruct.Q4_K_M.gguf \
    --output-path evaluation.json
```

Reinforcement learning (GRPO) then improves the fine-tuned model. The model plans every episode four
times, asks for the world itself and gets the real answers. Each conversation is rewarded by running
its plan on the truth of the world, as `gpsr-evaluate` does, and the better ones of the four become
more likely. A plan whose step cannot run gets partial credit for the commands it finished before,
but less than any plan that runs to its end. Only the tokens the model wrote are learned:

```bash
# 5. At most 200 steps on training episodes 4500 to 5499, which fine-tuning did not use. The dataset
#    has to be in the same folder, as gpsr_planner_dataset/.
python -m cramspeech.plan_training.rl
```

It starts from `fine_tuning/lora_adapter` and writes `reinforcement/`.

- Before the first step and every 50 steps, the model plans 200 validation episodes. The run stops
  after two measurements without a higher reward and saves the adapter of the highest one.
  `validation_values` in `summary.json` starts with the fine-tuned model, so compare the others to
  it: if none is higher, keep the fine-tuned model.
- `--policy-loss grpo` takes the original GRPO loss instead of the one of Dr. GRPO. The original one
  favours short conversations.
- `--oracle-writes-queries` reinforces only the plan after the queries and answers of the oracle. It
  teaches the model to stop asking, so leave it off.
- Models trained on the former world query tool, with its arguments `query` and `location` and
  its `--query-signature` and `--response-format` flags, have to be fine-tuned again.
- The model learns only the assistant turns: the instruction, the tool answers and the general
  questions are masked out of the loss.
- A run writes `lora_adapter/`, `tensorboard/`, `summary.json`
  and the GGUF file in `merged_model_gguf/`. The run directory must not exist yet.
- Unsloth is not part of the CRAM workspace, because it pins older versions of `transformers`
  and `huggingface-hub`.
- If the processor has an AMD graphics chip of its own, set `HIP_VISIBLE_DEVICES=0` so that ROCm
  trains on the graphics card alone.

## Setup

- `cramspeech` is not part of a plain `uv sync`. Install it from the repository root with
  `uv sync --extra speech --active --inexact`, where `--inexact` keeps what is already installed.
- `PlanModel` runs on llama-cpp-python, which the CRAM workspace already installs for robokudo.
- The microphone is read through [sounddevice](https://python-sounddevice.readthedocs.io), which
  needs the PortAudio library on Linux: `sudo apt install libportaudio2`.
- `nlp-listen --list-devices` (or `InputDevice.list_available()`) lists the input devices. Pass an
  index or a unique part of a name as `Microphone(device=...)` or `nlp-listen --device ...`.
- The Whisper model is downloaded from Hugging Face on the first transcription, not at install
  time, and cached in `~/.cache/huggingface/hub` (`small` is about 480 MB). To fetch it
  beforehand: `python -c "import faster_whisper; faster_whisper.download_model('small')"`.
- `nlp-listen` needs a sourced ROS 2 installation. The Python API works without ROS.
- As installed, llama-cpp-python runs `PlanModel` on the CPU. With an AMD graphics card, build
  it with Vulkan, which needs `sudo apt install glslc spirv-headers libvulkan-dev`:

  ```bash
  CMAKE_ARGS="-DGGML_VULKAN=on" uv sync --extra speech --active --inexact \
      --reinstall-package llama-cpp-python --no-cache
  ```

  Set `GGML_VK_VISIBLE_DEVICES=0` if the computer also has a graphics chip in its processor,
  so the model runs on the graphics card alone.
- On a laptop with an NVIDIA graphics card and the CUDA toolkit, rebuild llama-cpp-python once
  with CUDA switched on, and the model runs on the graphics card from then on:

  ```bash
  CMAKE_ARGS="-DGGML_CUDA=on" uv sync --extra speech --active --inexact \
      --reinstall-package llama-cpp-python --no-cache
  ```

  Run it again whenever llama-cpp-python is updated, since a new version is built for the CPU
  again. `PlanModel` needs no setting for any build: `ComputeDevice.GPU`, the default, uses the
  graphics card when the build has CUDA or Vulkan and the CPU otherwise.
