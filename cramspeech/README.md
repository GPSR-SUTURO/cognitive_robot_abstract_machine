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
- Each episode has one of four query strategies: one query per turn, all lookups the instruction
  allows in one turn, queries with every condition the instruction gives, or a first query that
  finds nothing. The model sees that mistake but does not learn to write it.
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

Fine-tuning takes three steps. The first two run in the workspace environment, the last in an
environment with [Unsloth](https://github.com/unslothai/unsloth):

```bash
# 1. The unchanged base model asks and answers general questions, 150 by default.
gpsr-general-chat --model-path qwen2.5-3b-instruct-q4_k_m.gguf --output-path general_chats.jsonl

# 2. The oracle conversations of the first 500 training episodes plus 15% general chats.
gpsr-training-chats --dataset-directory data/gpsr_planner_dataset \
    --general-chat-path general_chats.jsonl --output-path chats.jsonl

# 3. QLoRA for 200 steps, then GGUF.
export PYTHONPATH=$PWD/krrood/krrood-core/src:$PWD/krrood/krrood-eql/src:$PWD/krrood/krrood-serialization/src:$PWD/krrood/krrood-rustworkx-utils/src:$PWD/cramspeech/src
HIP_VISIBLE_DEVICES=0 ~/.envs/unsloth/bin/python -m cramspeech.plan_training.sft \
    --chat-path chats.jsonl --run-directory runs/compact_room_lines
```

Reinforcement learning then improves the fine-tuned model with Dr. GRPO. In `conversation`
mode the model plans four times per episode, asks for the world itself and gets the real
answers. Each conversation is rewarded by running its plan on the truth of the world, as
`gpsr-evaluate` does. Only the tokens the model wrote are learned:

```bash
# 4. Dr. GRPO for 200 steps on training episodes 500 to 1499, from the fine-tuned adapter.
export PYTHONPATH=$PYTHONPATH:$PWD/krrood/krrood-ontomatic/src:$PWD/krrood/krrood-code-generation/src
HIP_VISIBLE_DEVICES=0 ~/.envs/unsloth/bin/python -m cramspeech.plan_training.rl conversation \
    --dataset-directory data/gpsr_planner_dataset \
    --adapter-directory runs/compact_room_lines/lora_adapter --run-directory runs/grpo
```

- `plan_turn` mode instead reinforces only the plan after the queries and answers of the
  oracle, from the file `gpsr-plan-turn-tasks` writes. It teaches the model to stop asking, so
  `conversation` is the mode to use.
- The world query tool needs `rdflib` and `inflection` in the Unsloth environment.
- Models trained on the former world query tool, with its arguments `query` and `location` and
  its `--query-signature` and `--response-format` flags, have to be fine-tuned again.
- The model learns only the assistant turns: the instruction, the tool answers and the general
  questions are masked out of the loss.
- To see whether the model learns the chats by heart, write chats of the validation split with
  `gpsr-training-chats --split validation --general-chat-share 0` and pass them to the
  fine-tuning as `--validation-chat-path`. The run then measures their loss every 50 steps and
  keeps the adapter of the lowest one.
- `--help` lists every setting. The run writes `lora_adapter/`, `tensorboard/`, `summary.json`
  and the GGUF file in `merged_model_gguf/`. The run directory must not exist yet.
- Unsloth is not part of the CRAM workspace, because it pins older versions of `transformers`
  and `huggingface-hub`. Its environment needs Unsloth, TRL, PEFT, `datasets`, PyTorch,
  TensorBoard, and `inflect`, `lemminflect`, `ordered-set` and `rustworkx` for the plan dataset.
- On an AMD graphics card, `HIP_VISIBLE_DEVICES` selects the card ROCm trains on.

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
