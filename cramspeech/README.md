# cramspeech

Speech recognition for CRAM. cramspeech listens to a microphone, finds where somebody spoke and
paused, and transcribes each utterance with [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
A trained language model then turns a heard instruction into plans.

```
Microphone ──blocks──▶ SpeechDetector ──utterance──▶ WhisperTranscriber ──▶ Transcript ──▶ PlanModel
 (sounddevice)          (Silero voice activity)       (faster-whisper)                     (llama.cpp)
└──────────────────────────── SpeechRecognizer ─────────────────────────────┘
```

`SpeechRecognizer` connects the microphone, the detector and the transcriber. `BackgroundListener`
runs it in a thread while a plan goes on. Everything is plain Python and needs no ROS.

## Installation

From the repository root:

```bash
sudo apt install libportaudio2                     # the audio library sounddevice needs
uv sync --extra speech --active --inexact          # --inexact keeps what is already installed
```

The Whisper model is downloaded from Hugging Face on the first transcription and cached in
`~/.cache/huggingface/hub` (`small` is about 480 MB). To fetch it beforehand:

```bash
python -c "import faster_whisper; faster_whisper.download_model('small')"
```

## Quick start

```python
from cramspeech.microphone import InputDevice
from cramspeech.speech_recognizer import SpeechRecognizer

for device in InputDevice.list_available():        # the default input is starred
    print(device)

recognizer = SpeechRecognizer()                    # the default input and Whisper settings
print(recognizer.hear_next_utterance(timeout=10.0).text)
```

## Three ways to listen

| Call | Returns | Use it for |
|---|---|---|
| `hear(duration=5.0)` | what was said in the next 5 s | a fixed recording window |
| `hear_next_utterance(timeout=10.0)` | the first utterance, once its speaker paused | asking one question and waiting for the answer |
| `hear_utterances(stop_requested=event)` | every utterance with words in it, as it ends | listening continuously |

```python
for transcript in recognizer.hear_utterances():    # until you break out of the loop
    print(transcript.text)
    if "goodbye" in transcript.text.lower():
        break                                      # releases the microphone
```

`hear_next_utterance` waits *timeout* seconds for speech to start, and hears speech that has
started to its end.

## Listening in a demo

A CRAM demo runs its plan with `run()`, which returns once the robot is done.
`BackgroundListener` keeps listening meanwhile, in a thread of its own, while its `with`
statement runs, and keeps every sentence until the demo takes it. In `coraplex/demos/coraplex_hsr_mujoco_demo`, next to `demo.py`:

```python
from demo import MilkTransportDemonstration

from cramspeech.speech_recognizer import BackgroundListener, SpeechRecognizer
from cramspeech.transcription import WhisperTranscriber

recognizer = SpeechRecognizer(transcriber=WhisperTranscriber(hotwords=["milk", "table"]))
print(recognizer.hear_next_utterance(timeout=30.0).text)   # "Bring the milk to the table."

with BackgroundListener(recognizer=recognizer) as listener:   # hears the operator meanwhile
    MilkTransportDemonstration().run()
    for transcript in listener.take_heard_sentences():          # also while the plan runs
        print("Said during the transport:", transcript.text)
```

Leaving the `with` statement stops listening at the next block, also during silence, and releases
the microphone, also when the plan fails. When the microphone stops delivering audio, for
example because it was unplugged, `take_heard_sentences` raises `MicrophoneStopped` once every
sentence heard before was taken, and leaving the `with` statement raises it too. A listener
that already listens refuses to be entered again with `AlreadyListening`.

Without the thread, pass a `threading.Event` to `hear_utterances(stop_requested=event)` and set
it from another thread. Listening ends at the next block, after a transcription under way.

## Not hearing the robot itself

Wrap everything the robot says in `recognizer.microphone.mute()`. Audio recorded meanwhile is
dropped, together with the block of `block_duration` that was being recorded when the mute
ended, and with an utterance that was under way when the mute began, also when the recognizer is
still busy with an earlier utterance. Mutes may overlap, also from several threads, and the
microphone stays muted until the last one ends. A recording of `hear(duration=...)` that
overlaps a mute is silence:

```python
with recognizer.microphone.mute():
    say_on_the_robot("I see a cup and two bottles.")
    wait_until_spoken()
```

On the HSR the sentence goes to `/talk_request` as a `tmc_voice_msgs/msg/Voice`. The robot reports
no end of speaking, so wait inside the mute until the sentence is over.

## Changing the parameters of the pipeline

Every part is a dataclass, so a parameter is a keyword argument where the part is created. A
part left out gets its defaults, so `SpeechRecognizer(detector=SpeechDetector(pause_duration=0.7))`
changes only the pause and keeps the default microphone and Whisper settings. Set
`model_size` and `compute_type` before the first transcription: Whisper is loaded once, then, with
those two. Every other setting is read each time it is used.

```python
from cramspeech.microphone import Microphone
from cramspeech.speech_detection import SpeechDetector
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import (
    WhisperComputeType,
    WhisperLanguage,
    WhisperModelSize,
    WhisperTranscriber,
)

recognizer = SpeechRecognizer(
    microphone=Microphone(device="ReSpeaker"),
    transcriber=WhisperTranscriber(
        model_size=WhisperModelSize.BASE,          # faster than small, less accurate
        language=WhisperLanguage.GERMAN,
        beam_size=5,
        compute_type=WhisperComputeType.FLOAT16,   # on a graphics card
        hotwords=["Toya", "dishwasher tab"],
    ),
    detector=SpeechDetector(
        speech_threshold=0.7,                      # a noisy room
        pause_duration=0.7,                        # answer sooner after the speaker stops
    ),
    block_duration=0.25,
)
```

### Microphone

| Parameter | Default | Meaning |
|---|---|---|
| `device` | `None`, the system's default input | index, or any unique part of the name `InputDevice.list_available()` shows |
| `device_sample_rate` | `None`, records at the rate asked for | a multiple of the rate asked for, such as `48000` for 16 kHz audio. Set it when recording fails with `Invalid sample rate`, as on many onboard sound cards that only record at 44.1 or 48 kHz |

### Speech detection (`SpeechDetector`)

| Parameter | Default | Meaning | Change it when |
|---|---|---|---|
| `speech_threshold` | `0.6` | Silero score from which a frame counts as speech, 0 to 1 | noise is taken for speech (raise) or quiet speakers are missed (lower) |
| `pause_duration` | `1.5` s | silence that ends an utterance | replies come too late (lower) or speakers get cut off mid-sentence (raise) |
| `kept_before_speech` | `0.4` s | audio kept before the first speech, so the first word is not clipped | first words go missing (raise) |
| `maximum_duration` | `30.0` s | longest utterance, longer speech is cut there | long instructions get cut (raise) |

### Transcription (`WhisperTranscriber`)

| Parameter | Default | Meaning | Change it when |
|---|---|---|---|
| `model_size` | `SMALL` | `TINY`, `BASE` or `SMALL` | transcription is too slow (smaller) |
| `language` | `ENGLISH` | `ENGLISH` or `GERMAN` | the speakers use the other language |
| `beam_size` | `8` | candidate transcriptions kept while decoding | transcription is too slow (lower, `1` is fastest) |
| `compute_type` | `INT8` | `INT8` (CPU), `FLOAT16` (graphics card), `FLOAT32` (most accurate, slowest) | Whisper runs on a graphics card |
| `hotwords` | none | words and phrases the speech is likely to hold | names or objects are heard as similar words |

faster-whisper keeps only the first 223 [tokens](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py)
of the hotwords (see `get_prompt`), half of Whisper's context of 448 tokens, and drops the rest
without warning. With its comma an English word takes about 2 tokens and a German compound up to
6, so about 90 English or 40 German hotwords fit. List the most important ones first, and keep to
the words the current task expects: hotwords make Whisper prefer a word, they do not guarantee
it. To count the tokens of a list:

```python
transcriber = WhisperTranscriber(hotwords=["Toya", "dishwasher tab"])
hotwords = " " + ", ".join(transcriber.hotwords)
print(len(transcriber.model.hf_tokenizer.encode(hotwords, add_special_tokens=False).ids))
```

Whisper runs on a graphics card by itself when faster-whisper finds one, and on the CPU otherwise.

### Listening (`SpeechRecognizer`)

| Parameter | Default | Meaning |
|---|---|---|
| `block_duration` | `0.25` s | audio between two searches for a finished utterance. It is also how fast a stop takes effect |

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

## Introductions

`cramspeech.inference.introduction_model.IntroductionModel` reads a guest's name and favourite
drink from an answer. It downloads its model from Hugging Face on first use
(`Qwen/Qwen2.5-1.5B-Instruct-GGUF`, about 1 GB) into `~/.cache/huggingface/hub`, so it never
lands in the repository. It knows the drinks in
[`known_drinks.csv`](src/cramspeech/inference/resources/known_drinks.csv) and writes them as
spelled there, and it accepts any other drink too.

The [human-robot interaction demo](demo/human_robot_interaction/README.md) uses it: Toya
welcomes guests and introduces them to each other, speaking through the robot over ROS.

## Testing on a laptop

`cramspeech.piper.Speaker` says sentences on the laptop with a [Piper](https://github.com/OHF-Voice/piper1-gpl)
voice, the engine the HSR speaks with, so answers and self-hearing can be tried without the
robot. It is for testing only: on the robot, speak through its speech node.
The demo in `demo/demo.py` puts it together: Toya asks, hears the answer with hotwords while it
mutes itself, and compares runs without hotwords and without muting.

Install Piper, which runs as its own program, with:

```bash
uv tool install piper-tts                          # puts the program `piper` on the PATH
```

```python
from cramspeech.piper import PiperVoice, Speaker

speaker = Speaker()                                # Toya's voice, `PiperVoice.JENNY`
# speaker = Speaker(voice=PiperVoice.RYAN)         # an American man
with recognizer.microphone.mute():
    speaker.say(text="Hello, I am Toya.")          # returns once the sentence was played
```

A voice downloads into `~/.cache/huggingface/hub` on first use, like the Whisper models, and
is not downloaded again. Each voice has its own license, in its `MODEL_CARD` in
[`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices). Jenny allows commercial use
and asks to be credited as "Jenny (Dioco)" wherever it speaks. Ryan is CC BY-NC-SA 4.0, for non-commercial use only.

The tests replace the microphone, the models and Piper with stand-ins, so they need no audio
hardware or download. From the repository root:

```bash
CRAM_ORM_BUILD=never python -m pytest test/cramspeech_test --confcutdir=test/cramspeech_test
```

## Errors

| Exception | Raised when |
|---|---|
| `NothingHeard` | nobody starts speaking within the timeout of `hear_next_utterance` |
| `MicrophoneStopped` | the input device stops delivering audio, for example when it is unplugged |
| `SampleRateMismatch` | a recording reaches a model at a sample rate the model does not take |
| `AlreadyListening` | a `BackgroundListener` that already listens is entered again |
| `PiperNotInstalled` | `Speaker.say` finds no `piper` program on the `PATH` |

They all live in `cramspeech.exceptions`.
