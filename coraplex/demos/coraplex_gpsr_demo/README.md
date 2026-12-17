# GPSR: carrying out spoken instructions

An operator tells the HSR what to do, such as "Bring me the milk." The robot turns the
instruction into a plan and carries it out step by step.

| File | What it holds |
|---|---|
| `demo.py` | `GpsrDemonstration`, the `RobotDemonstration` that runs in simulation |
| `real_demo.py` | `RealGpsrDemonstration`, the same on the real HSR |
| `step_mapper.py` | `StepMapper`, which turns the steps of a plan into coraplex actions |

| | `demo.py` | `real_demo.py` |
|---|---|---|
| World | `KitchenEnvironment`, simulated kinematically | laser map `apartment_master1_e57` |
| Driving | Giskard's controller, in real time | the lab's Pumas navigation |
| Finding objects | the world model | RoboKudo |
| Speaking | the sentences are logged | the HSR's speech engine |

## Starting it

Run this from this folder, in the Python environment of the repository:

```
python demo.py
```

The plan model (1.9 GB) is downloaded on the first run.

## What to say

1. Wait until the robot has driven to the operator and logs "What can I do for you?".
2. Say "Bring me the cup from the desk." The desk is the table beside the entry door.
3. Pause for about two seconds, so that it counts as an instruction of its own.
4. Say "Tell me how many objects are on the cooking table in the bedroom." A bowl, milk and
   cereal stand there.

The robot starts after 5 s of silence (`pause_after_instructions`) and carries out
everything it heard together. Then it drives back to the operator and asks again. It ends
after 60 s without an instruction (`listening_timeout`). It does not listen while it acts.

Name the furniture as the world does. The model does not know which table is "next to the
door".

To start with written instructions instead, run:

```
python -c 'import demo; demo.main(instructions=["Bring me the cup from the desk.", "Tell me how many objects are on the cooking table in the bedroom."])'
```

## What happens

1. **Listening.** cramspeech's `SpeechRecognizer` writes down what the operator says. The
   names of the objects, furniture and rooms are its hotwords.
2. **Planning.** cramspeech's `PlanModel` looks things up in the world and writes a plan for
   each instruction.
3. **Ordering.** `RoomVisitPlanner` puts the steps of all plans into as few room visits as
   possible, and keeps the order within each command. It counts room visits, not meters, and
   does not know that the HSR holds only one object at a time. Say at most one instruction
   that fetches something before each pause of 5 s.
4. **Acting.** `StepMapper` turns each step into coraplex actions once the step before it is
   done, so they fit the world as it is then.

| Plan step | Actions |
|---|---|
| `navigate` | `GetReadyToDriveAction`, `ParkArmsAction`, `PathPlanningNavigateAction` |
| `find` | `SearchRoomAction` or `SearchSurfaceAction` |
| `pick_up` | `MoveAndPickUpAction` |
| `place` | `MoveAndPlaceAction` |
| `give` | the drive to the operator, then `PlaceAction` in simulation, or holding the object out and letting go after 5 s on the real robot |
| `count` | `ParkArmsAction`, the objects are counted in the world model, without looking |
| `say` | `TalkAction` |

The robot says so when it cannot carry out a step.

`DrivingPlanExecutor` moves the simulated robot at its speed limits in real time, and turns
the base towards each goal before it drives there. Without it, the simulation puts the base
at its goals in one step.

## Placing the objects

The real room has to look like the scene of `GpsrDemonstration`:

| What | Where |
|---|---|
| Cup | desk, in the middle, upright |
| Bowl, milk, cereal | cooking table, in a row along its middle, 43, 87 and 131 cm from the left edge as seen from the front |
| Operator | at x = 4.63, y = -1.135 on the map, facing the kitchen |

With RoboKudo, the cup may stand elsewhere on the desk, since `find` corrects its position.
Let the robot see only one cup. Without RoboKudo, the cup has to stand within about 2 cm of
the middle.

RoboKudo reports the middle of an object. Give a mesh whose origin lies elsewhere an
`origin` in `SceneFile.object_specification`, as the cup has.

## On the real robot

1. Start AMCL and Pumas on `apartment_master1_e57`.
2. Start Giskard fresh from this checkout, with the workspace of `tmc_voice_msgs` sourced.
   Giskard runs the actions, so it has to know `SaySentence`.
3. Check with `ros2 action info /talk_request_action` that only one server says the
   sentences. With two, the robot may listen while it still speaks.
4. Run `python real_demo.py` from this folder and speak, as in simulation.

`find` looks for the objects with RoboKudo. `real_demo.main(perceives=False)` trusts the
scene about them instead.

The robot does not feel whether the operator took hold of what it gives.
