# AERSP597 Advanced Air Mobility - Modeling / Simulation

This is the repository for the dynamic simulation used by the AAM simulation and control group. Python runs the vehicle dynamics and controllers, and AirSim / Unreal Engine is used for visualization.

## Setup

The visualization only runs on Windows, and Python should be version 3.10.11.

1. Clone the repo and make sure the `PAVv2` and `airsim` folders are in the root.
2. Run `dev-setup.py` once. It creates a virtual environment (`.venv`) and installs the dependencies.
3. Run `main.py` from the root using the `.venv` interpreter.

## Running the simulation

Everything you need to change is at the top of the main section in `main.py`:

| Setting | Description |
| --- | --- |
| `INPUT_TYPE` | `keyboard`, `joysticks`, `xbox`, `xbox_standard`, `xbox_trigger_up`, or `ps5` |
| `CONTROL_TYPE` | `rate`, `angle`, `velocity`, `position`, or `turn_cordination_nmpc` |
| `gains_file` | Text file with the controller gains and limits |
| `froude_scale` | Froude scale applied to the gains and limits (`None` for no scaling) |

Runs are saved to the `Logs` folder and can be plotted with `Logs/Log_Plots.py`.

## Code layout

* **Vehicle**: Represents the vehicle (EOMs, motor mixing, aero, mass properties). Masses and part positions are read from `Vehicle_Mass_Properties.csv`.
* **Controller**: Reads the gains file and runs the selected controller. Each PID loop (rate, angle, velocity, position) is its own function, and the controllers combine them, so no PID loop is written twice.
* **Environment**: Handles communication with AirSim and the camera views.
* **InputDevice**: Parent class for all of the input types, so switching between a keyboard and an Xbox controller is seamless.
* **Froude_Scaling**: Scales the controller gains and limits.
* **Utilities**: Common math and helper functions.

## Controllers

| Controller | What the pilot commands |
| --- | --- |
| Rate | Roll, pitch, and yaw rates, and vertical acceleration |
| Angle | Roll and pitch angles, yaw rate, and vertical velocity |
| Velocity | Forward, sideways, and vertical velocity, and yaw rate |
| Position | Same as velocity, but holds position when the sticks are released |
| Turn coordination (NMPC) | Same as position, but uses a nonlinear MPC to fly coordinated turns at speed |

## Adding a control layout

To change the button mapping, copy one of the files in `src/Inputs`, edit the mapping, and add it to `input_classes` in `main.py`. See `XboxControllerStandard` and `XboxControllerTriggerUp` for an example.

## Documentation

* PowerPoint to explain the git repo
* Excel sheet for one time calculations
* Overleaf document (not in the repo) to explain the repo in detail

## Contributors

* Spring 2022: Blaise Konzel, Rahul Emani, Bianca Gonzalez, Ani Perumalla
* Fall 2022: Bhaskar Mukherjee, Ani Perumalla, Dario Zimmerschied
* Spring 2023: Ani Perumalla, Dario Zimmerschied, Arthur Melo Cruz, Ian Maul, Bhaskar Mukherjee
* Fall 2023: Arthur Melo Cruz, Ani Perumalla
* Spring 2024: Jimmy Bennink, Michael Kramer
* Spring 2025:
* Fall 2025:
* Fall 2026: Mark Yazemboski, Anja Vogel, Maxwell Palamarchuk, Utku Hafizoglu, Sean Magilton
