# RobAuditor-ERS: Canister Recovery Simulation

This README is for a new developer running the canister pick-and-place simulation and its recovery strategies in MuJoCo.

The commands below assume this code is installed in the main RobAuditor-ERS repository at:

```text
<repository-root>/
├── cpp/simulation_tools/Mujoco/robots/tracy/
│   ├── mjmodel.xml
│   └── flattened_meshes/
└── python/src/robauditor/
    ├── src/
    │   ├── canister_pick_and_place.py
    │   ├── canister/
    │   └── recovery/
    └── requirements.txt
```

**Important:** The uploaded `robauditor` source archive does not include the Tracy MuJoCo model or its `flattened_meshes` directory. Those assets must be present at the paths above, or supplied explicitly with `--model` and `--meshdir`. The default model path is resolved relative to the main repository root.

---

## 1. What this simulation does

The simulation runs a canister pick-and-place task and can inject a failure at a selected task stage. The recovery pipeline then:

1. Receives the injected failure.
2. Builds a recovery context and synthetic verifier-ensemble suggestions.
3. Selects and validates a recovery plan.
4. Waits for confirmation when interactive recovery is enabled.
5. Executes the selected simulation recovery action, where supported.
6. Resumes the task when the recovery path supports autonomous continuation.

The simulation adapter uses **synthetic verifier fixtures**. It is a deterministic software test path, not a connection to physical robot sensors or a demonstration of hardware safety.

## 2. Recovery strategy and failure-stage mapping

| Strategy | Injected stage used in random mode | Meaning in this simulation | Expected continuation |
|---|---|---|---|
| HIC | `perception` | Human intervention / perception handoff | No autonomous task continuation |
| INA | `pre_grasp` | Replan the pre-grasp approach | Task can restart and continue |
| GOB | `grasp` | Return to the pre-grasp checkpoint / recover grasp state | Task can resume |
| ESS | `lift` | Controlled emergency/safe hold | Holds for inspection; does not autonomously resume |
| GBB | `transfer` | Return to a last safe transfer waypoint | Task can resume |
| INO | `object_broken` | Treat the canister as broken and substitute the replacement canister | Task can restart with the pre-existing replacement body |

The random mode deliberately chooses **one representative stage for each of the six strategies**. It does not randomly sample all nine injectable stages. In particular, `insertion`, `placement`, and `object_unavailable` are available through deterministic stage injection (Section 7).

### Important INO detail

The replacement canister is precompiled into the MuJoCo scene. INO switches the active object to this existing replacement body; it does not dynamically spawn a new MuJoCo body at runtime.

---

## 3. Environment setup

Run these commands from the **main RobAuditor-ERS repository root**, not from inside `python/src/robauditor`.

```bash
cd <path-to-your-RobAuditor-ERS-repository>

# Create a virtual environment (skip if you already have one).
python3 -m venv .venv_rec
source .venv_rec/bin/activate

# Upgrade packaging tools.
python -m pip install --upgrade pip setuptools wheel

# Install the package's listed dependencies.
python -m pip install -r python/src/robauditor/requirements.txt

# Install the dependencies required by the canister MuJoCo simulation.
python -m pip install numpy mujoco pillow
```

If the project already has a working virtual environment, activate that environment instead of creating another one.

Check the key imports:

```bash
python -c "import numpy, mujoco; from PIL import Image; print('NumPy', numpy.__version__); print('MuJoCo', mujoco.__version__); print('Pillow OK')"
```

### Check the external MuJoCo assets

```bash
test -f cpp/simulation_tools/Mujoco/robots/tracy/mjmodel.xml \
  && echo "MuJoCo model found" \
  || echo "ERROR: MuJoCo model is missing"

test -d cpp/simulation_tools/Mujoco/robots/tracy/flattened_meshes \
  && echo "Mesh directory found" \
  || echo "ERROR: flattened_meshes is missing"
```

If the assets are stored elsewhere, pass their paths to every simulation command:

```bash
--model /absolute/path/to/mjmodel.xml \
--meshdir /absolute/path/to/flattened_meshes
```

---

## 4. Start with a normal simulation (no injected failure)

From the repository root, activate the environment and run:

```bash
source .venv_rec/bin/activate

python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim
```

This opens the MuJoCo viewer when a graphical viewer is available.

For a headless run:

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --no-viewer
```

Use the viewer for experiments where you want to inspect the broken-canister fragments or the simulated robot state. Headless mode is useful for non-visual regression runs.

---

## 5. Run the six recovery strategies in random mode

Random mode chooses one representative failure stage from the six-stage list using Python's seeded random generator. Supplying `--failure-seed` makes the stage selection reproducible.

Run **one command at a time**. The recovery confirmation is enabled automatically in random mode.

### HIC — human intervention

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 43
```

Expected selected stage: `perception`.

### INA — introduce a new approach

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 51
```

Expected selected stage: `pre_grasp`.

### GOB — grasp object back / recover grasp checkpoint

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 45
```

Expected selected stage: `grasp`.

### ESS — emergency/safe stop

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 44
```

Expected selected stage: `lift`.

### GBB — go back to a safe waypoint

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 48
```

Expected selected stage: `transfer`.

### INO — introduce replacement object

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 42
```

Expected selected stage: `object_broken`.

### Random seed reference

These seed-to-stage results correspond to the current six-stage tuple in `canister_pick_and_place.py`:

| Seed | Selected stage | Strategy |
|---:|---|---|
| 42 | `object_broken` | INO |
| 43 | `perception` | HIC |
| 44 | `lift` | ESS |
| 45 | `grasp` | GOB |
| 48 | `transfer` | GBB |
| 51 | `pre_grasp` | INA |

A seed selects a stage; it does not select a recovery plan candidate. Candidate selection is controlled separately by `--recovery-selection-policy`, `--recovery-candidate-count`, `--recovery-sampling-temperature`, and `--recovery-random-seed`.

---

## 6. What to do at the interactive prompts

When the recovery plan has been validated, the program asks for confirmation.

- Press **Enter** to execute the proposed recovery.
- Type **`q`** to abort the recovery.
- Some strategies pause again so that the state can be inspected. Follow the prompt shown in the terminal.

Expected high-level outcomes:

- **INA, GOB, GBB, and INO:** the simulation is intended to continue or restart the task after successful recovery.
- **ESS:** performs a controlled simulated hold for inspection; it is not expected to complete the remaining task autonomously.
- **HIC:** hands control to a human; it is not expected to complete the remaining task autonomously.

Do not interpret a validated recovery plan as proof that its execution succeeded. Check the execution result and postcondition messages in the log.

---

## 7. Deterministically test every injectable failure stage

Random mode covers six representative stages. To test insertion, placement, and object-unavailable separately, use `--inject-failure` with `--interactive-recovery`.

The supported stages in `recovery/failure_injector.py` are:

```text
perception
pre_grasp
grasp
lift
transfer
insertion
placement
object_unavailable
object_broken
```

Run the following commands individually.

### Perception — HIC

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure perception --interactive-recovery
```

### Pre-grasp — INA

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure pre_grasp --interactive-recovery
```

### Grasp — GOB

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure grasp --interactive-recovery
```

### Lift — ESS

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure lift --interactive-recovery
```

### Transfer — GBB

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure transfer --interactive-recovery
```

### Insertion — INA

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure insertion --interactive-recovery
```

### Placement — GOB

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure placement --interactive-recovery
```

### Object unavailable — INO

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure object_unavailable --interactive-recovery
```

### Object broken — INO

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --inject-failure object_broken --interactive-recovery
```

`--random-failure` and `--inject-failure` are mutually exclusive. Do not pass both in one command.

---

## 8. Optional recovery-manager selection settings

The CLI exposes these options:

| Option | Default | Purpose |
|---|---:|---|
| `--recovery-selection-policy` | `confidence` | Choose `confidence` or `consensus` suggestion prioritization |
| `--recovery-candidate-count` | `1` | Number of recovery candidates considered |
| `--recovery-sampling-temperature` | `0.15` | Softmax sampling temperature when multiple candidates are enabled |
| `--recovery-random-seed` | unset | Optional seed for reproducible probabilistic candidate selection |

For example, to run random failure injection while asking the recovery manager to consider more than one candidate:

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 48 \
  --recovery-selection-policy consensus \
  --recovery-candidate-count 3 \
  --recovery-sampling-temperature 0.15 \
  --recovery-random-seed 123
```

This example changes the recovery suggestion selection configuration; it does not change which failure stage seed `48` selects.

---

## 9. Optional initial-state perturbations

The CLI also supports bounded initial-state perturbations for simulation experiments:

| Option | Meaning |
|---|---|
| `--perturb-seed` | Seed for reproducible perturbations |
| `--canister-xy-perturb-m` | Maximum absolute canister x/y offset in metres (limited to 0.015 m) |
| `--canister-yaw-perturb-deg` | Maximum absolute canister yaw offset in degrees (limited to 10 degrees) |
| `--joint-position-perturb-deg` | Maximum selected-arm joint offset in degrees (limited to 2 degrees) |
| `--joint-velocity-perturb-rad-s` | Maximum selected-arm joint velocity offset in rad/s (limited to 0.5 rad/s) |

Example combining perturbations with a reproducible random failure:

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --random-failure \
  --failure-seed 48 \
  --perturb-seed 42 \
  --canister-xy-perturb-m 0.005 \
  --canister-yaw-perturb-deg 5 \
  --joint-position-perturb-deg 2 \
  --joint-velocity-perturb-rad-s 0.02
```

Perturbations are independent of the failure-stage seed: `--failure-seed` selects the injected failure stage, while `--perturb-seed` controls the initial-state perturbation.

---

## 10. Useful CLI commands

Display all available options:

```bash
python python/src/robauditor/src/canister_pick_and_place.py --help
```

Run without opening the viewer:

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --no-viewer
```

Choose tray opening 1 or 2:

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim --hole 1
```

Use an explicit model and mesh directory:

```bash
python python/src/robauditor/src/canister_pick_and_place.py \
  --mode sim \
  --model /absolute/path/to/mjmodel.xml \
  --meshdir /absolute/path/to/flattened_meshes
```

`--mode real` is currently a fail-closed placeholder. It does not send commands to a physical robot and is not a real-robot execution mode.

---

## 11. Suggested experiment log

For each run, record:

| Field | What to record |
|---|---|
| Run ID / date | Unique run identifier and date |
| Command | Exact command and all seeds/options |
| Selected failure stage | Stage printed by `[random-failure]` or injector |
| Recovery strategy | HIC, INA, GOB, ESS, GBB, or INO |
| Plan validation | Whether the proposed plan passed validation |
| User confirmation | Enter or `q` |
| Recovery execution | Success/failure and diagnostic messages |
| Postconditions | Whether the recovery postconditions passed |
| Task continuation | Completed, resumed, held, or handed to human |
| Final task errors | Reported final position/joint errors, if available |

Save terminal output for later comparison. A zero exit code or a validated plan alone should not be used as the only evidence of successful recovery.

---

## 12. Safety and interpretation

- This README describes **simulation-only** experiments.
- The verifier ensemble in `simulation_recovery_adapter.py` is explicitly synthetic.
- ESS is a simulated controlled hold, not a certified emergency stop.
- HIC is a human-intervention handoff, not autonomous recovery.
- INO substitutes a pre-existing replacement body; it does not dynamically spawn an object.
- The recovery motions are simulation behaviours and must not be assumed collision-safe or suitable for physical hardware.
- The CLI's `--mode real` path is intentionally fail-closed and sends no hardware commands.
- Do not connect this workflow to a physical robot without a separate hardware integration, collision/safety validation, and an approved safety procedure.

For a first-time contributor, the recommended order is: run the nominal task, run the six seeded random examples, then run all nine deterministic failure-stage tests and compare the logs.
