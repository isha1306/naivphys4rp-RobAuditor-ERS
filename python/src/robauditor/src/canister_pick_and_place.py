#!/usr/bin/env python3
"""MuJoCo RGB-D canister pick-and-place entry point.

The task implementation lives in the ``canister`` package.  This file owns
CLI parsing, recovery-manager construction, MuJoCo model/data initialisation,
viewer lifecycle, and top-level cleanup.

Real-robot mode is intentionally fail-closed: it sends no hardware commands.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
import sys

from recovery.failure_injector import FAILURE_STAGES, FailureInjector
from recovery.simulation_recovery_adapter import build_simulation_recovery_manager
from recovery.execution_backend import RealRobotRecoveryBackend

from canister import runtime
from canister.config import (
    ARM_SPECS,
    CAMERA_NAME,
    DEFAULT_PLACE_Z_ABOVE_RING_TOP,
    INITIAL_CANISTER_BODY,
    TRAY_BODIES,
)
from canister.scene import (
    get_name_id,
    load_model_with_meshdir,
    reset_to_initial_pose,
    resolve_model_and_meshdir,
)
from canister.recovery_execution import apply_initial_state_perturbation
from canister.task_execution import run_canister_pick_and_place


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line interface retained from the original script."""
    parser = argparse.ArgumentParser(
        description="MuJoCo RGB-D canister pick-and-place with recovery execution."
    )
    parser.add_argument(
        "--mode",
        choices=("sim", "real"),
        default="sim",
        help=(
            "'sim' runs MuJoCo; 'real' is a fail-closed placeholder and "
            "currently sends no hardware commands."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to Tracy mjmodel.xml (default: repository model).",
    )
    parser.add_argument(
        "--meshdir",
        default=None,
        help="Path to Tracy flattened_meshes directory.",
    )
    parser.add_argument(
        "--hole",
        type=int,
        choices=(1, 2),
        default=1,
        help="Tray opening to use.",
    )
    parser.add_argument("--width", type=int, default=1280, help="RGB-D render width.")
    parser.add_argument("--height", type=int, default=720, help="RGB-D render height.")
    parser.add_argument(
        "--approach-height",
        type=float,
        default=0.15,
        help="Safe vertical approach/lift distance (m).",
    )
    parser.add_argument(
        "--place-z-offset",
        type=float,
        default=DEFAULT_PLACE_Z_ABOVE_RING_TOP,
        help=(
            "Canister centre height above perceived ring top (m); "
            "default calibrated for supplied MJCF."
        ),
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Run without the interactive MuJoCo viewer.",
    )
    parser.add_argument(
        "--save-perception",
        default="canister_tray_perception.png",
        help="Save the RGB image used for perception.",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=2.0,
        help="Physics settling time after release.",
    )

    # Bounded initial-state perturbations used for repeatable robustness tests.
    parser.add_argument(
        "--perturb-seed",
        type=int,
        default=None,
        help="Seed for bounded initial-state perturbations.",
    )
    parser.add_argument(
        "--canister-xy-perturb-m",
        type=float,
        default=0.0,
        help="Maximum absolute x/y canister offset in metres.",
    )
    parser.add_argument(
        "--canister-yaw-perturb-deg",
        type=float,
        default=0.0,
        help="Maximum absolute canister yaw offset in degrees.",
    )
    parser.add_argument(
        "--joint-position-perturb-deg",
        type=float,
        default=0.0,
        help="Maximum absolute selected-arm joint offset in degrees.",
    )
    parser.add_argument(
        "--joint-velocity-perturb-rad-s",
        type=float,
        default=0.0,
        help="Maximum absolute selected-arm joint velocity in rad/s.",
    )

    # Recovery orchestration and deterministic failure injection.
    parser.add_argument(
        "--inject-failure",
        choices=FAILURE_STAGES,
        default=None,
        help="Inject one deterministic failure at the selected simulation stage.",
    )
    parser.add_argument(
        "--random-failure",
        action="store_true",
        help=(
            "Randomly inject one task-resumable failure (INA, GOB, GBB or INO) "
            "during this simulation run."
        ),
    )
    parser.add_argument(
        "--failure-seed",
        type=int,
        default=None,
        help="Seed for reproducible random failure-stage selection.",
    )
    parser.add_argument(
        "--interactive-recovery",
        action="store_true",
        help=(
            "Pause after a recovery plan is validated; press Enter to execute "
            "it or type q to abort. Random-failure mode enables this automatically."
        ),
    )
    parser.add_argument(
        "--recovery-selection-policy",
        choices=("confidence", "consensus"),
        default="confidence",
        help="Policy used to prioritize verifier suggestions.",
    )
    parser.add_argument(
        "--recovery-candidate-count",
        type=int,
        default=1,
        help="Number of recovery candidates; 1 preserves deterministic legacy mode.",
    )
    parser.add_argument(
        "--recovery-sampling-temperature",
        type=float,
        default=0.15,
        help="Softmax sampling temperature when multiple candidates are enabled.",
    )
    parser.add_argument(
        "--recovery-random-seed",
        type=int,
        default=None,
        help="Optional seed for reproducible probabilistic candidate selection.",
    )
    return parser


def validate_arguments(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Reject invalid numeric settings before loading MuJoCo or the scene."""
    positive_values = {
        "--width": args.width,
        "--height": args.height,
        "--approach-height": args.approach_height,
    }
    for option, value in positive_values.items():
        if value <= 0:
            parser.error(f"{option} must be greater than zero")

    if args.place_z_offset < 0:
        parser.error("--place-z-offset must be non-negative")
    if args.settle_seconds < 0:
        parser.error("--settle-seconds must be non-negative")

    perturbation_values = (
        args.canister_xy_perturb_m,
        args.canister_yaw_perturb_deg,
        args.joint_position_perturb_deg,
        args.joint_velocity_perturb_rad_s,
    )
    if any(value < 0 for value in perturbation_values):
        parser.error("Perturbation magnitudes must be non-negative")
    if args.canister_xy_perturb_m > 0.015:
        parser.error("--canister-xy-perturb-m is limited to 0.015 m")
    if args.canister_yaw_perturb_deg > 10.0:
        parser.error("--canister-yaw-perturb-deg is limited to 10 degrees")
    if args.joint_position_perturb_deg > 2.0:
        parser.error("--joint-position-perturb-deg is limited to 2 degrees")
    if args.joint_velocity_perturb_rad_s > 0.5:
        parser.error("--joint-velocity-perturb-rad-s is limited to 0.5 rad/s")

    if args.random_failure and args.inject_failure is not None:
        parser.error("--random-failure cannot be combined with --inject-failure")

    if args.recovery_candidate_count < 1:
        parser.error("--recovery-candidate-count must be at least 1")
    if args.recovery_sampling_temperature <= 0:
        parser.error("--recovery-sampling-temperature must be greater than 0")


def _validate_loaded_model(model, mujoco) -> None:
    """Fail early if the compiled model is not the expected Tracy task scene."""
    required_objects = [
        (CAMERA_NAME, mujoco.mjtObj.mjOBJ_CAMERA),
        (INITIAL_CANISTER_BODY, mujoco.mjtObj.mjOBJ_BODY),
        *((name, mujoco.mjtObj.mjOBJ_BODY) for name in TRAY_BODIES),
        (ARM_SPECS["left"]["site"], mujoco.mjtObj.mjOBJ_SITE),
        (ARM_SPECS["left"]["mount_body"], mujoco.mjtObj.mjOBJ_BODY),
        (ARM_SPECS["left"]["gripper"], mujoco.mjtObj.mjOBJ_ACTUATOR),
    ]
    for name, object_type in required_objects:
        get_name_id(model, object_type, name)


def _open_viewer(model, data, enabled: bool):
    """Open the passive viewer without relying on package-global MuJoCo state."""
    if not enabled:
        return None

    try:
        import mujoco.viewer
        return mujoco.viewer.launch_passive(model, data)
    except Exception as exc:
        print(f"[warning] Could not open MuJoCo viewer: {exc}")
        return None


def _apply_perturbations(args, model, data, mujoco) -> None:
    """Apply the optional seeded initial-state perturbation."""
    enabled = any(
        (
            args.canister_xy_perturb_m,
            args.canister_yaw_perturb_deg,
            args.joint_position_perturb_deg,
            args.joint_velocity_perturb_rad_s,
        )
    )
    if not enabled:
        print("[initial-perturbation] disabled; baseline initial state")
        return

    result = apply_initial_state_perturbation(
        model,
        data,
        mujoco,
        seed=0 if args.perturb_seed is None else args.perturb_seed,
        canister_xy_m=args.canister_xy_perturb_m,
        canister_yaw_rad=math.radians(args.canister_yaw_perturb_deg),
        joint_position_rad=math.radians(args.joint_position_perturb_deg),
        joint_velocity_rad_s=args.joint_velocity_perturb_rad_s,
    )
    print("[initial-perturbation] " + str(result))


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    validate_arguments(args, parser)

    # Choose one representative failure stage for each of the six recovery
    # strategies.  The stage-to-strategy mapping is defined by the verifier
    # ensemble in simulation_recovery_adapter.py.  HIC and ESS are included
    # intentionally: they execute a human handoff / controlled stop and do
    # not claim automatic task completion.
    if args.random_failure:
        strategy_representative_stages = (
            "perception",   # HIC: human intervention
            "pre_grasp",    # INA: introduce a new approach
            "grasp",        # GOB: grasp object back / restore grasp checkpoint
            "lift",         # ESS: emergency/safe stop
            "transfer",     # GBB: go back to a safe waypoint
            "object_broken",# INO: introduce replacement object
        )
        chooser = random.Random(args.failure_seed)
        args.inject_failure = chooser.choice(strategy_representative_stages)
        args.interactive_recovery = True
        print(
            "[random-failure] selected stage="
            f"{args.inject_failure} (seed={args.failure_seed})"
        )

    recovery_manager = build_simulation_recovery_manager(
        selection_policy=args.recovery_selection_policy,
        candidate_count=args.recovery_candidate_count,
        sampling_temperature=args.recovery_sampling_temperature,
        random_seed=args.recovery_random_seed,
    )
    print(
        "[recovery-config] "
        f"policy={args.recovery_selection_policy}, "
        f"candidate_count={args.recovery_candidate_count}, "
        f"temperature={args.recovery_sampling_temperature}, "
        f"seed={args.recovery_random_seed}"
    )

    if args.mode == "real":
        result = RealRobotRecoveryBackend().execute(None, None)
        print(f"[recovery-backend] backend={result.backend}")
        print(f"[recovery-backend] success={result.success}")
        print(f"[recovery-backend] {result.message}")
        print(
            "[mode] Real-robot mode is not implemented. "
            "No hardware commands were sent."
        )
        return 2

    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit(
            "MuJoCo's Python package is not installed in this environment.\n"
            "Activate the repository's MuJoCo virtual environment before running "
            "simulation mode."
        ) from exc

    # Register shared state before calling any canister package functions.
    runtime.reset_runtime_state(
        clear_mujoco=True,
        clear_viewer=True,
        clear_attachment=True,
        reset_canister_body=True,
    )
    runtime.set_mujoco(mujoco)

    viewer = None
    try:
        model_path, meshdir = resolve_model_and_meshdir(args)
        print(f"[scene] model: {model_path}")
        print(f"[scene] mesh directory: {meshdir}")

        model = load_model_with_meshdir(model_path, meshdir)
        data = mujoco.MjData(model)
        planning_data = mujoco.MjData(model)

        reset_to_initial_pose(model, data)
        _apply_perturbations(args, model, data, mujoco)
        _validate_loaded_model(model, mujoco)

        viewer = _open_viewer(model, data, enabled=not args.no_viewer)
        runtime.set_active_viewer(viewer)

        # The current visualization module still contains a module-level
        # ACTIVE_VIEWER compatibility variable. Keep it synchronized with the
        # shared runtime state used by the rest of the refactored package.
        from canister import visualization
        visualization.ACTIVE_VIEWER = viewer

        run_canister_pick_and_place(
            args=args,
            model=model,
            data=data,
            planning_data=planning_data,
            viewer=viewer,
            recovery_manager=recovery_manager,
            failure_injector=FailureInjector(
                enabled=args.inject_failure is not None,
                stage=args.inject_failure,
            ),
        )
        return 0

    finally:
        runtime.set_active_viewer(None)
        try:
            from canister import visualization
            visualization.ACTIVE_VIEWER = None
        except Exception:
            pass

        if viewer is not None:
            try:
                if viewer.is_running():
                    viewer.close()
            except Exception as exc:
                print(f"[viewer] shutdown warning: {exc}", file=sys.stderr)

        runtime.reset_runtime_state(
            clear_mujoco=True,
            clear_viewer=True,
            clear_attachment=True,
            reset_canister_body=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
