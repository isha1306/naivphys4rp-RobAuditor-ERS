"""High-level canister pick-and-place task orchestration.

This module deliberately does not parse CLI arguments, load the MuJoCo model,
create simulation data, or own the viewer lifecycle. Those responsibilities
belong to ``canister_pick_and_place.py``.
"""

import math
import time
from pathlib import Path

import numpy as np

from recovery.failure_injector import InjectedFailure
from recovery.simulation_recovery_adapter import process_injected_failure

from . import runtime
from .config import ARM_SPECS, ARM_TO_USE, INITIAL_POSE, JOINT_FINAL_TICKS
from .scene import get_name_id
from .perception import estimate_perception
from .kinematics import choose_arm_and_plan, arm_joint_indices
from .motion import move_to_pose, move_to_joint_target
from .gripper import set_gripper
from .attachment import (
    activate_kinematic_attachment,
    deactivate_kinematic_attachment,
    object_pose,
)
from .recovery_execution import execute_recovery_via_backend
from .visualization import save_observation, hold_viewer_after_recovery


def run_canister_pick_and_place(
    *,
    args,
    model,
    data,
    planning_data,
    viewer,
    recovery_manager,
    failure_injector,
):
    """Run perception, grasp, transfer, placement, verification and recovery.

    ``args`` is the parsed CLI namespace. ``model``, ``data`` and
    ``planning_data`` are created by the entry-point script. The entry point
    also initialises ``runtime`` and remains responsible for closing ``viewer``.
    """
    mujoco = runtime.get_mujoco()
    runtime.set_active_viewer(viewer)

    # Initialise recovery context explicitly. A failure can be injected at
    # several early stages, before all task poses/plans have been computed.
    arm_name = None
    tool_rot = None
    carry_rot = None
    pre_pick = None
    transfer_start = None
    target_center = None
    placement_safe_waypoint = None

    # Give the initial scene a short settle before the first camera capture.
    for step in range(300):
        mujoco.mj_step(model, data)
        if viewer is not None and step % 50 == 0:
            viewer.sync()

    # INO is handled locally so the task can continue with the replacement
    # object after the recovery plan is validated and executed.
    try:
        failure_injector.check("object_unavailable")
    except InjectedFailure as failure:
        print(f"\n[failure] Simulation interrupted: {failure}")
        ino_outcome = process_injected_failure(
            failure,
            manager=recovery_manager,
            model=model,
            data=data,
            mujoco_module=mujoco,
        )
        execute_recovery_via_backend(
            failure,
            ino_outcome,
            model,
            data,
        )

    try:
        failure_injector.check("perception")
        rgb, perceived_canister, perceived_holes, chosen_hole, target_center = (
            estimate_perception(
                model,
                data,
                args.width,
                args.height,
                args.hole,
                args.place_z_offset,
            )
        )
        save_observation(Path(args.save_perception), rgb)
        print(
            "[perception] canister centre: "
            f"{np.array2string(perceived_canister.center, precision=4)} m"
        )
        print(f"[perception] selected opening: {chosen_hole.name}")

        # Preserve the home tool orientation. In the supplied scene this is
        # the downward-facing gripper orientation used for tabletop grasping.
        candidate_plans = choose_arm_and_plan(
            model,
            data,
            planning_data,
            perceived_canister.center,
            target_center,
            args.approach_height,
        )
        arm_name = candidate_plans.name
        site_id = get_name_id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            ARM_SPECS[arm_name]["site"],
        )
        tool_rot = data.site_xmat[site_id].reshape(3, 3).copy()
        print(f"\n[plan] selected {arm_name} arm")

        # Open gripper before approach.
        set_gripper(model, data, arm_name, 0.0, ticks=220)

        pre_pick = perceived_canister.center + np.array(
            [0.0, 0.0, args.approach_height]
        )
        pick = perceived_canister.center
        lift = perceived_canister.center + np.array(
            [0.0, 0.0, args.approach_height]
        )
        pre_place = target_center + np.array(
            [0.0, 0.0, args.approach_height]
        )

        failure_injector.check("pre_grasp")
        move_to_pose(
            model, data, planning_data, arm_name, pre_pick, tool_rot, "pre-pick"
        )
        move_to_pose(
            model, data, planning_data, arm_name, pick, tool_rot, "grasp"
        )

        # Close around the canister body and let the contacts settle.
        set_gripper(model, data, arm_name, 220.0, ticks=450)
        mujoco.mj_forward(model, data)
        active_canister = runtime.get_canister_body()
        before_grasp, _ = object_pose(model, data, active_canister)
        failure_injector.check("grasp")

        # Attach the free canister pose to the gripper mount for this
        # kinematic-only demonstration. This is not a physical grasp test.
        attachment_active = activate_kinematic_attachment(
            model,
            data,
            arm_name,
            object_body_name=runtime.get_canister_body(),
        )
        if not attachment_active:
            raise RuntimeError(
                "Kinematic demo attachment could not be activated"
            )

        failure_injector.check("lift")
        move_to_pose(
            model, data, planning_data, arm_name, lift, tool_rot, "lift"
        )
        after_lift, _ = object_pose(
            model, data, runtime.get_canister_body()
        )
        if np.linalg.norm(after_lift - before_grasp) < 0.025:
            raise RuntimeError(
                "Grasp verification failed: canister did not rise with the "
                "gripper. Inspect gripper contact, canister pose, and the "
                "simulated weld setting."
            )
        print(
            "[verification] canister lifted by "
            f"{np.linalg.norm(after_lift - before_grasp):.3f} m"
        )

        # Preserve the grasp orientation for the entire transfer.
        carry_rot = tool_rot.copy()

        # Transfer the loaded canister in short Cartesian increments.
        transfer_start = data.site_xpos[site_id].copy()
        transfer_end = np.asarray(pre_place, dtype=float)
        transfer_distance = float(
            np.linalg.norm(transfer_end - transfer_start)
        )
        transfer_step = 0.045
        transfer_segments = max(
            2, int(math.ceil(transfer_distance / transfer_step))
        )
        print(
            f"[transfer] staged loaded path: {transfer_segments} segments, "
            f"distance={transfer_distance:.3f} m, "
            f"step<={transfer_step:.3f} m"
        )
        for segment in range(1, transfer_segments + 1):
            fraction = segment / transfer_segments
            transfer_target = (
                transfer_start + fraction * (transfer_end - transfer_start)
            )
            move_to_pose(
                model,
                data,
                planning_data,
                arm_name,
                transfer_target,
                carry_rot,
                f"loaded-transfer-{segment}/{transfer_segments}",
            )
            # Inject after one completed loaded-transfer segment so GBB has
            # a genuine previous safe waypoint to return to.
            if segment == 1:
                failure_injector.check("transfer")

        failure_injector.check("insertion")
        move_to_pose(
            model,
            data,
            planning_data,
            arm_name,
            target_center,
            carry_rot,
            "insert",
        )

        # The pre-place pose is the saved safe waypoint for placement recovery.
        placement_safe_waypoint = pre_place.copy()
        failure_injector.check("placement")

        # Release attachment, open gripper, and allow the canister to settle.
        deactivate_kinematic_attachment()
        set_gripper(model, data, arm_name, 0.0, ticks=450)

        # Retract vertically after release.
        move_to_pose(
            model,
            data,
            planning_data,
            arm_name,
            target_center + np.array([0.0, 0.0, args.approach_height]),
            carry_rot,
            "post-release retreat",
        )
        steps = max(1, int(args.settle_seconds / model.opt.timestep))
        for step in range(steps):
            mujoco.mj_step(model, data)
            if viewer is not None and step % 100 == 0:
                viewer.sync()

        final_pos, _ = object_pose(
            model, data, runtime.get_canister_body()
        )
        xy_error = float(
            np.linalg.norm(final_pos[:2] - target_center[:2])
        )
        z_error = abs(float(final_pos[2] - target_center[2]))
        print("\n[result]")
        print(
            "  canister final centre : "
            f"{np.array2string(final_pos, precision=4)} m"
        )
        print(
            "  target centre         : "
            f"{np.array2string(target_center, precision=4)} m"
        )
        print(f"  XY centre error       : {xy_error * 1000:.1f} mm")
        print(f"  Z centre error        : {z_error * 1000:.1f} mm")

        if xy_error > 0.018 or z_error > 0.030:
            raise RuntimeError(
                "Placement verification failed: canister did not settle near "
                "the perceived hole. "
                f"XY error={xy_error:.3f} m, Z error={z_error:.3f} m."
            )

        print(
            "[success] canister is placed within the selected tray opening "
            "tolerance"
        )

        # Return the selected arm to its exact startup joint configuration.
        home_joint_names = ARM_SPECS[ARM_TO_USE]["joints"]
        home_q = np.array(
            [INITIAL_POSE[name] for name in home_joint_names],
            dtype=float,
        )
        print(
            f"[home] returning {ARM_TO_USE} arm to its original joint position"
        )
        move_to_joint_target(
            model,
            data,
            ARM_TO_USE,
            home_q,
            settle_ticks=60,
            final_ticks=JOINT_FINAL_TICKS,
        )
        home_joint_ids, _, _ = arm_joint_indices(model, ARM_TO_USE)
        home_error = float(
            np.max(np.abs(data.qpos[home_joint_ids] - home_q))
        )
        print(f"[home] maximum joint position error: {home_error:.6f} rad")
        if home_error > 1e-6:
            raise RuntimeError(
                f"{ARM_TO_USE} arm did not reach its original joint "
                f"position (max error {home_error:.6f} rad)"
            )

        # Keep the viewer open for inspection. The entry point owns closing it.
        if viewer is not None:
            print(
                "[viewer] task complete; arm is home and simulation is paused."
            )
            print(
                "[viewer] close the MuJoCo window or press Ctrl+C here to exit."
            )
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)

    except InjectedFailure as failure:
        print(f"\n[failure] Simulation interrupted: {failure}")
        outcome = process_injected_failure(
            failure,
            manager=recovery_manager,
            model=model,
            data=data,
            mujoco_module=mujoco,
        )

        if failure.stage == "pre_grasp":
            print("[recovery-execution] attempting validated INA recovery")
            execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                pre_grasp_pos=pre_pick,
                tool_rot=tool_rot,
            )
        elif failure.stage == "grasp":
            print("[recovery-execution] attempting validated GOB recovery")
            execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                pre_grasp_pos=pre_pick,
                tool_rot=tool_rot,
            )
        elif failure.stage == "transfer":
            print("[recovery-execution] attempting validated GBB recovery")
            execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                last_safe_waypoint=transfer_start,
                carry_rot=carry_rot,
            )
        elif failure.stage == "lift":
            print(
                "[recovery-execution] attempting validated ESS controlled stop"
            )
            execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                arm_name=arm_name,
            )
        elif failure.stage == "insertion":
            print(
                "[recovery-execution] attempting validated INA insertion "
                "recovery"
            )
            execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                target_center=target_center,
                carry_rot=carry_rot,
                approach_height=args.approach_height,
            )
        elif failure.stage == "placement":
            print(
                "[recovery-execution] attempting validated GOB placement "
                "recovery"
            )
            execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                safe_placement_waypoint=placement_safe_waypoint,
                carry_rot=carry_rot,
            )
        else:
            # Perception/HIC is an explicit handoff, not an autonomous motion
            # command. Unknown stages remain non-executable.
            print(
                "[recovery-execution] autonomous execution disabled for "
                f"failure stage '{failure.stage}'."
            )

        hold_viewer_after_recovery(viewer)
