"""High-level canister pick-and-place task orchestration.

This module deliberately does not parse CLI arguments, load the MuJoCo model,
create simulation data, or own the viewer lifecycle. Those responsibilities
belong to ``canister_pick_and_place.py``.
"""

import math
import time
from pathlib import Path

import numpy as np

from recovery.failure_injector import FailureInjector, InjectedFailure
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
from .recovery_execution import (
    execute_recovery_via_backend,
    show_broken_canister_fragments,
)
from .visualization import save_observation, hold_viewer_after_recovery





def _require_verified_recovery(result, strategy: str, stage: str) -> None:
    """Fail closed unless the recovery backend confirms execution and checks."""
    status = getattr(result, "status", None)
    status = getattr(status, "value", status)
    postconditions = getattr(result, "postconditions_verified", False)
    if isinstance(result, dict):
        status = result.get("status", status)
        postconditions = result.get("postconditions_verified", postconditions)
    if status != "SUCCEEDED":
        raise RuntimeError(
            f"{strategy} recovery for {stage} did not report SUCCEEDED; "
            "refusing to continue."
        )
    if postconditions is not True:
        raise RuntimeError(
            f"{strategy} recovery for {stage} did not verify postconditions; "
            "refusing to continue."
        )


def _hold_for_human_intervention(viewer, stage: str) -> None:
    """Keep the simulation stationary while an operator handles HIC."""
    print(
        f"[HIC] Human intervention required for '{stage}'. "
        "No autonomous recovery motion will be commanded."
    )
    print(
        "[HIC] Inspect the scene, correct the perception issue, and restart "
        "the task manually after confirming the scene is safe."
    )
    hold_viewer_after_recovery(viewer)


def _continue_from_transfer_waypoint(
    *,
    args,
    model,
    data,
    planning_data,
    viewer,
    failure_injector,
    arm_name,
    transfer_start,
    transfer_end,
    carry_rot,
    target_center,
):
    """Continue a loaded pick-and-place task after successful GBB recovery.

    GBB has restored the arm to ``transfer_start`` while preserving the
    kinematic attachment. Replaying the complete staged transfer from that
    waypoint avoids skipping or duplicating a partially completed segment.
    """
    mujoco = runtime.get_mujoco()
    transfer_distance = float(np.linalg.norm(transfer_end - transfer_start))
    transfer_step = 0.045
    transfer_segments = max(2, int(math.ceil(transfer_distance / transfer_step)))
    print(
        "[task-resume] GBB verified; continuing loaded transfer from the "
        f"last safe waypoint ({transfer_segments} segments)."
    )

    for segment in range(1, transfer_segments + 1):
        fraction = segment / transfer_segments
        transfer_target = transfer_start + fraction * (transfer_end - transfer_start)
        move_to_pose(
            model, data, planning_data, arm_name, transfer_target, carry_rot,
            f"resumed-loaded-transfer-{segment}/{transfer_segments}",
        )

    failure_injector.check("insertion")
    move_to_pose(
        model, data, planning_data, arm_name, target_center, carry_rot, "insert"
    )

    placement_safe_waypoint = np.asarray(transfer_end, dtype=float).copy()
    failure_injector.check("placement")

    deactivate_kinematic_attachment()
    set_gripper(model, data, arm_name, 0.0, ticks=450)

    move_to_pose(
        model, data, planning_data, arm_name,
        target_center + np.array([0.0, 0.0, args.approach_height]),
        carry_rot, "post-release retreat",
    )

    steps = max(1, int(args.settle_seconds / model.opt.timestep))
    for step in range(steps):
        mujoco.mj_step(model, data)
        if viewer is not None and step % 100 == 0:
            viewer.sync()

    final_pos, _ = object_pose(model, data, runtime.get_canister_body())
    xy_error = float(np.linalg.norm(final_pos[:2] - target_center[:2]))
    z_error = abs(float(final_pos[2] - target_center[2]))
    print("\\n[result]")
    print(f"  canister final centre : {np.array2string(final_pos, precision=4)} m")
    print(f"  target centre         : {np.array2string(target_center, precision=4)} m")
    print(f"  XY centre error       : {xy_error * 1000:.1f} mm")
    print(f"  Z centre error        : {z_error * 1000:.1f} mm")
    if xy_error > 0.018 or z_error > 0.030:
        raise RuntimeError(
            "Placement verification failed after transfer recovery: "
            f"XY error={xy_error:.3f} m, Z error={z_error:.3f} m."
        )
    print("[success] canister is placed within the selected tray opening tolerance")

    home_joint_names = ARM_SPECS[arm_name]["joints"]
    home_q = np.array([INITIAL_POSE[name] for name in home_joint_names], dtype=float)
    print(f"[home] returning {arm_name} arm to its original joint position")
    move_to_joint_target(
        model, data, arm_name, home_q,
        settle_ticks=60, final_ticks=JOINT_FINAL_TICKS,
    )
    home_joint_ids, _, _ = arm_joint_indices(model, arm_name)
    home_error = float(np.max(np.abs(data.qpos[home_joint_ids] - home_q)))
    print(f"[home] maximum joint position error: {home_error:.6f} rad")
    if home_error > 1e-6:
        raise RuntimeError(
            f"{arm_name} arm did not reach its original joint position "
            f"(max error {home_error:.6f} rad)"
        )

    if viewer is not None:
        print("[viewer] task complete after transfer recovery; arm is home.")
        print("[viewer] close the MuJoCo window or press Ctrl+C here to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)



def _complete_after_insertion_recovery(
    *,
    args,
    model,
    data,
    planning_data,
    viewer,
    failure_injector,
    arm_name,
    carry_rot,
    target_center,
):
    """Finish placement after INA has restored the tool to insertion pose."""
    mujoco = runtime.get_mujoco()

    # INA's verified endpoint is the insertion pose. The attachment must
    # remain active until the robot intentionally releases the canister.
    failure_injector.check("placement")
    deactivate_kinematic_attachment()
    set_gripper(model, data, arm_name, 0.0, ticks=450)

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

    final_pos, _ = object_pose(model, data, runtime.get_canister_body())
    xy_error = float(np.linalg.norm(final_pos[:2] - target_center[:2]))
    z_error = abs(float(final_pos[2] - target_center[2]))
    print("\\n[result after insertion recovery]")
    print(f"  canister final centre : {np.array2string(final_pos, precision=4)} m")
    print(f"  target centre         : {np.array2string(target_center, precision=4)} m")
    print(f"  XY centre error       : {xy_error * 1000:.1f} mm")
    print(f"  Z centre error        : {z_error * 1000:.1f} mm")
    if xy_error > 0.018 or z_error > 0.030:
        raise RuntimeError(
            "Placement verification failed after insertion recovery: "
            f"XY error={xy_error:.3f} m, Z error={z_error:.3f} m."
        )
    print("[success] canister is placed within the selected tray opening tolerance")

    home_joint_names = ARM_SPECS[arm_name]["joints"]
    home_q = np.array([INITIAL_POSE[name] for name in home_joint_names], dtype=float)
    print(f"[home] returning {arm_name} arm to its original joint position")
    move_to_joint_target(
        model, data, arm_name, home_q,
        settle_ticks=60, final_ticks=JOINT_FINAL_TICKS,
    )
    home_joint_ids, _, _ = arm_joint_indices(model, arm_name)
    home_error = float(np.max(np.abs(data.qpos[home_joint_ids] - home_q)))
    print(f"[home] maximum joint position error: {home_error:.6f} rad")
    if home_error > 1e-6:
        raise RuntimeError(
            f"{arm_name} arm did not reach its original joint position "
            f"(max error {home_error:.6f} rad)"
        )

    if viewer is not None:
        print("[viewer] task complete after insertion recovery; arm is home.")
        print("[viewer] close the MuJoCo window or press Ctrl+C here to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)



def _complete_after_placement_recovery(
    *,
    args,
    model,
    data,
    planning_data,
    viewer,
    arm_name,
    carry_rot,
    target_center,
):
    """Resume placement after GOB restores the saved pre-place waypoint."""
    mujoco = runtime.get_mujoco()

    # GOB returns to the saved pre-place waypoint above the tray. Re-enter
    # vertically before releasing; do not repeat grasp or loaded transfer.
    print(
        "[task-resume] GOB verified; descending from the saved placement "
        "waypoint to complete insertion and release."
    )
    move_to_pose(
        model,
        data,
        planning_data,
        arm_name,
        target_center,
        carry_rot,
        "resumed-insert-after-placement-recovery",
    )

    deactivate_kinematic_attachment()
    set_gripper(model, data, arm_name, 0.0, ticks=450)

    move_to_pose(
        model,
        data,
        planning_data,
        arm_name,
        target_center + np.array([0.0, 0.0, args.approach_height]),
        carry_rot,
        "post-release-retreat-after-placement-recovery",
    )

    steps = max(1, int(args.settle_seconds / model.opt.timestep))
    for step in range(steps):
        mujoco.mj_step(model, data)
        if viewer is not None and step % 100 == 0:
            viewer.sync()

    final_pos, _ = object_pose(model, data, runtime.get_canister_body())
    xy_error = float(np.linalg.norm(final_pos[:2] - target_center[:2]))
    z_error = abs(float(final_pos[2] - target_center[2]))
    print("\\n[result after placement recovery]")
    print(f"  canister final centre : {np.array2string(final_pos, precision=4)} m")
    print(f"  target centre         : {np.array2string(target_center, precision=4)} m")
    print(f"  XY centre error       : {xy_error * 1000:.1f} mm")
    print(f"  Z centre error        : {z_error * 1000:.1f} mm")
    if xy_error > 0.018 or z_error > 0.030:
        raise RuntimeError(
            "Placement verification failed after GOB placement recovery: "
            f"XY error={xy_error:.3f} m, Z error={z_error:.3f} m."
        )
    print("[success] canister is placed within the selected tray opening tolerance")

    home_joint_names = ARM_SPECS[arm_name]["joints"]
    home_q = np.array([INITIAL_POSE[name] for name in home_joint_names], dtype=float)
    print(f"[home] returning {arm_name} arm to its original joint position")
    move_to_joint_target(
        model,
        data,
        arm_name,
        home_q,
        settle_ticks=60,
        final_ticks=JOINT_FINAL_TICKS,
    )
    home_joint_ids, _, _ = arm_joint_indices(model, arm_name)
    home_error = float(np.max(np.abs(data.qpos[home_joint_ids] - home_q)))
    print(f"[home] maximum joint position error: {home_error:.6f} rad")
    if home_error > 1e-6:
        raise RuntimeError(
            f"{arm_name} arm did not reach its original joint position "
            f"(max error {home_error:.6f} rad)"
        )

    if viewer is not None:
        print("[viewer] task complete after placement recovery; arm is home.")
        print("[viewer] close the MuJoCo window or press Ctrl+C here to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


def run_canister_pick_and_place(
    *,
    args,
    model,
    data,
    planning_data,
    viewer,
    recovery_manager,
    failure_injector,
    _recovery_attempt: int = 0,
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
            confirm_before_execution=getattr(args, "interactive_recovery", False),
        )
        ino_result = execute_recovery_via_backend(
            failure,
            ino_outcome,
            model,
            data,
        )
        _require_verified_recovery(ino_result, "INO", "object_unavailable")
        if runtime.get_canister_body() != "replacement_canister":
            raise RuntimeError(
                "INO reported success but the active task object is not "
                "'replacement_canister'; refusing to continue."
            )
        if runtime.get_attachment() is not None:
            raise RuntimeError(
                "INO replacement completed with an unexpected active "
                "attachment; refusing to continue."
            )
        print(
            "[task-resume] INO verified; replacement_canister is active. "
            "Continuing with fresh perception."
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

        attachment = runtime.get_attachment()
        if attachment is not None:
            rel_pos = np.asarray(attachment["rel_pos"], dtype=float)
            rel_quat = np.asarray(attachment["rel_quat"], dtype=float)

            print("[attachment diagnostic] reference frame:",
                attachment["reference_frame"])
            print("[attachment diagnostic] object:",
                attachment["object_body_name"])
            print("[attachment diagnostic] relative position (m):",
                np.round(rel_pos, 6))
            print("[attachment diagnostic] relative position norm (mm):",
                round(float(np.linalg.norm(rel_pos) * 1000.0), 2))
            print("[attachment diagnostic] relative quaternion:",
                np.round(rel_quat, 6))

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
        # Inject breakage only after the canister has been visibly lifted.
        failure_injector.check("object_broken")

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

        # Diagnose the carried-object pose before releasing the attachment.
        active_object_name = runtime.get_canister_body()
        before_release_pos, _ = object_pose(model, data, active_object_name)
        print(
            "[diagnostic] object before release:",
            np.asarray(before_release_pos, dtype=float).copy(),
        )

        # Release attachment, open gripper, and allow the canister to settle.
        deactivate_kinematic_attachment()
        mujoco.mj_forward(model, data)
        after_detach_pos, _ = object_pose(model, data, active_object_name)
        print(
            "[diagnostic] object immediately after detach:",
            np.asarray(after_detach_pos, dtype=float).copy(),
        )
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

        # Report collision configuration and world-space geom positions for
        # the active task object after settling.
        active_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, runtime.get_canister_body()
        )
        print("[diagnostic] active object collision geometry:")
        if active_body_id < 0:
            print("[diagnostic] active object body was not found in the model")
        else:
            for geom_id in range(model.ngeom):
                if int(model.geom_bodyid[geom_id]) == active_body_id:
                    print(
                        "  ",
                        mujoco.mj_id2name(
                            model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                        ),
                        "contype =", int(model.geom_contype[geom_id]),
                        "conaffinity =", int(model.geom_conaffinity[geom_id]),
                        "world position =", data.geom_xpos[geom_id].copy(),
                    )

        # Dump contacts involving the active object and identify whether it
        # is supported by either tray body, another object, or the floor.
        active_geom_ids = {
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == active_body_id
        } if active_body_id >= 0 else set()
        print("[diagnostic] active object contacts after settling:")
        active_contact_count = 0
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            if geom1 not in active_geom_ids and geom2 not in active_geom_ids:
                continue
            active_contact_count += 1
            other_geom = geom2 if geom1 in active_geom_ids else geom1
            other_geom_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, other_geom
            )
            other_body = int(model.geom_bodyid[other_geom])
            other_body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, other_body
            )
            print(
                f"  contact {contact_index}: other_geom={other_geom_name!r}, "
                f"other_body={other_body_name!r}, "
                f"dist={float(contact.dist):.6f} m, "
                f"position={np.asarray(contact.pos).copy()}"
            )
        if active_contact_count == 0:
            print("[diagnostic] NO CONTACTS involving the active canister.")
        print("[diagnostic] tray/floor collision geoms:")
        for geom_id in range(model.ngeom):
            body_id = int(model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, body_id
            )
            if body_name in {"Pump1", "Pump2", "yellow_floor", "map"}:
                print(
                    "  ",
                    mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                    ),
                    "body =", body_name,
                    "contype =", int(model.geom_contype[geom_id]),
                    "conaffinity =", int(model.geom_conaffinity[geom_id]),
                    "world position =", data.geom_xpos[geom_id].copy(),
                )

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
            confirm_before_execution=getattr(args, "interactive_recovery", False),
        )

        if failure.stage == "pre_grasp":
            print("[recovery-execution] attempting validated INA recovery")
            early_result = execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                pre_grasp_pos=pre_pick,
                tool_rot=tool_rot,
            )
            _require_verified_recovery(early_result, "INA", "pre_grasp")
            if runtime.get_attachment() is not None:
                raise RuntimeError(
                    "INA pre-grasp recovery unexpectedly left an active "
                    "attachment; refusing to restart."
                )
        elif failure.stage == "grasp":
            print("[recovery-execution] attempting validated GOB recovery")
            early_result = execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                pre_grasp_pos=pre_pick,
                tool_rot=tool_rot,
            )
            _require_verified_recovery(early_result, "GOB", "grasp")
            if runtime.get_attachment() is not None:
                raise RuntimeError(
                    "GOB grasp recovery unexpectedly left an active "
                    "attachment; refusing to restart."
                )
        elif failure.stage == "object_broken":
            print("[recovery-execution] breakage detected; routing to INO")
            if runtime.get_canister_body() != "canister1":
                raise RuntimeError(
                    "INO breakage recovery expected the original canister; refusing substitution."
                )
            # Snapshot and expose the fragments before detaching the payload.
            show_broken_canister_fragments(model, data)
            deactivate_kinematic_attachment()
            if runtime.get_attachment() is not None:
                raise RuntimeError(
                    "Could not clear the broken canister attachment; refusing INO."
                )
            ino_result = execute_recovery_via_backend(
                failure, outcome, model, data
            )
            _require_verified_recovery(ino_result, "INO", "object_broken")
            if runtime.get_canister_body() != "replacement_canister":
                raise RuntimeError(
                    "INO did not activate replacement_canister; refusing restart."
                )
            if runtime.get_attachment() is not None:
                raise RuntimeError(
                    "INO completed with an active attachment; refusing restart."
                )
            print(
                "[task-resume] broken canister replaced by replacement_canister; "
                "restarting from perception."
            )
        elif failure.stage == "transfer":
            print("[recovery-execution] attempting validated GBB recovery")
            gbb_result = execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                last_safe_waypoint=transfer_start,
                carry_rot=carry_rot,
            )
            # Do not continue unless the backend confirms verified recovery.
            gbb_status = getattr(gbb_result, "status", None)
            gbb_status = getattr(gbb_status, "value", gbb_status)
            if isinstance(gbb_result, dict):
                gbb_status = gbb_result.get("status", gbb_status)
            if gbb_status != "SUCCEEDED":
                raise RuntimeError(
                    "GBB recovery did not report SUCCEEDED; refusing to resume."
                )
            if not getattr(gbb_result, "postconditions_verified", False) and not (
                isinstance(gbb_result, dict)
                and gbb_result.get("postconditions_verified") is True
            ):
                raise RuntimeError(
                    "GBB postconditions were not verified; refusing to resume."
                )
            if runtime.get_attachment() is None:
                raise RuntimeError(
                    "GBB recovery returned without an active attachment; "
                    "refusing to resume loaded transfer."
                )
            _continue_from_transfer_waypoint(
                args=args,
                model=model,
                data=data,
                planning_data=planning_data,
                viewer=viewer,
                failure_injector=failure_injector,
                arm_name=arm_name,
                transfer_start=np.asarray(transfer_start, dtype=float),
                # The original transfer endpoint is the pre-place pose.
                transfer_end=np.asarray(target_center, dtype=float)
                + np.array([0.0, 0.0, args.approach_height]),
                carry_rot=carry_rot,
                target_center=target_center,
            )
            return
        elif failure.stage == "lift":
            print(
                "[recovery-execution] attempting validated ESS controlled stop"
            )
            ess_result = execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                arm_name=arm_name,
            )
            _require_verified_recovery(ess_result, "ESS", "lift")
            if runtime.get_attachment() is None:
                raise RuntimeError(
                    "ESS safe hold completed but the carried-object attachment "
                    "is inactive; refusing to treat the hold as verified."
                )
            print(
                "[ESS] verified simulated safe hold. The task will not resume "
                "automatically after a controlled stop."
            )
        elif failure.stage == "insertion":
            print(
                "[recovery-execution] attempting validated INA insertion "
                "recovery"
            )
            ina_result = execute_recovery_via_backend(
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
            ina_status = getattr(ina_result, "status", None)
            ina_status = getattr(ina_status, "value", ina_status)
            if isinstance(ina_result, dict):
                ina_status = ina_result.get("status", ina_status)
            if ina_status != "SUCCEEDED":
                raise RuntimeError(
                    "INA insertion recovery did not report SUCCEEDED; "
                    "refusing to resume."
                )
            if not getattr(ina_result, "postconditions_verified", False) and not (
                isinstance(ina_result, dict)
                and ina_result.get("postconditions_verified") is True
            ):
                raise RuntimeError(
                    "INA insertion postconditions were not verified; "
                    "refusing to resume."
                )
            if runtime.get_attachment() is None:
                raise RuntimeError(
                    "INA recovery returned without an active attachment; "
                    "refusing to release or resume placement."
                )
            print(
                "[task-resume] INA verified; insertion pose restored with "
                "attachment active. Continuing to release and verify placement."
            )
            _complete_after_insertion_recovery(
                args=args,
                model=model,
                data=data,
                planning_data=planning_data,
                viewer=viewer,
                failure_injector=failure_injector,
                arm_name=arm_name,
                carry_rot=carry_rot,
                target_center=np.asarray(target_center, dtype=float),
            )
            return
        elif failure.stage == "placement":
            print(
                "[recovery-execution] attempting validated GOB placement "
                "recovery"
            )
            gob_result = execute_recovery_via_backend(
                failure,
                outcome,
                model,
                data,
                planning_data=planning_data,
                arm_name=arm_name,
                safe_placement_waypoint=placement_safe_waypoint,
                carry_rot=carry_rot,
            )
            gob_status = getattr(gob_result, "status", None)
            gob_status = getattr(gob_status, "value", gob_status)
            if isinstance(gob_result, dict):
                gob_status = gob_result.get("status", gob_status)
            if gob_status != "SUCCEEDED":
                raise RuntimeError(
                    "GOB placement recovery did not report SUCCEEDED; "
                    "refusing to resume placement."
                )
            if not getattr(gob_result, "postconditions_verified", False) and not (
                isinstance(gob_result, dict)
                and gob_result.get("postconditions_verified") is True
            ):
                raise RuntimeError(
                    "GOB placement postconditions were not verified; "
                    "refusing to resume placement."
                )
            if runtime.get_attachment() is None:
                raise RuntimeError(
                    "GOB placement recovery returned without an active "
                    "attachment; refusing to resume placement."
                )
            if placement_safe_waypoint is None or target_center is None:
                raise RuntimeError(
                    "Placement recovery is missing its saved waypoint or "
                    "target centre; refusing to resume."
                )
            print(
                "[task-resume] GOB verified; saved pre-place waypoint restored "
                "with attachment active. Continuing insertion and release."
            )
            _complete_after_placement_recovery(
                args=args,
                model=model,
                data=data,
                planning_data=planning_data,
                viewer=viewer,
                arm_name=arm_name,
                carry_rot=carry_rot,
                target_center=np.asarray(target_center, dtype=float),
            )
            return
        elif failure.stage == "perception":
            # HIC is intentionally a human handoff, not an autonomous motion
            # primitive. Do not retry perception or move the robot blindly.
            if runtime.get_attachment() is not None:
                raise RuntimeError(
                    "Perception HIC was requested while an object attachment "
                    "is active; refusing the handoff with an ambiguous payload."
                )
            print("[recovery-execution] HIC human-intervention handoff")
            _hold_for_human_intervention(viewer, failure.stage)
            return
        else:
            # Unknown stages remain fail-closed; never infer a motion plan.
            raise RuntimeError(
                f"No executable recovery handler is defined for failure "
                f"stage '{failure.stage}'. Robot motion is disabled."
            )

        # A successful pre-grasp or grasp recovery restores the canister to
        # its original, unheld state. In these two cases it is safe to restart
        # perception and the complete pick-and-place sequence. Do not blindly
        # restart after transfer/insertion/placement: those recoveries can leave
        # the canister attached at a waypoint and require stage-specific resume.
        if failure.stage in {"pre_grasp", "grasp", "object_broken"}:
            max_task_restarts = 2
            if _recovery_attempt >= max_task_restarts:
                raise RuntimeError(
                    f"Recovery succeeded for {failure.stage}, but the task "
                    f"did not complete after {max_task_restarts} restart(s)."
                )

            print(
                "[task-resume] recovery postconditions passed; restarting "
                "perception and pick-and-place from the restored canister state "
                f"(restart {_recovery_attempt + 1}/{max_task_restarts})."
            )
            retry_injector = FailureInjector(enabled=False, stage=None)
            return run_canister_pick_and_place(
                args=args,
                model=model,
                data=data,
                planning_data=planning_data,
                viewer=viewer,
                recovery_manager=recovery_manager,
                failure_injector=retry_injector,
                _recovery_attempt=_recovery_attempt + 1,
            )

        hold_viewer_after_recovery(viewer)
