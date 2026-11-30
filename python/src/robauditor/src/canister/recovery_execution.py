"""MuJoCo-specific execution of validated recovery plans and perturbations."""

import math
import numpy as np

from . import runtime
from .config import (
    ARM_SPECS,
    ARM_TO_USE,
    INITIAL_CANISTER_BODY,
    REPLACEMENT_CANISTER_BODY,
)
from .scene import named_id, get_name_id
from .attachment import (
    object_pose,
    update_kinematic_attachment,
)
from .motion import move_to_pose
from .gripper import (
    set_gripper,
    diagnose_canister_gripper_contacts,
)
from .kinematics import arm_joint_indices
from .visualization import sync_viewer

from recovery.execution_coordinator import RecoveryExecutionCoordinator
from recovery.mujoco_recovery_backend import (
    build_mujoco_recovery_backend,
    make_mujoco_recovery_callbacks,
)
from recovery.simulation_recovery_adapter import build_failure_context


def _attachment_reference_pose(data, attachment):
    """Return the live pose of the attachment reference frame.

    Current attachments are relative to the controlled tool site (site_id).
    The mount_id branch preserves compatibility with older attachment states.
    """
    if "site_id" in attachment:
        site_id = int(attachment["site_id"])
        return (
            np.asarray(data.site_xpos[site_id], dtype=float).copy(),
            np.asarray(data.site_xmat[site_id], dtype=float).reshape(3, 3).copy(),
        )
    if "mount_id" in attachment:
        mount_id = int(attachment["mount_id"])
        return (
            np.asarray(data.xpos[mount_id], dtype=float).copy(),
            np.asarray(data.xmat[mount_id], dtype=float).reshape(3, 3).copy(),
        )
    raise RuntimeError(
        "Active attachment has neither site_id nor legacy mount_id reference."
    )


def _find_free_joint_id(model, body_id: int, body_name: str) -> int:
    """Return a body's free-joint ID, or raise a descriptive error."""
    mujoco = runtime.get_mujoco()
    for joint_id in range(model.njnt):
        if (
            int(model.jnt_bodyid[joint_id]) == int(body_id)
            and int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ):
            return joint_id
    raise RuntimeError(f"Body '{body_name}' has no free joint.")


def execute_gob_pre_grasp_recovery(
    model, data, planning_data, arm_name, pre_grasp_pos, tool_rot, recovery_plan
):
    """Execute and verify the narrowly scoped grasp-failure GOB recovery."""

    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("GOB recovery requires a validated recovery plan.")

    if RecoveryStrategy.GOB not in recovery_plan.strategies:
        raise RuntimeError("Recovery plan does not contain the GOB strategy.")

    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one GOB recovery action.")

    if recovery_plan.actions[0].name != "return_to_pre_grasp":
        raise RuntimeError("Unexpected GOB recovery action.")

    if runtime.get_attachment() is not None:
        raise RuntimeError("Cannot execute grasp-failure GOB while an attachment is active.")

    canister_before, _ = object_pose(model, data, runtime.get_canister_body())

    print("[recovery-execution] opening gripper before retreat")
    # set_gripper(model, data, arm_name, 0.0, ticks=220)
    
    for opening_command in (180.0, 140.0, 100.0, 60.0, 20.0, 0.0):
        print(
            f"[recovery-execution] gradual gripper release: "
            f"command={opening_command:.0f}"
        )
        set_gripper(
            model, data, arm_name, opening_command, ticks=75,
            diagnostic_body=runtime.get_canister_body(),
        )
        diagnose_canister_gripper_contacts(model, data, arm_name)

        canister_position, _ = object_pose(model, data, runtime.get_canister_body())

        # Read the free-joint linear velocity to determine whether the
        # canister is moving after pad contact has disappeared.
        canister_body_id = get_name_id(
            model, runtime.get_mujoco().mjtObj.mjOBJ_BODY, runtime.get_canister_body()
        )
        canister_joint_id = -1
        for joint_id in range(model.njnt):
            if (
                int(model.jnt_bodyid[joint_id]) == canister_body_id
                and int(model.jnt_type[joint_id])
                == int(runtime.get_mujoco().mjtJoint.mjJNT_FREE)
            ):
                canister_joint_id = joint_id
                break

        if canister_joint_id < 0:
            raise RuntimeError("Canister free joint was not found.")

        velocity_address = int(model.jnt_dofadr[canister_joint_id])
        linear_velocity = data.qvel[
            velocity_address:velocity_address + 3
        ].copy()
        linear_speed = float(np.linalg.norm(linear_velocity))

        print(
            "[recovery-diagnostic] canister linear velocity: "
            f"{linear_speed:.5f} m/s "
            f"(x={linear_velocity[0]:.5f}, "
            f"y={linear_velocity[1]:.5f}, "
            f"z={linear_velocity[2]:.5f})"
        )

        displacement = float(
            np.linalg.norm(canister_position - canister_before)
        )

        print(
            "[recovery-diagnostic] displacement during release: "
            f"{displacement * 1000:.1f} mm"
        )

        if displacement > 0.005:
            raise RuntimeError(
                "GOB release stopped: canister displacement exceeded 5 mm "
                f"({displacement * 1000:.1f} mm)."
            )

    canister_after_open, _ = object_pose(model, data, runtime.get_canister_body())
    opening_displacement = float(
        np.linalg.norm(canister_after_open - canister_before)
    )
    print(
        "[recovery-diagnostic] displacement after gripper opening: "
        f"{opening_displacement * 1000:.1f} mm"
    )

    print("[recovery-execution] returning to pre-grasp waypoint")
    move_to_pose(
        model, data, planning_data, arm_name,
        pre_grasp_pos, tool_rot, "GOB-return-to-pre-grasp"
    )

    site_id = get_name_id(
        model, runtime.get_mujoco().mjtObj.mjOBJ_SITE, ARM_SPECS[arm_name]["site"]
    )
    position_error = float(
        np.linalg.norm(data.site_xpos[site_id] - np.asarray(pre_grasp_pos))
    )

    canister_after, _ = object_pose(model, data, runtime.get_canister_body())
    retreat_displacement = float(
        np.linalg.norm(canister_after - canister_after_open)
    )
    canister_displacement = float(np.linalg.norm(canister_after - canister_before))

    print(
        "[recovery-diagnostic] additional displacement during retreat: "
        f"{retreat_displacement * 1000:.1f} mm"
    )

    if runtime.get_attachment() is not None:
        raise RuntimeError("GOB postcondition failed: attachment is active.")

    if position_error > 0.012:
        raise RuntimeError(
            f"GOB postcondition failed: pre-grasp position error "
            f"{position_error:.4f} m."
        )

    if canister_displacement > 0.005:
        raise RuntimeError(
            f"GOB postcondition failed: canister moved "
            f"{canister_displacement:.4f} m."
        )

    print("[recovery-execution] postconditions: PASS")
    print(f"[recovery-execution] pre-grasp position error: {position_error * 1000:.1f} mm")
    print(f"[recovery-execution] canister displacement: {canister_displacement * 1000:.1f} mm")
    print("[recovery-execution] kinematic attachment: inactive")

    return True




def execute_ina_pregrasp_recovery(
    model, data, planning_data, arm_name, pre_grasp_pos, tool_rot,
    recovery_plan,
):
    """Execute a validated INA by adding a raised staging waypoint."""

    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("INA recovery requires a validated recovery plan.")

    if RecoveryStrategy.INA not in recovery_plan.strategies:
        raise RuntimeError("Recovery plan does not contain the INA strategy.")

    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one INA recovery action.")

    if recovery_plan.actions[0].name != "replan_pre_grasp":
        raise RuntimeError("Unexpected INA recovery action.")

    if runtime.get_attachment() is not None:
        raise RuntimeError(
            "Pre-grasp INA must not run while a canister attachment is active."
        )

    site_id = get_name_id(
        model, runtime.get_mujoco().mjtObj.mjOBJ_SITE, ARM_SPECS[arm_name]["site"]
    )
    start_position = data.site_xpos[site_id].copy()
    canister_before, _ = object_pose(model, data, runtime.get_canister_body())
    pre_grasp_pos = np.asarray(pre_grasp_pos, dtype=float)

    if start_position.shape != (3,) or pre_grasp_pos.shape != (3,):
        raise RuntimeError("INA approach positions must be 3D vectors.")
    if not np.all(np.isfinite(start_position)) or not np.all(np.isfinite(pre_grasp_pos)):
        raise RuntimeError("INA approach positions must be finite.")

    # Add a raised staging waypoint above the straight-line approach.
    # This is a deterministic task-level alternate approach, not a full
    # collision-free motion planner.
    staging_pos = 0.5 * (start_position + pre_grasp_pos)
    staging_pos[2] = max(start_position[2], pre_grasp_pos[2]) + 0.08

    print("[recovery-execution] INA adding raised pre-grasp staging waypoint")
    move_to_pose(
        model, data, planning_data, arm_name,
        staging_pos, tool_rot, "INA-raised-staging-waypoint"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        pre_grasp_pos, tool_rot, "INA-replanned-pre-grasp"
    )

    staging_error = float(
        np.linalg.norm(data.site_xpos[site_id] - pre_grasp_pos)
    )
    canister_after, _ = object_pose(model, data, runtime.get_canister_body())
    canister_displacement = float(
        np.linalg.norm(canister_after - canister_before)
    )

    if staging_error > 0.012:
        raise RuntimeError(
            "INA postcondition failed: replanned pre-grasp position error "
            f"{staging_error:.4f} m."
        )
    if runtime.get_attachment() is not None:
        raise RuntimeError("INA postcondition failed: unexpected attachment is active.")
    if canister_displacement > 0.005:
        raise RuntimeError(
            "INA postcondition failed: canister moved "
            f"{canister_displacement:.4f} m."
        )

    print("[recovery-execution] INA postconditions: PASS")
    print(
        "[recovery-execution] replanned pre-grasp position error: "
        f"{staging_error * 1000:.1f} mm"
    )
    print(
        "[recovery-execution] canister displacement: "
        f"{canister_displacement * 1000:.1f} mm"
    )
    print("[recovery-execution] kinematic attachment: inactive")

    return True


def execute_gbb_transfer_recovery(
    model, data, planning_data, arm_name, last_safe_waypoint, carry_rot,
    recovery_plan,
):
    """Return an attached canister to the last safe transfer waypoint."""

    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("GBB recovery requires a validated recovery plan.")

    if RecoveryStrategy.GBB not in recovery_plan.strategies:
        raise RuntimeError("Recovery plan does not contain the GBB strategy.")

    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one GBB recovery action.")

    if recovery_plan.actions[0].name != "return_to_last_safe_waypoint":
        raise RuntimeError("Unexpected GBB recovery action.")

    if runtime.get_attachment() is None:
        raise RuntimeError(
            "Cannot execute transfer-stage GBB without an active canister attachment."
        )

    waypoint = np.asarray(last_safe_waypoint, dtype=float)
    if waypoint.shape != (3,) or not np.all(np.isfinite(waypoint)):
        raise RuntimeError("GBB last-safe waypoint must be a finite 3D position.")

    attachment = runtime.get_attachment()
    object_id = int(attachment["object_id"])
    site_id = get_name_id(
        model, runtime.get_mujoco().mjtObj.mjOBJ_SITE, ARM_SPECS[arm_name]["site"]
    )

    canister_before, _ = object_pose(model, data, runtime.get_canister_body())

    print(
        "[recovery-execution] GBB returning attached canister "
        "to last safe transfer waypoint"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        waypoint, carry_rot, "GBB-last-safe-transfer-waypoint"
    )

    waypoint_error = float(
        np.linalg.norm(data.site_xpos[site_id] - waypoint)
    )
    canister_after, _ = object_pose(model, data, runtime.get_canister_body())

    # Verify that the simulator-side attachment is still active and that
    # the canister pose agrees with the stored mount-relative attachment.
    if runtime.get_attachment() is None:
        raise RuntimeError("GBB postcondition failed: attachment was lost.")

    mount_pos, mount_rot = _attachment_reference_pose(data, attachment)
    expected_canister_pos = (
        mount_pos + mount_rot @ np.asarray(attachment["rel_pos"], dtype=float)
    )
    attachment_error = float(
        np.linalg.norm(data.xpos[object_id] - expected_canister_pos)
    )
    canister_motion = float(
        np.linalg.norm(canister_after - canister_before)
    )

    if waypoint_error > 0.012:
        raise RuntimeError(
            "GBB postcondition failed: last-safe waypoint error "
            f"{waypoint_error:.4f} m."
        )

    if attachment_error > 0.005:
        raise RuntimeError(
            "GBB postcondition failed: canister is not following the "
            f"kinematic attachment (error={attachment_error:.4f} m)."
        )

    print("[recovery-execution] GBB postconditions: PASS")
    print(
        "[recovery-execution] last-safe waypoint position error: "
        f"{waypoint_error * 1000:.1f} mm"
    )
    print(
        "[recovery-execution] canister movement during return: "
        f"{canister_motion * 1000:.1f} mm"
    )
    print(
        "[recovery-execution] mount-relative attachment error: "
        f"{attachment_error * 1000:.2f} mm"
    )
    print("[recovery-execution] kinematic attachment: active")

    return True

def execute_gob_placement_recovery(
    model, data, planning_data, arm_name, safe_placement_waypoint,
    carry_rot, recovery_plan,
):
    """Execute a validated GOB return to a safe placement waypoint.

    The canister remains attached while the arm returns to the saved waypoint.
    This is a task-level waypoint recovery, not a collision-checked planner.
    """
    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("Placement GOB requires a validated recovery plan.")
    if recovery_plan.strategies != [RecoveryStrategy.GOB]:
        raise RuntimeError("Placement recovery must contain only the GOB strategy.")
    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one placement GOB action.")
    if recovery_plan.actions[0].name != "return_to_placement_waypoint":
        raise RuntimeError(
            "Unexpected placement GOB action "
            f"'{recovery_plan.actions[0].name}'."
        )
    if runtime.get_attachment() is None:
        raise RuntimeError(
            "Placement GOB requires the canister to remain attached."
        )

    waypoint = np.asarray(safe_placement_waypoint, dtype=float)
    carry_rot = np.asarray(carry_rot, dtype=float)
    if waypoint.shape != (3,) or not np.all(np.isfinite(waypoint)):
        raise RuntimeError("Safe placement waypoint must be a finite 3D position.")
    if carry_rot.shape != (3, 3) or not np.all(np.isfinite(carry_rot)):
        raise RuntimeError("Carry orientation must be a finite 3x3 rotation matrix.")

    attachment = runtime.get_attachment()
    object_id = int(attachment["object_id"])
    site_id = get_name_id(
        model, runtime.get_mujoco().mjtObj.mjOBJ_SITE, ARM_SPECS[arm_name]["site"]
    )

    object_start = data.xpos[object_id].copy()
    mount_pos, mount_rot = _attachment_reference_pose(data, attachment)
    rel_start = mount_rot.T @ (object_start - mount_pos)

    start_tool = data.site_xpos[site_id].copy()
    print(
        "[recovery-execution] GOB placement returning to saved safe waypoint "
        f"{np.round(waypoint, 4).tolist()}"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        waypoint, carry_rot, "GOB-safe-placement-waypoint"
    )

    final_tool = data.site_xpos[site_id].copy()
    waypoint_error = float(np.linalg.norm(final_tool - waypoint))
    object_end = data.xpos[object_id].copy()
    object_motion = float(np.linalg.norm(object_end - object_start))
    mount_pos_end, mount_rot_end = _attachment_reference_pose(data, attachment)
    rel_end = mount_rot_end.T @ (object_end - mount_pos_end)
    attachment_error = float(np.linalg.norm(rel_end - rel_start))

    if runtime.get_attachment() is None:
        raise RuntimeError("Placement GOB failed: attachment was lost.")
    if waypoint_error > 0.012:
        raise RuntimeError(
            f"Placement GOB waypoint error {waypoint_error*1000:.1f} mm exceeds 12 mm."
        )
    if attachment_error > 0.005:
        raise RuntimeError(
            "Placement GOB attachment error "
            f"{attachment_error*1000:.2f} mm exceeds 5 mm."
        )
    if object_motion < 0.010:
        raise RuntimeError(
            "Placement GOB failed: canister did not move with the robot."
        )

    print("[recovery-execution] GOB placement postconditions: PASS")
    print(
        f"[recovery-execution] safe-waypoint error: {waypoint_error*1000:.1f} mm"
    )
    print(
        f"[recovery-execution] canister movement during return: "
        f"{object_motion*1000:.1f} mm"
    )
    print(
        f"[recovery-execution] mount-relative attachment error: "
        f"{attachment_error*1000:.2f} mm"
    )
    print("[recovery-execution] canister attachment: active")
    print(
        "[recovery-execution] GOB placement recovery: SUCCEEDED "
        "(saved waypoint return; not collision-checked planning)"
    )
    return True


def execute_ina_insertion_recovery(
    model, data, planning_data, arm_name, target_center, carry_rot,
    recovery_plan, approach_height=0.12,
):
    """Execute a validated INA insertion re-plan while retaining the grasp.

    Adds a raised lateral-clearance waypoint, returns to a centered approach
    pose above the opening, then performs the final insertion. This is a
    deterministic task-level alternate approach, not collision-checked motion
    planning or a guarantee of clearance from every scene object.
    """
    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("Insertion INA requires a validated recovery plan.")
    if recovery_plan.strategies != [RecoveryStrategy.INA]:
        raise RuntimeError("Insertion recovery must contain only the INA strategy.")
    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one insertion INA action.")
    if recovery_plan.actions[0].name != "replan_insertion":
        raise RuntimeError(
            f"Unexpected INA action '{recovery_plan.actions[0].name}'."
        )
    if runtime.get_attachment() is None:
        raise RuntimeError(
            "Insertion INA requires the canister to remain attached to the gripper."
        )

    target_center = np.asarray(target_center, dtype=float)
    carry_rot = np.asarray(carry_rot, dtype=float)
    if target_center.shape != (3,) or not np.all(np.isfinite(target_center)):
        raise RuntimeError("Insertion target must be a finite 3D position.")
    if carry_rot.shape != (3, 3) or not np.all(np.isfinite(carry_rot)):
        raise RuntimeError("Carry orientation must be a finite 3x3 rotation matrix.")

    attachment = runtime.get_attachment()
    object_id = int(attachment["object_id"])
    site_id = get_name_id(
        model, runtime.get_mujoco().mjtObj.mjOBJ_SITE, ARM_SPECS[arm_name]["site"]
    )

    def attachment_error_now():
        mount_pos, mount_rot = _attachment_reference_pose(data, attachment)
        expected = (
            mount_pos
            + mount_rot @ np.asarray(attachment["rel_pos"], dtype=float)
        )
        return float(np.linalg.norm(data.xpos[object_id] - expected))

    object_start = data.xpos[object_id].copy()
    initial_attachment_error = attachment_error_now()
    if initial_attachment_error > 0.005:
        raise RuntimeError(
            "Insertion INA stopped: canister was already outside its attachment "
            f"tolerance ({initial_attachment_error*1000:.2f} mm)."
        )

    current_tool = data.site_xpos[site_id].copy()
    centered_approach = target_center + np.array(
        [0.0, 0.0, max(float(approach_height), 0.10)], dtype=float
    )

    # Choose a modest horizontal offset relative to the target. The raised
    # waypoint creates a distinct approach sequence without changing the
    # target opening or releasing the canister.
    lateral_offset = np.array([0.035, 0.0, 0.0], dtype=float)
    clearance_waypoint = current_tool.copy()
    clearance_waypoint[2] = max(
        current_tool[2], centered_approach[2]
    ) + 0.035
    offset_waypoint = clearance_waypoint + lateral_offset

    print(
        "[recovery-execution] INA replanning insertion with raised "
        "lateral-clearance approach"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        clearance_waypoint, carry_rot, "INA-insertion-raised-clearance"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        offset_waypoint, carry_rot, "INA-insertion-lateral-waypoint"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        centered_approach, carry_rot, "INA-insertion-centered-approach"
    )
    move_to_pose(
        model, data, planning_data, arm_name,
        target_center, carry_rot, "INA-replanned-insertion"
    )

    tool_error = float(
        np.linalg.norm(data.site_xpos[site_id] - target_center)
    )
    object_end = data.xpos[object_id].copy()
    object_motion = float(np.linalg.norm(object_end - object_start))
    final_attachment_error = attachment_error_now()

    if runtime.get_attachment() is None:
        raise RuntimeError("Insertion INA postcondition failed: attachment was lost.")
    if tool_error > 0.012:
        raise RuntimeError(
            "Insertion INA postcondition failed: insertion pose error "
            f"{tool_error*1000:.1f} mm."
        )
    if final_attachment_error > 0.005:
        raise RuntimeError(
            "Insertion INA postcondition failed: mount-relative attachment error "
            f"{final_attachment_error*1000:.2f} mm."
        )
    if object_motion < 0.020:
        raise RuntimeError(
            "Insertion INA postcondition failed: canister did not move with "
            "the insertion approach."
        )

    print("[recovery-execution] INA insertion postconditions: PASS")
    print(
        "[recovery-execution] insertion tool-position error: "
        f"{tool_error*1000:.1f} mm"
    )
    print(
        "[recovery-execution] canister motion during approach: "
        f"{object_motion*1000:.1f} mm"
    )
    print(
        "[recovery-execution] mount-relative attachment error: "
        f"{final_attachment_error*1000:.2f} mm"
    )
    print("[recovery-execution] canister attachment: active")
    print(
        "[recovery-execution] INA insertion recovery: SUCCEEDED "
        "(deterministic alternate approach; not collision-checked planning)"
    )
    return True


def execute_ess_stop_recovery(model, data, arm_name, recovery_plan,
                              hold_ticks: int = 100):
    """Execute a bounded ESS stop and verify the robot/object remain stationary.

    This is a simulator-level controlled hold, not a certified emergency stop
    and not a real-robot safety controller. The kinematic attachment is retained
    so a carried canister is not intentionally released during the stop.
    """
    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("ESS recovery requires a validated recovery plan.")
    if recovery_plan.strategies != [RecoveryStrategy.ESS]:
        raise RuntimeError("ESS recovery must contain only the ESS strategy.")
    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one ESS recovery action.")

    action = recovery_plan.actions[0]
    if action.name != "stop_robot":
        raise RuntimeError(
            f"Unexpected ESS action '{action.name}'; expected 'stop_robot'."
        )
    risk = action.estimated_risk
    if (risk is None or isinstance(risk, bool)
            or not isinstance(risk, (int, float))
            or not 0.0 <= float(risk) <= 0.7):
        raise RuntimeError("ESS stop action has missing or unacceptable risk.")

    qpos_ids, qvel_ids, actuator_ids = arm_joint_indices(model, arm_name)
    start_q = data.qpos[qpos_ids].copy()
    start_site_id = get_name_id(
        model, runtime.get_mujoco().mjtObj.mjOBJ_SITE, ARM_SPECS[arm_name]["site"]
    )
    start_tool = data.site_xpos[start_site_id].copy()

    attachment = runtime.get_attachment()
    attached_object_start = None
    attached_rel_start = None
    if attachment is not None:
        object_id = attachment["object_id"]
        attached_object_start = data.xpos[object_id].copy()
        mount_pos, mount_rot = _attachment_reference_pose(data, attachment)
        attached_rel_start = mount_rot.T @ (attached_object_start - mount_pos)

    # Hold the current joint configuration and clear arm joint velocities.
    data.ctrl[actuator_ids] = start_q
    data.qvel[qvel_ids] = 0.0
    runtime.get_mujoco().mj_forward(model, data)
    update_kinematic_attachment(model, data)
    runtime.get_mujoco().mj_forward(model, data)

    print(
        f"[recovery-execution] ESS controlled stop requested for {arm_name} arm; "
        f"holding current configuration for {hold_ticks} simulation steps"
    )

    for _ in range(hold_ticks):
        data.ctrl[actuator_ids] = start_q
        data.qvel[qvel_ids] = 0.0
        runtime.get_mujoco().mj_step(model, data)
        # The demo moves joints kinematically; retain the simulator-side
        # attachment while confirming the arm has not been commanded elsewhere.
        update_kinematic_attachment(model, data)
        runtime.get_mujoco().mj_forward(model, data)
        sync_viewer()

    final_q = data.qpos[qpos_ids].copy()
    joint_drift = float(np.max(np.abs(final_q - start_q)))
    final_tool = data.site_xpos[start_site_id].copy()
    tool_drift = float(np.linalg.norm(final_tool - start_tool))

    if joint_drift > 0.005 or tool_drift > 0.005:
        raise RuntimeError(
            "ESS hold verification failed: "
            f"joint drift={joint_drift:.6f} rad, tool drift={tool_drift*1000:.2f} mm"
        )

    object_drift = None
    attachment_error = None
    if attachment is not None:
        object_id = attachment["object_id"]
        final_object = data.xpos[object_id].copy()
        object_drift = float(np.linalg.norm(final_object - attached_object_start))
        mount_pos, mount_rot = _attachment_reference_pose(data, attachment)
        final_rel = mount_rot.T @ (final_object - mount_pos)
        attachment_error = float(np.linalg.norm(final_rel - attached_rel_start))
        if object_drift > 0.005 or attachment_error > 0.005:
            raise RuntimeError(
                "ESS object-hold verification failed: "
                f"object drift={object_drift*1000:.2f} mm, "
                f"mount-relative error={attachment_error*1000:.2f} mm"
            )

    print(
        "[recovery-execution] ESS safe-hold checks PASS: "
        f"joint drift={joint_drift:.6f} rad, tool drift={tool_drift*1000:.2f} mm"
    )
    if object_drift is not None:
        print(
            "[recovery-execution] carried-object hold PASS: "
            f"object drift={object_drift*1000:.2f} mm, "
            f"mount-relative error={attachment_error*1000:.2f} mm"
        )
    print(
        "[recovery-execution] ESS recovery: SUCCEEDED "
        "(simulated controlled hold; not a certified emergency stop)"
    )
    return True


def show_broken_canister_fragments(model, data):
    """Reveal irregular translucent mesh shards scattered over the tabletop."""
    from .scene import BROKEN_FRAGMENT_BODIES

    mujoco = runtime.get_mujoco()
    original_id = get_name_id(
        model, mujoco.mjtObj.mjOBJ_BODY, INITIAL_CANISTER_BODY
    )
    original_joint_id = _find_free_joint_id(
        model, original_id, INITIAL_CANISTER_BODY
    )
    original_qpos_address = int(model.jnt_qposadr[original_joint_id])

    # The breakage trigger occurs after lifting. Use the compiled initial
    # free-joint pose to recover the canister's original tabletop footprint.
    initial_pose = np.asarray(
        model.qpos0[original_qpos_address:original_qpos_address + 7],
        dtype=float,
    ).copy()
    origin = initial_pose[:3]
    quaternion = initial_pose[3:7]
    qnorm = float(np.linalg.norm(quaternion))
    if qnorm < 1e-8:
        raise RuntimeError("Initial canister orientation quaternion is invalid.")
    w, x, y, z = quaternion / qnorm
    initial_yaw = math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )

    # Find the named tabletop collision box anywhere in the body hierarchy.
    # In this Tracy MJCF, table_collision is attached to child body "table",
    # which is nested beneath "map"; it is NOT attached directly to "map".
    mujoco.mj_forward(model, data)
    table_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision"
    )
    if table_geom_id < 0:
        raise RuntimeError(
            "The compiled model has no geom named 'table_collision'. "
            "Cannot determine a reliable tabletop contact height."
        )
    if int(model.geom_type[table_geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        raise RuntimeError(
            "'table_collision' exists but is not a box geom; "
            "cannot calculate its top surface using box dimensions."
        )

    table_centre = np.asarray(data.geom_xpos[table_geom_id], dtype=float)
    table_rotation = np.asarray(
        data.geom_xmat[table_geom_id], dtype=float
    ).reshape(3, 3)
    table_half_size = np.asarray(
        model.geom_size[table_geom_id], dtype=float
    )
    canister_in_table_frame = table_rotation.T @ (origin - table_centre)
    if (
        abs(canister_in_table_frame[0]) > table_half_size[0] + 0.01
        or abs(canister_in_table_frame[1]) > table_half_size[1] + 0.01
    ):
        raise RuntimeError(
            "The original canister footprint is outside table_collision; "
            "refusing to place visual shards on an unrelated surface."
        )

    table_surface_z = float(
        table_centre[2]
        + np.dot(np.abs(table_rotation[2, :]), table_half_size)
    )
    table_geom_name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, table_geom_id
    ) or "table_collision"
    print(
        f"[breakage] tabletop support: {table_geom_name}, "
        f"body_id={int(model.geom_bodyid[table_geom_id])}, "
        f"surface_z={table_surface_z:.4f} m"
    )

    # Offsets deliberately spread fragments around, rather than under, the
    # original canister footprint. Small roll/pitch variations add depth.
    scatter = (
        (-0.058, -0.020, -0.75, -0.05,  0.06),
        (-0.030,  0.043,  0.28,  0.08, -0.04),
        ( 0.014,  0.060,  1.10, -0.06,  0.07),
        ( 0.058,  0.025, -0.92,  0.04,  0.02),
        ( 0.052, -0.035,  0.62, -0.08, -0.05),
        ( 0.008, -0.064, -1.28,  0.05,  0.08),
        (-0.050,  0.035,  0.92, -0.03, -0.07),
        ( 0.034,  0.006, -0.25,  0.07,  0.04),
    )

    def euler_quaternion(roll, pitch, yaw):
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        return np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=float)

    for name, (local_x, local_y, yaw_offset, roll, pitch) in zip(
        BROKEN_FRAGMENT_BODIES, scatter
    ):
        body_id = get_name_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        joint_id = _find_free_joint_id(model, body_id, name)
        qadr = int(model.jnt_qposadr[joint_id])
        dadr = int(model.jnt_dofadr[joint_id])

        c, sn = math.cos(initial_yaw), math.sin(initial_yaw)
        shard_quaternion = euler_quaternion(
            roll, pitch, initial_yaw + yaw_offset
        )
        world_position = np.array([
            origin[0] + c * local_x - sn * local_y,
            origin[1] + sn * local_x + c * local_y,
            table_surface_z,
        ], dtype=float)
        data.qpos[qadr:qadr + 3] = world_position
        data.qpos[qadr + 3:qadr + 7] = shard_quaternion
        data.qvel[dadr:dadr + 6] = 0.0

        geom_ids = [
            gid for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) == body_id
        ]
        if not geom_ids:
            raise RuntimeError(f"Broken fragment '{name}' has no visual geom.")

        # Compute the lowest point of this rotated mesh relative to its free
        # body origin. The collision box's top is 5 mm below the visible
        # tabletop mesh surface in the Tracy scene. Add a 6.5 mm clearance
        # above the collision top so the shard sits visibly just above the
        # rendered tabletop rather than intersecting its visual mesh. This
        # accounts for each shard's tilt and compiled mesh vertices.
        body_rotation_flat = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(body_rotation_flat, shard_quaternion)
        body_rotation = body_rotation_flat.reshape(3, 3)
        lowest_world_offset_z = float("inf")
        for geom_id in geom_ids:
            if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mesh_id = int(model.geom_dataid[geom_id])
            vertex_start = int(model.mesh_vertadr[mesh_id])
            vertex_count = int(model.mesh_vertnum[mesh_id])
            vertices = np.asarray(
                model.mesh_vert[vertex_start:vertex_start + vertex_count],
                dtype=float,
            )
            geom_quaternion = np.asarray(
                model.geom_quat[geom_id], dtype=float
            )
            geom_rotation_flat = np.zeros(9, dtype=float)
            mujoco.mju_quat2Mat(geom_rotation_flat, geom_quaternion)
            geom_rotation = geom_rotation_flat.reshape(3, 3)
            geom_position = np.asarray(model.geom_pos[geom_id], dtype=float)
            body_local_vertices = (
                geom_position[None, :]
                + (geom_rotation @ vertices.T).T
            )
            world_local_vertices = (body_rotation @ body_local_vertices.T).T
            lowest_world_offset_z = min(
                lowest_world_offset_z,
                float(np.min(world_local_vertices[:, 2])),
            )

        if not np.isfinite(lowest_world_offset_z):
            raise RuntimeError(
                f"Could not calculate mesh bounds for broken fragment '{name}'."
            )
        tabletop_visual_clearance = 0.0065
        world_position[2] = (
            table_surface_z - lowest_world_offset_z
            + tabletop_visual_clearance
        )
        data.qpos[qadr:qadr + 3] = world_position

        for geom_id in geom_ids:
            # Preserve the translucent bottle tint authored in scene.py.
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0

        print(
            f"[breakage] {name}: mesh shard resting position="
            f"({world_position[0]:.3f}, {world_position[1]:.3f}, "
            f"{world_position[2]:.3f})"
        )

    # Hide the intact original after all visual shards have been positioned.
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) == original_id:
            model.geom_rgba[geom_id, 3] = 0.0
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0

    mujoco.mj_forward(model, data)
    viewer = runtime.get_active_viewer()
    if viewer is not None:
        try:
            viewer.cam.lookat[:] = np.array([
                origin[0], origin[1], table_surface_z + 0.025
            ])
            viewer.cam.distance = 0.36
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -28.0
        except (AttributeError, TypeError, ValueError) as exc:
            print(f"[breakage] viewer camera could not be repositioned: {exc}")

    sync_viewer()
    print(
        "[breakage] intact canister hidden; eight irregular translucent "
        "bottle-wall mesh shards revealed on the tabletop"
    )
    print(
        "[breakage] inspection pause: inspect the mesh shards in MuJoCo, "
        "then press Enter in this terminal to continue with INO."
    )
    try:
        input()
    except EOFError:
        print(
            "[breakage] no interactive terminal available; continuing "
            "without inspection pause."
        )


def execute_ino_replacement_recovery(model, data, recovery_plan):
    """Activate a precompiled replacement canister at the scene's initial pose.

    The original object may be elevated or displaced when breakage is detected.
    INO must not copy that failure-time pose: the task restarts from perception
    and expects a fresh object at the original scene location. The replacement
    pose is therefore restored from the model's compiled initial qpos (qpos0).
    This is deterministic MuJoCo scene substitution, not physical acquisition
    or grasp verification.
    """

    from recovery.models import PlanStatus, RecoveryStrategy

    if recovery_plan is None or recovery_plan.status != PlanStatus.VALIDATED:
        raise RuntimeError("INO recovery requires a validated recovery plan.")
    if RecoveryStrategy.INO not in recovery_plan.strategies:
        raise RuntimeError("Recovery plan does not contain the INO strategy.")
    if len(recovery_plan.actions) != 1:
        raise RuntimeError("Expected exactly one INO recovery action.")

    action = recovery_plan.actions[0]
    if action.name != "introduce_replacement_canister":
        raise RuntimeError(f"Unexpected INO action: {action.name}")

    expected_parameters = {
        "missing_object": "canister",
        "replacement_object": REPLACEMENT_CANISTER_BODY,
        "replacement_type": "canister",
    }
    if action.parameters != expected_parameters:
        raise RuntimeError(
            "INO action parameters do not match the configured replacement: "
            f"{action.parameters}"
        )

    if runtime.get_canister_body() != INITIAL_CANISTER_BODY:
        raise RuntimeError(
            "INO replacement can only be activated once from the original canister."
        )

    if runtime.get_attachment() is not None:
        raise RuntimeError(
            "INO replacement cannot run while a kinematic attachment is active."
        )

    mujoco = runtime.get_mujoco()
    original_body_id = get_name_id(
        model, mujoco.mjtObj.mjOBJ_BODY, INITIAL_CANISTER_BODY
    )
    replacement_body_id = get_name_id(
        model, mujoco.mjtObj.mjOBJ_BODY, REPLACEMENT_CANISTER_BODY
    )
    original_joint_id = _find_free_joint_id(
        model, original_body_id, INITIAL_CANISTER_BODY
    )
    replacement_joint_id = _find_free_joint_id(
        model, replacement_body_id, REPLACEMENT_CANISTER_BODY
    )
    original_qpos_address = int(model.jnt_qposadr[original_joint_id])
    replacement_qpos_address = int(model.jnt_qposadr[replacement_joint_id])
    original_dof_address = int(model.jnt_dofadr[original_joint_id])
    replacement_dof_address = int(model.jnt_dofadr[replacement_joint_id])

    # Keep the failure-time pose only for moving the unavailable original
    # away. Do not use it as the replacement pose: at object_broken this pose
    # is already elevated because the original has been lifted by the robot.
    failure_pose = data.qpos[
        original_qpos_address:original_qpos_address + 7
    ].copy()
    initial_pose = np.asarray(
        model.qpos0[
            original_qpos_address:original_qpos_address + 7
        ],
        dtype=float,
    ).copy()

    if not np.all(np.isfinite(failure_pose)):
        raise RuntimeError("Original canister failure-time pose is not finite.")
    if not np.all(np.isfinite(initial_pose)):
        raise RuntimeError("Compiled initial canister pose is not finite.")
    quaternion_norm = float(np.linalg.norm(initial_pose[3:7]))
    if quaternion_norm < 1e-8:
        raise RuntimeError("Compiled initial canister quaternion is invalid.")
    initial_pose[3:7] /= quaternion_norm

    print("[recovery-execution] INO substituting unavailable canister")
    print(
        "[recovery-execution] restoring replacement to compiled initial pose "
        f"{np.round(initial_pose[:3], 4).tolist()}"
    )

    # Move the unavailable original out of the workspace.
    data.qpos[original_qpos_address:original_qpos_address + 3] = (
        failure_pose[:3] + np.array([0.0, 0.0, -10.0])
    )
    data.qvel[original_dof_address:original_dof_address + 6] = 0.0

    # Place the replacement at the model's initial scene pose, not at the
    # elevated failure-time pose. Its free-joint orientation is restored too.
    data.qpos[
        replacement_qpos_address:replacement_qpos_address + 7
    ] = initial_pose
    data.qvel[replacement_dof_address:replacement_dof_address + 6] = 0.0

    mujoco.mj_forward(model, data)

    replacement_position, _replacement_rotation = object_pose(
        model, data, REPLACEMENT_CANISTER_BODY
    )
    position_error = float(
        np.linalg.norm(replacement_position - initial_pose[:3])
    )

    # object_pose() returns a 3x3 rotation matrix as its second value.
    # MuJoCo's data.xquat stores the body's world quaternion in w,x,y,z order.
    # Compare those quaternion representations directly; do not dot a matrix
    # with the 4-element free-joint quaternion.
    replacement_quaternion = np.asarray(
        data.xquat[replacement_body_id], dtype=float
    ).copy()
    quaternion_alignment = abs(
        float(np.dot(replacement_quaternion, initial_pose[3:7]))
    )
    orientation_error = 2.0 * math.acos(
        float(np.clip(quaternion_alignment, -1.0, 1.0))
    )

    if position_error > 1e-6 or orientation_error > 1e-6:
        raise RuntimeError(
            "INO postcondition failed: replacement does not match the "
            "compiled initial pose "
            f"(position={position_error:.6f} m, "
            f"orientation={orientation_error:.6f} rad)."
        )

    original_position, _ = object_pose(model, data, INITIAL_CANISTER_BODY)
    if original_position[2] > -5.0:
        raise RuntimeError(
            "INO postcondition failed: unavailable original canister "
            "was not removed from the task workspace."
        )

    runtime.set_canister_body(REPLACEMENT_CANISTER_BODY)

    print("[recovery-execution] replacement body: present")
    print(
        "[recovery-execution] replacement initial-pose error: "
        f"{position_error * 1000:.3f} mm"
    )
    print(
        "[recovery-execution] replacement orientation error: "
        f"{orientation_error:.6f} rad"
    )
    print("[recovery-execution] original canister: moved out of workspace")
    print("[recovery-execution] active task object: replacement_canister")
    print("[recovery-execution] INO recovery: SUCCEEDED")
    return True


def execute_recovery_via_backend(
    failure,
    outcome,
    model,
    data,
    **runtime_state,
):
    """Dispatch a validated recovery plan through the MuJoCo backend.

    Runtime state is passed at the failure site so callbacks use live task
    waypoints and orientations rather than stale pre-failure snapshots.
    """
    recovery_functions = {
        "gob_pre_grasp": execute_gob_pre_grasp_recovery,
        "ina_pregrasp": execute_ina_pregrasp_recovery,
        "gbb_transfer": execute_gbb_transfer_recovery,
        "gob_placement": execute_gob_placement_recovery,
        "ina_insertion": execute_ina_insertion_recovery,
        "ess_stop": execute_ess_stop_recovery,
        "ino_replacement": execute_ino_replacement_recovery,
    }
    callbacks = make_mujoco_recovery_callbacks(
        model=model,
        data=data,
        recovery_functions=recovery_functions,
        **runtime_state,
    )
    backend = build_mujoco_recovery_backend(callbacks)
    context = build_failure_context(failure)

    print(
        "[recovery-backend] registered simulation actions: "
        + ", ".join(sorted(callbacks))
    )
    if outcome is not None and getattr(outcome, "plan", None) is not None:
        requested_actions = [action.name for action in outcome.plan.actions]
        missing_actions = [name for name in requested_actions if name not in callbacks]
        if missing_actions:
            print(
                "[recovery-backend] requested action(s) have no registered "
                "executor: " + ", ".join(missing_actions)
            )

    def verify_simulation_postconditions(recovery_plan, recovery_context):
        # Each recovery callback performs its action-specific checks. This
        # shared check adds a final live-state sanity check before success is
        # reported by the orchestration layer.
        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.xpos))
        ):
            return False

        attachment = runtime.get_attachment()
        if attachment is not None:
            object_id = int(attachment["object_id"])
            mount_pos, mount_rot = _attachment_reference_pose(data, attachment)
            expected_object_pos = (
                mount_pos
                + mount_rot @ np.asarray(attachment["rel_pos"], dtype=float)
            )
            actual_object_pos = np.asarray(data.xpos[object_id], dtype=float)
            if np.linalg.norm(actual_object_pos - expected_object_pos) > 0.005:
                return False
        return True

    coordinator = RecoveryExecutionCoordinator()
    result = coordinator.execute(
        outcome.plan,
        context,
        backend,
        postcondition_checker=verify_simulation_postconditions,
        max_retries=0,
    )

    print(f"[recovery-backend] backend=simulation")
    print(f"[recovery-backend] status={result.status.value}")
    print(f"[recovery-backend] attempts={result.attempts}")
    print(f"[recovery-backend] postconditions_verified={result.postconditions_verified}")
    print(f"[recovery-backend] message={result.message}")
    for execution in result.execution_results:
        if execution.executed_actions:
            print(
                "[recovery-backend] executed actions: "
                + ", ".join(execution.executed_actions)
            )
        if not execution.success:
            print(
                "[recovery-backend] failed action: "
                f"{execution.failed_action or '<not reported>'}"
            )
            print(
                "[recovery-backend] executor detail: "
                f"{execution.message}"
            )
            if execution.details:
                print(
                    "[recovery-backend] executor diagnostics: "
                    f"{execution.details}"
                )
    if result.status.value != "SUCCEEDED":
        raise RuntimeError(
            "Recovery orchestration did not complete safely: " + result.message
        )
    return result

def apply_initial_state_perturbation(
    model,
    data,
    mujoco_module,
    *,
    seed: int,
    canister_xy_m: float = 0.0,
    canister_yaw_rad: float = 0.0,
    joint_position_rad: float = 0.0,
    joint_velocity_rad_s: float = 0.0,
):
    """Apply bounded, seeded perturbations before perception and task planning.

    Perturbations are deliberately small and applied to the selected left arm
    and canister free joint only. This is an experimental simulation fixture,
    not a model of calibrated sensor or actuator noise.
    """
    bounds = {
        "canister_xy_m": canister_xy_m,
        "canister_yaw_rad": canister_yaw_rad,
        "joint_position_rad": joint_position_rad,
        "joint_velocity_rad_s": joint_velocity_rad_s,
    }
    for bound_name, bound_value in bounds.items():
        if (
            isinstance(bound_value, bool)
            or not isinstance(bound_value, (int, float))
            or not np.isfinite(bound_value)
            or bound_value < 0
        ):
            raise ValueError(
                f"{bound_name} must be a finite non-negative number."
            )

    rng = np.random.default_rng(seed)
    canister_body_id = named_id(
        model, mujoco_module.mjtObj.mjOBJ_BODY, runtime.get_canister_body()
    )
    free_joint_id = next(
        (
            joint_id for joint_id in range(model.njnt)
            if int(model.jnt_bodyid[joint_id]) == canister_body_id
            and int(model.jnt_type[joint_id]) == int(mujoco_module.mjtJoint.mjJNT_FREE)
        ),
        -1,
    )
    if free_joint_id < 0:
        raise RuntimeError("Canister free joint was not found; cannot perturb pose.")
    qpos_address = int(model.jnt_qposadr[free_joint_id])
    initial_canister = data.qpos[qpos_address:qpos_address + 7].copy()
    xy_delta = rng.uniform(-canister_xy_m, canister_xy_m, size=2)
    yaw_delta = float(rng.uniform(-canister_yaw_rad, canister_yaw_rad))
    data.qpos[qpos_address:qpos_address + 2] += xy_delta
    # MuJoCo free-joint quaternion is w,x,y,z. Compose a world-z yaw offset.
    half_yaw = yaw_delta / 2.0
    yaw_quat = np.array([math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)])
    q = data.qpos[qpos_address + 3:qpos_address + 7].copy()
    w1, x1, y1, z1 = yaw_quat
    w2, x2, y2, z2 = q
    data.qpos[qpos_address + 3:qpos_address + 7] = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])
    arm_qpos_ids, arm_dof_ids, _ = arm_joint_indices(model, ARM_TO_USE)
    applied_joint_delta = np.zeros(len(arm_qpos_ids))
    if joint_position_rad > 0:
        applied_joint_delta = rng.uniform(
            -joint_position_rad, joint_position_rad, size=len(arm_qpos_ids)
        )
        data.qpos[arm_qpos_ids] += applied_joint_delta
    applied_joint_velocity = np.zeros(len(arm_dof_ids))
    if joint_velocity_rad_s > 0:
        applied_joint_velocity = rng.uniform(
            -joint_velocity_rad_s, joint_velocity_rad_s, size=len(arm_dof_ids)
        )
        data.qvel[arm_dof_ids] = applied_joint_velocity
    mujoco_module.mj_forward(model, data)
    return {
        "seed": int(seed),
        "canister_xy_delta_m": xy_delta.tolist(),
        "canister_yaw_delta_rad": yaw_delta,
        "canister_initial_pose_before": initial_canister.tolist(),
        "joint_position_delta_rad": applied_joint_delta.tolist(),
        "joint_velocity_delta_rad_s": applied_joint_velocity.tolist(),
        "bounds": {
            "canister_xy_m": canister_xy_m,
            "canister_yaw_rad": canister_yaw_rad,
            "joint_position_rad": joint_position_rad,
            "joint_velocity_rad_s": joint_velocity_rad_s,
        },
    }