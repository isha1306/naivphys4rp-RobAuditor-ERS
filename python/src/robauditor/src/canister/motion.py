"""Simulation motion primitives for joint-space and Cartesian targets.

These routines directly update MuJoCo joint coordinates for a repeatable
simulation demonstration. They are not real-robot controllers.
"""

import numpy as np

from . import runtime
from .config import ARM_SPECS, JOINT_FINAL_TICKS
from .kinematics import (
    arm_joint_indices,
    interpolate_qpos,
    solve_site_ik,
)
from .scene import get_name_id
from .attachment import update_kinematic_attachment
from .visualization import viewer_data_lock, sync_viewer


def move_to_joint_target(
    model,
    data,
    arm_name: str,
    q_target: np.ndarray,
    settle_ticks: int = 40,
    final_ticks: int = 600,
) -> None:
    """
    Move an arm through interpolated joint configurations.

    ``settle_ticks`` and ``final_ticks`` are retained for call-site
    compatibility with the original motion API. This kinematic demo routine
    does not step the physics for those durations; it writes qpos directly.
    """
    del settle_ticks, final_ticks  # Explicitly document that these are unused.

    mujoco = runtime.get_mujoco()
    q_target = np.asarray(q_target, dtype=float)

    qpos_ids, _, actuator_ids = arm_joint_indices(model, arm_name)
    if q_target.shape != qpos_ids.shape:
        raise ValueError(
            f"Target for arm '{arm_name}' must have shape {qpos_ids.shape}; "
            f"received {q_target.shape}."
        )

    with viewer_data_lock():
        q_start = data.qpos[qpos_ids].copy()
        data.ctrl[actuator_ids] = q_target

    for joint_position in interpolate_qpos(
        q_start,
        q_target,
        max_step=0.012,
    ):
        # The passive viewer renders on another thread. Protect shared MuJoCo
        # state while changing qpos or forwarding the model.
        with viewer_data_lock():
            data.qpos[qpos_ids] = joint_position
            mujoco.mj_forward(model, data)
            update_kinematic_attachment(model, data)
            mujoco.mj_forward(model, data)

        sync_viewer()

    with viewer_data_lock():
        data.qpos[qpos_ids] = q_target
        data.ctrl[actuator_ids] = q_target
        mujoco.mj_forward(model, data)
        update_kinematic_attachment(model, data)
        mujoco.mj_forward(model, data)

    sync_viewer()


def move_to_pose(
    model,
    data,
    planning_data,
    arm_name: str,
    target_pos,
    target_rot,
    label: str,
) -> None:
    """Reach a Cartesian tool pose using IK and live-state corrections."""
    mujoco = runtime.get_mujoco()

    if arm_name not in ARM_SPECS:
        raise ValueError(
            f"Unknown arm '{arm_name}'. Available arms: {tuple(ARM_SPECS)}"
        )

    qpos_ids, _, _ = arm_joint_indices(model, arm_name)
    site_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        ARM_SPECS[arm_name]["site"],
    )

    target_pos = np.asarray(target_pos, dtype=float).reshape(3)
    target_rot = np.asarray(target_rot, dtype=float).reshape(3, 3)

    for attempt in range(4):
        with viewer_data_lock():
            current_position = data.site_xpos[site_id].copy()

        position_error = float(np.linalg.norm(current_position - target_pos))
        if position_error <= 0.012:
            print(
                f"[motion] {label}: reached "
                f"({position_error * 1000.0:.1f} mm)"
            )
            return

        with viewer_data_lock():
            seed_qpos = data.qpos.copy()

        solution, _, _ = solve_site_ik(
            model,
            planning_data,
            arm_name,
            target_pos,
            target_rot,
            seed_qpos,
        )

        if solution is None:
            break

        move_to_joint_target(
            model,
            data,
            arm_name,
            solution[qpos_ids].copy(),
            settle_ticks=60 if attempt == 0 else 80,
            final_ticks=JOINT_FINAL_TICKS,
        )

    with viewer_data_lock():
        final_position = data.site_xpos[site_id].copy()

    final_error = float(np.linalg.norm(final_position - target_pos))
    raise RuntimeError(
        f"Could not reach '{label}': position error {final_error:.3f} m."
    )
