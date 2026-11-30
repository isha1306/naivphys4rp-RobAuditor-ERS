"""Inverse kinematics and joint-space planning for the canister task."""

import math
from typing import Optional

import numpy as np

from . import runtime
from .config import ARM_SPECS, ARM_TO_USE
from .scene import get_name_id
from .types import ArmPlan


def rotation_error_world(
    target_rot: np.ndarray,
    current_rot: np.ndarray,
) -> np.ndarray:
    """SO(3) logarithm of target * current.T (world-frame rotation error)."""
    target_rot = np.asarray(target_rot, dtype=float).reshape(3, 3)
    current_rot = np.asarray(current_rot, dtype=float).reshape(3, 3)

    relative_rotation = target_rot @ current_rot.T
    cosine = float(
        np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
    )
    angle = math.acos(cosine)

    vee = np.array(
        [
            relative_rotation[2, 1] - relative_rotation[1, 2],
            relative_rotation[0, 2] - relative_rotation[2, 0],
            relative_rotation[1, 0] - relative_rotation[0, 1],
        ],
        dtype=float,
    )

    if angle < 1e-7:
        return 0.5 * vee

    sine = math.sin(angle)
    if abs(sine) < 1e-7:
        # Near pi, recover a stable axis from the diagonal and symmetric terms.
        diagonal = np.maximum(
            (np.diag(relative_rotation) + 1.0) * 0.5,
            0.0,
        )
        axis = np.sqrt(diagonal)

        # Choose signs from the off-diagonal entries. This avoids relying on
        # the skew part, which vanishes at exactly pi.
        if relative_rotation[0, 1] < 0:
            axis[1] *= -1
        if relative_rotation[0, 2] < 0:
            axis[2] *= -1

        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            # Defensive fallback for a numerically degenerate pi rotation.
            eigenvalues, eigenvectors = np.linalg.eig(relative_rotation)
            axis = np.real(eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))])
            norm = float(np.linalg.norm(axis))
        return angle * (axis / max(norm, 1e-9))

    return (angle / (2.0 * sine)) * vee


def arm_joint_indices(model, arm_name: str):
    """Return qpos addresses, DoF addresses, and actuator IDs for an arm."""
    if arm_name not in ARM_SPECS:
        raise ValueError(
            f"Unknown arm '{arm_name}'. Available arms: {tuple(ARM_SPECS)}"
        )

    mujoco = runtime.get_mujoco()
    spec = ARM_SPECS[arm_name]

    joint_ids = [
        get_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in spec["joints"]
    ]
    actuator_ids = [
        get_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in spec["actuators"]
    ]

    qpos_ids = np.array(
        [model.jnt_qposadr[joint_id] for joint_id in joint_ids],
        dtype=int,
    )
    dof_ids = np.array(
        [model.jnt_dofadr[joint_id] for joint_id in joint_ids],
        dtype=int,
    )

    return qpos_ids, dof_ids, np.asarray(actuator_ids, dtype=int)


def solve_site_ik(
    model,
    planning_data,
    arm_name: str,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    seed_qpos: np.ndarray,
    max_iters: int = 350,
    damping: float = 0.035,
    pos_tol: float = 0.006,
    rot_tol: float = 0.06,
) -> tuple[Optional[np.ndarray], float, float]:
    """
    Solve damped-least-squares IK for the configured end-effector site.

    Only the selected arm's joint coordinates are updated. The supplied
    ``planning_data`` is a separate scratch data object and is mutated.
    """
    mujoco = runtime.get_mujoco()

    if arm_name not in ARM_SPECS:
        raise ValueError(f"Unknown arm '{arm_name}'.")
    if max_iters <= 0 or damping <= 0:
        raise ValueError("max_iters and damping must be positive.")

    target_pos = np.asarray(target_pos, dtype=float).reshape(3)
    target_rot = np.asarray(target_rot, dtype=float).reshape(3, 3)
    seed_qpos = np.asarray(seed_qpos, dtype=float)

    if seed_qpos.shape != planning_data.qpos.shape:
        raise ValueError(
            "seed_qpos shape does not match planning_data.qpos: "
            f"{seed_qpos.shape} versus {planning_data.qpos.shape}."
        )

    spec = ARM_SPECS[arm_name]
    site_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        spec["site"],
    )
    qpos_ids, dof_ids, _ = arm_joint_indices(model, arm_name)

    planning_data.qpos[:] = seed_qpos
    mujoco.mj_forward(model, planning_data)

    jacobian_position = np.zeros((3, model.nv), dtype=float)
    jacobian_rotation = np.zeros((3, model.nv), dtype=float)

    best_qpos = planning_data.qpos.copy()
    best_cost = float("inf")
    best_position_error = float("inf")
    best_rotation_error = float("inf")

    joint_ids = [
        get_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in spec["joints"]
    ]

    for _ in range(max_iters):
        mujoco.mj_forward(model, planning_data)

        current_position = planning_data.site_xpos[site_id].copy()
        current_rotation = (
            planning_data.site_xmat[site_id].reshape(3, 3).copy()
        )

        position_error = target_pos - current_position
        orientation_error = rotation_error_world(
            target_rot,
            current_rotation,
        )

        position_norm = float(np.linalg.norm(position_error))
        rotation_norm = float(np.linalg.norm(orientation_error))
        cost = position_norm + 0.20 * rotation_norm

        if cost < best_cost:
            best_cost = cost
            best_qpos = planning_data.qpos.copy()
            best_position_error = position_norm
            best_rotation_error = rotation_norm

        if position_norm <= pos_tol and rotation_norm <= rot_tol:
            return planning_data.qpos.copy(), position_norm, rotation_norm

        mujoco.mj_jacSite(
            model,
            planning_data,
            jacobian_position,
            jacobian_rotation,
            site_id,
        )

        arm_jacobian_position = jacobian_position[:, dof_ids]
        arm_jacobian_rotation = jacobian_rotation[:, dof_ids]

        # Weight orientation less than translation while retaining full-pose
        # control of the end-effector.
        jacobian = np.vstack(
            (
                arm_jacobian_position,
                0.20 * arm_jacobian_rotation,
            )
        )
        error = np.concatenate(
            (
                position_error,
                0.20 * orientation_error,
            )
        )

        lhs = (
            jacobian @ jacobian.T
            + (damping * damping) * np.eye(6)
        )

        try:
            delta_q = jacobian.T @ np.linalg.solve(lhs, error)
        except np.linalg.LinAlgError:
            break

        # Limit each update to avoid large discontinuous steps near singularities.
        delta_norm = float(np.linalg.norm(delta_q))
        if delta_norm > 0.18:
            delta_q *= 0.18 / delta_norm

        planning_data.qpos[qpos_ids] += delta_q

        # Respect scalar hinge/slide joint limits.
        for joint_id, qpos_address in zip(joint_ids, qpos_ids):
            if model.jnt_limited[joint_id]:
                lower, upper = model.jnt_range[joint_id]
                planning_data.qpos[qpos_address] = np.clip(
                    planning_data.qpos[qpos_address],
                    lower + 1e-4,
                    upper - 1e-4,
                )

    # Return only a near-converged solution; do not silently accept a
    # significantly unreachable waypoint.
    if best_position_error <= 0.012 and best_rotation_error <= 0.12:
        return (
            best_qpos,
            best_position_error,
            best_rotation_error,
        )

    return None, best_position_error, best_rotation_error


def interpolate_qpos(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    max_step: float = 0.018,
):
    """Yield smoothstep-interpolated joint vectors, excluding q_start."""
    q_start = np.asarray(q_start, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)

    if q_start.shape != q_goal.shape:
        raise ValueError(
            f"Joint vector shapes differ: {q_start.shape} and {q_goal.shape}."
        )
    if max_step <= 0:
        raise ValueError("max_step must be positive.")

    distance = float(np.max(np.abs(q_goal - q_start))) if q_start.size else 0.0
    steps = max(2, int(math.ceil(distance / max_step)))

    for index in range(1, steps + 1):
        fraction = index / steps
        smooth_fraction = (
            fraction * fraction * (3.0 - 2.0 * fraction)
        )
        yield q_start + smooth_fraction * (q_goal - q_start)


def choose_arm_and_plan(
    model,
    data,
    planning_data,
    object_center,
    target_center,
    approach_height,
):
    """
    Check the configured arm against all pick-and-place Cartesian waypoints.

    IK is chained waypoint-to-waypoint so the solution remains on a consistent
    kinematic branch. The current tool orientation is held throughout.
    """
    mujoco = runtime.get_mujoco()

    plans = []
    errors = []

    for arm_name in (ARM_TO_USE,):
        spec = ARM_SPECS[arm_name]
        site_id = get_name_id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            spec["site"],
        )
        current_rotation = (
            data.site_xmat[site_id].reshape(3, 3).copy()
        )
        qpos_ids, _, _ = arm_joint_indices(model, arm_name)
        seed_qpos = data.qpos.copy()

        joint_solutions = []
        maximum_position_error = 0.0
        maximum_rotation_error = 0.0
        feasible = True

        object_center = np.asarray(object_center, dtype=float).reshape(3)
        target_center = np.asarray(target_center, dtype=float).reshape(3)
        approach_height = float(approach_height)

        waypoints = [
            object_center + np.array([0.0, 0.0, approach_height]),
            object_center,
            object_center + np.array([0.0, 0.0, approach_height]),
            target_center + np.array([0.0, 0.0, approach_height]),
            target_center,
        ]

        for waypoint_index, waypoint_position in enumerate(waypoints, start=1):
            solution, position_error, rotation_error = solve_site_ik(
                model,
                planning_data,
                arm_name,
                waypoint_position,
                current_rotation,
                seed_qpos,
            )

            maximum_position_error = max(
                maximum_position_error,
                position_error,
            )
            maximum_rotation_error = max(
                maximum_rotation_error,
                rotation_error,
            )

            if solution is None:
                feasible = False
                errors.append(
                    f"{arm_name}: waypoint {waypoint_index} residual "
                    f"{position_error:.3f} m / {rotation_error:.3f} rad"
                )
                break

            joint_solutions.append(solution[qpos_ids].copy())
            seed_qpos = solution

        if feasible:
            complete_path = [
                data.qpos[qpos_ids].copy(),
                *joint_solutions,
            ]
            total_travel = sum(
                float(np.linalg.norm(next_q - current_q))
                for current_q, next_q in zip(
                    complete_path[:-1],
                    complete_path[1:],
                )
            )

            plans.append(
                ArmPlan(
                    arm_name,
                    joint_solutions,
                    total_travel,
                    maximum_position_error,
                    maximum_rotation_error,
                )
            )

    if not plans:
        raise RuntimeError(
            "The configured arm cannot reach all pick-and-place waypoints: "
            + "; ".join(errors)
        )

    return min(plans, key=lambda plan: plan.total_joint_travel)
