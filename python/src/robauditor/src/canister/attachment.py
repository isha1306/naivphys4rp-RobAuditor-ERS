"""
Kinematic attachment utilities for the Tracy canister pick-and-place task.

The attachment is a kinematic demonstration aid: it preserves the measured
relative transform between the selected gripper mount and a free-jointed
canister. It is not a physical grasp/contact simulation.

Shared attachment state is stored exclusively in canister.runtime.
"""

from typing import Optional, Tuple

import numpy as np

from . import runtime
from .config import ARM_SPECS
from .scene import get_name_id


def activate_kinematic_attachment(
    model,
    data,
    arm_name: str,
    object_body_name: Optional[str] = None,
) -> bool:
    """
    Attach the selected free-jointed object to the arm's gripper mount.

    If object_body_name is omitted, the current active canister body name is
    resolved at call time. This allows INO replacement recovery to change the
    active body without leaving a stale default argument.

    Returns:
        True when the attachment has been registered.

    Raises:
        ValueError: If arm_name is not present in ARM_SPECS.
        RuntimeError: If the mount/object is missing or the object has no
            free joint.
    """
    mujoco = runtime.get_mujoco()

    if arm_name not in ARM_SPECS:
        raise ValueError(
            f"Unknown arm '{arm_name}'. Expected one of {tuple(ARM_SPECS)}."
        )

    if object_body_name is None:
        object_body_name = runtime.get_canister_body()

    mount_body_name = ARM_SPECS[arm_name]["mount_body"]

    mount_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        mount_body_name,
    )
    object_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        object_body_name,
    )

    # The canister must have a free joint so its world pose can be updated.
    free_joint_id = -1
    for joint_id in range(model.njnt):
        if (
            int(model.jnt_bodyid[joint_id]) == object_id
            and int(model.jnt_type[joint_id])
            == int(mujoco.mjtJoint.mjJNT_FREE)
        ):
            free_joint_id = joint_id
            break

    if free_joint_id < 0:
        raise RuntimeError(
            f"'{object_body_name}' has no free joint; cannot use the "
            "kinematic demo attachment."
        )

    # Capture the measured mount and object poses in world coordinates.
    mount_pos = data.xpos[mount_id].copy()
    mount_rot = data.xmat[mount_id].reshape(3, 3).copy()
    object_pos = data.xpos[object_id].copy()
    object_rot = data.xmat[object_id].reshape(3, 3).copy()

    # Store the object pose relative to the gripper mount.
    relative_pos = mount_rot.T @ (object_pos - mount_pos)
    relative_rot = mount_rot.T @ object_rot

    relative_quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(
        relative_quat,
        relative_rot.reshape(-1),
    )

    attachment = {
        "arm_name": arm_name,
        "object_body_name": object_body_name,
        "mount_id": int(mount_id),
        "object_id": int(object_id),
        "qposadr": int(model.jnt_qposadr[free_joint_id]),
        "rel_pos": relative_pos.copy(),
        "rel_quat": relative_quat.copy(),
    }

    runtime.set_attachment(attachment)

    print(
        "[grasp] activated kinematic simulator attachment for "
        f"{object_body_name} from measured grasp pose"
    )
    return True


def update_kinematic_attachment(model, data) -> None:
    """
    Update the attached object's free-joint pose from the current mount pose.

    Does nothing when no attachment is active. Calls mj_forward after changing
    qpos so MuJoCo's derived body/site positions reflect the attached pose.
    """
    attachment = runtime.get_attachment()
    if attachment is None:
        return

    mujoco = runtime.get_mujoco()

    mount_id = attachment["mount_id"]
    mount_pos = data.xpos[mount_id].copy()
    mount_rot = data.xmat[mount_id].reshape(3, 3).copy()

    world_pos = mount_pos + mount_rot @ attachment["rel_pos"]

    mount_quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(
        mount_quat,
        mount_rot.reshape(-1),
    )

    world_quat = np.zeros(4, dtype=float)
    mujoco.mju_mulQuat(
        world_quat,
        mount_quat,
        attachment["rel_quat"],
    )

    qpos_address = attachment["qposadr"]
    data.qpos[qpos_address:qpos_address + 3] = world_pos
    data.qpos[qpos_address + 3:qpos_address + 7] = world_quat

    # Refresh derived positions/orientations after changing the free joint.
    mujoco.mj_forward(model, data)


def deactivate_kinematic_attachment() -> None:
    """Clear the active kinematic attachment."""
    runtime.set_attachment(None)


def object_pose(
    model,
    data,
    body_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return a body's world position and 3x3 rotation matrix.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        body_name: Exact MuJoCo body name.

    Returns:
        (position, rotation), where position has shape (3,) and rotation
        has shape (3, 3).
    """
    mujoco = runtime.get_mujoco()

    body_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_name,
    )

    return (
        data.xpos[body_id].copy(),
        data.xmat[body_id].reshape(3, 3).copy(),
    )


def free_joint_qpos_address(model, body_name: str) -> int:
    """
    Return the qpos address of a body's free joint.

    Raises:
        RuntimeError: If the named body does not own a free joint.
    """
    mujoco = runtime.get_mujoco()

    body_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_name,
    )

    for joint_id in range(model.njnt):
        if (
            int(model.jnt_bodyid[joint_id]) == body_id
            and int(model.jnt_type[joint_id])
            == int(mujoco.mjtJoint.mjJNT_FREE)
        ):
            return int(model.jnt_qposadr[joint_id])

    raise RuntimeError(
        f"Body '{body_name}' has no free joint."
    )
