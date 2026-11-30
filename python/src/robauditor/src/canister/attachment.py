"""Kinematic attachment utilities for the Tracy canister pick-and-place task.

The attachment is a kinematic demonstration aid. It preserves the measured
object-to-tool-site transform, rather than the object-to-mount-body transform.
This is important because the arm's tool site can be offset substantially from
the gripper mount body origin.

This is not a physical grasp/contact simulation. Shared attachment state is
stored exclusively in canister.runtime.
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
    """Attach the selected free-jointed object to the arm's tool site.

    The relative transform is captured from the actual tool site pose and the
    object's measured pose. The object therefore follows the commanded
    Cartesian tool-site pose during subsequent motion.

    Args:
        model: MuJoCo model.
        data: MuJoCo data.
        arm_name: Selected arm key in ARM_SPECS.
        object_body_name: Object body to attach; defaults to the active canister.

    Returns:
        True when the attachment has been registered.

    Raises:
        ValueError: If arm_name is not present in ARM_SPECS.
        RuntimeError: If the site/object is missing or the object has no free
            joint.
    """
    mujoco = runtime.get_mujoco()

    if arm_name not in ARM_SPECS:
        raise ValueError(
            f"Unknown arm '{arm_name}'. Expected one of {tuple(ARM_SPECS)}."
        )

    if object_body_name is None:
        object_body_name = runtime.get_canister_body()

    site_name = ARM_SPECS[arm_name]["site"]
    site_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        site_name,
    )
    object_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        object_body_name,
    )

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

    # Use the controlled Cartesian site as the attachment reference frame.
    site_pos = data.site_xpos[site_id].copy()
    site_rot = data.site_xmat[site_id].reshape(3, 3).copy()
    object_pos = data.xpos[object_id].copy()
    object_rot = data.xmat[object_id].reshape(3, 3).copy()

    relative_pos = site_rot.T @ (object_pos - site_pos)
    relative_rot = site_rot.T @ object_rot

    relative_quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(
        relative_quat,
        relative_rot.reshape(-1),
    )

    attachment = {
        "arm_name": arm_name,
        "object_body_name": object_body_name,
        "site_id": int(site_id),
        "object_id": int(object_id),
        "qposadr": int(model.jnt_qposadr[free_joint_id]),
        "rel_pos": relative_pos.copy(),
        "rel_quat": relative_quat.copy(),
        "reference_frame": "tool_site",
    }

    runtime.set_attachment(attachment)

    print(
        "[grasp] activated kinematic simulator attachment for "
        f"{object_body_name} using tool site '{site_name}'"
    )
    return True


def update_kinematic_attachment(model, data) -> None:
    """Update the attached object's free-joint pose from the tool-site pose.

    Does nothing when no attachment is active. Calls mj_forward after changing
    qpos so MuJoCo's derived body/site positions reflect the attached pose.
    """
    attachment = runtime.get_attachment()
    if attachment is None:
        return

    mujoco = runtime.get_mujoco()

    # New attachments use site_id. Retain a compatibility fallback for any
    # attachment state created by an older module version.
    if "site_id" in attachment:
        site_id = attachment["site_id"]
        reference_pos = data.site_xpos[site_id].copy()
        reference_rot = data.site_xmat[site_id].reshape(3, 3).copy()
    else:
        mount_id = attachment["mount_id"]
        reference_pos = data.xpos[mount_id].copy()
        reference_rot = data.xmat[mount_id].reshape(3, 3).copy()

    world_pos = reference_pos + reference_rot @ attachment["rel_pos"]

    reference_quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(
        reference_quat,
        reference_rot.reshape(-1),
    )

    world_quat = np.zeros(4, dtype=float)
    mujoco.mju_mulQuat(
        world_quat,
        reference_quat,
        attachment["rel_quat"],
    )

    qpos_address = attachment["qposadr"]
    data.qpos[qpos_address:qpos_address + 3] = world_pos
    data.qpos[qpos_address + 3:qpos_address + 7] = world_quat

    mujoco.mj_forward(model, data)


def deactivate_kinematic_attachment() -> None:
    """Clear the active kinematic attachment."""
    runtime.set_attachment(None)


def object_pose(
    model,
    data,
    body_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a body's world position and 3x3 rotation matrix."""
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
    """Return the qpos address of a body's free joint."""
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
