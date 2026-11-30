"""Gripper actuation and canister-contact diagnostics."""

import numpy as np

from . import runtime
from .config import ARM_SPECS
from .kinematics import arm_joint_indices
from .scene import get_name_id
from .attachment import object_pose
from .visualization import viewer_data_lock, sync_viewer


def diagnose_canister_gripper_contacts(
    model,
    data,
    arm_name: str,
) -> int:
    """
    Report active contacts between the selected arm's pads and active canister.

    This is read-only instrumentation. It does not modify contact, force,
    collision, or simulation state.
    """
    mujoco = runtime.get_mujoco()

    if arm_name not in ARM_SPECS:
        raise ValueError(f"Unknown arm '{arm_name}'.")

    canister_body_name = runtime.get_canister_body()
    canister_body_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        canister_body_name,
    )

    canister_geom_ids = {
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == canister_body_id
    }

    pad_names = (
        f"{arm_name}_right_pad1",
        f"{arm_name}_right_pad2",
        f"{arm_name}_left_pad1",
        f"{arm_name}_left_pad2",
    )
    pad_geom_ids = {
        get_name_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in pad_names
    }

    pad_contact_count = 0
    environment_contact_count = 0

    with viewer_data_lock():
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 in canister_geom_ids:
                canister_geom_id, other_geom_id = geom1, geom2
            elif geom2 in canister_geom_ids:
                canister_geom_id, other_geom_id = geom2, geom1
            else:
                continue

            is_pad_contact = other_geom_id in pad_geom_ids

            normal_force = None
            if int(contact.efc_address) >= 0:
                contact_force = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(
                    model,
                    data,
                    contact_id,
                    contact_force,
                )
                normal_force = float(contact_force[0])

            canister_geom_name = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    canister_geom_id,
                )
                or f"geom_{canister_geom_id}"
            )
            other_geom_name = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    other_geom_id,
                )
                or f"geom_{other_geom_id}"
            )

            force_text = (
                f"{normal_force:.4f} N"
                if normal_force is not None
                else "not in constraint solve"
            )
            contact_type = "pad" if is_pad_contact else "environment"

            print(
                f"[contact-diagnostic] {contact_type}: "
                f"{other_geom_name} <-> {canister_geom_name} "
                f"distance={float(contact.dist) * 1000.0:.2f} mm "
                f"normal_force={force_text}"
            )

            if is_pad_contact:
                pad_contact_count += 1
            else:
                environment_contact_count += 1

    print(
        "[contact-diagnostic] canister-pad contact count: "
        f"{pad_contact_count}"
    )
    print(
        "[contact-diagnostic] canister-environment contact count: "
        f"{environment_contact_count}"
    )

    return pad_contact_count


def set_gripper(
    model,
    data,
    arm_name: str,
    value: float,
    ticks: int = 350,
    diagnostic_body: str = None,
) -> None:
    """
    Operate the selected gripper while holding its arm joints stationary.

    ``arm_joint_indices`` returns qpos and DoF addresses, not qvel addresses.
    The DoF addresses are used to hold arm joint velocities at zero while
    MuJoCo advances the gripper and contact dynamics.
    """
    mujoco = runtime.get_mujoco()

    if arm_name not in ARM_SPECS:
        raise ValueError(
            f"Unknown arm '{arm_name}'. Available arms: {tuple(ARM_SPECS)}"
        )
    if ticks < 0:
        raise ValueError("ticks must be non-negative.")

    gripper_actuator_name = ARM_SPECS[arm_name]["gripper"]
    gripper_actuator_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        gripper_actuator_name,
    )

    gripper_value = float(np.clip(value, 0.0, 255.0))
    qpos_ids, dof_ids, arm_actuator_ids = arm_joint_indices(
        model,
        arm_name,
    )

    with viewer_data_lock():
        held_arm_qpos = data.qpos[qpos_ids].copy()
        held_arm_qvel = np.zeros(len(dof_ids), dtype=float)

    diagnostic_joint_dof_address = None
    diagnostic_max_speed = 0.0
    diagnostic_max_speed_step = -1
    diagnostic_velocity_at_peak = None
    diagnostic_contacts_at_peak = []
    diagnostic_start_position = None
    diagnostic_geom_ids = set()

    if diagnostic_body is not None:
        diagnostic_body_id = get_name_id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            diagnostic_body,
        )

        diagnostic_joint_id = -1
        for joint_id in range(model.njnt):
            if (
                int(model.jnt_bodyid[joint_id]) == diagnostic_body_id
                and int(model.jnt_type[joint_id])
                == int(mujoco.mjtJoint.mjJNT_FREE)
            ):
                diagnostic_joint_id = joint_id
                break

        if diagnostic_joint_id < 0:
            raise RuntimeError(
                f"Free joint for diagnostic body '{diagnostic_body}' "
                "was not found."
            )

        diagnostic_joint_dof_address = int(
            model.jnt_dofadr[diagnostic_joint_id]
        )
        diagnostic_geom_ids = {
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == diagnostic_body_id
        }

        with viewer_data_lock():
            diagnostic_start_position, _ = object_pose(
                model,
                data,
                diagnostic_body,
            )

    for step_index in range(ticks):
        with viewer_data_lock():
            data.ctrl[gripper_actuator_id] = gripper_value
            data.ctrl[arm_actuator_ids] = held_arm_qpos

            # Hold both arm position and velocity during gripper operation.
            data.qvel[dof_ids] = held_arm_qvel
            mujoco.mj_step(model, data)

            # Remove residual arm motion after the physics step.
            data.qpos[qpos_ids] = held_arm_qpos
            data.qvel[dof_ids] = held_arm_qvel
            mujoco.mj_forward(model, data)

            if diagnostic_joint_dof_address is not None:
                linear_velocity = data.qvel[
                    diagnostic_joint_dof_address:
                    diagnostic_joint_dof_address + 3
                ].copy()
                speed = float(np.linalg.norm(linear_velocity))

                if speed > diagnostic_max_speed:
                    diagnostic_max_speed = speed
                    diagnostic_max_speed_step = step_index
                    diagnostic_velocity_at_peak = linear_velocity.copy()
                    peak_contacts = []

                    for contact_id in range(data.ncon):
                        contact = data.contact[contact_id]
                        geom1 = int(contact.geom1)
                        geom2 = int(contact.geom2)

                        if geom1 in diagnostic_geom_ids:
                            canister_geom_id = geom1
                            other_geom_id = geom2
                        elif geom2 in diagnostic_geom_ids:
                            canister_geom_id = geom2
                            other_geom_id = geom1
                        else:
                            continue

                        other_name = (
                            mujoco.mj_id2name(
                                model,
                                mujoco.mjtObj.mjOBJ_GEOM,
                                other_geom_id,
                            )
                            or f"geom_{other_geom_id}"
                        )
                        canister_name = (
                            mujoco.mj_id2name(
                                model,
                                mujoco.mjtObj.mjOBJ_GEOM,
                                canister_geom_id,
                            )
                            or f"geom_{canister_geom_id}"
                        )

                        normal_force = None
                        if int(contact.efc_address) >= 0:
                            force = np.zeros(6, dtype=float)
                            mujoco.mj_contactForce(
                                model,
                                data,
                                contact_id,
                                force,
                            )
                            normal_force = float(force[0])

                        peak_contacts.append(
                            (
                                other_name,
                                canister_name,
                                float(contact.dist),
                                normal_force,
                            )
                        )

                    diagnostic_contacts_at_peak = peak_contacts

        if step_index % 40 == 0:
            sync_viewer()

    if diagnostic_joint_dof_address is not None:
        with viewer_data_lock():
            final_position, _ = object_pose(
                model,
                data,
                diagnostic_body,
            )
            final_velocity = data.qvel[
                diagnostic_joint_dof_address:
                diagnostic_joint_dof_address + 3
            ].copy()

        interval_displacement = float(
            np.linalg.norm(final_position - diagnostic_start_position)
        )

        print(
            "[recovery-diagnostic] per-step canister motion during "
            f"{ticks} release steps: "
            f"max_speed={diagnostic_max_speed:.5f} m/s "
            f"at step={diagnostic_max_speed_step}, "
            f"final_speed={np.linalg.norm(final_velocity):.5f} m/s, "
            f"interval_displacement={interval_displacement * 1000.0:.2f} mm"
        )

        if diagnostic_velocity_at_peak is not None:
            print(
                "[recovery-diagnostic] velocity at peak: "
                f"x={diagnostic_velocity_at_peak[0]:.5f}, "
                f"y={diagnostic_velocity_at_peak[1]:.5f}, "
                f"z={diagnostic_velocity_at_peak[2]:.5f} m/s"
            )

        print(
            "[recovery-diagnostic] contacts at peak speed: "
            f"{len(diagnostic_contacts_at_peak)}"
        )

        for (
            other_name,
            canister_name,
            distance,
            normal_force,
        ) in diagnostic_contacts_at_peak:
            force_text = (
                f"{normal_force:.4f} N"
                if normal_force is not None
                else "not in constraint solve"
            )
            print(
                f"[recovery-diagnostic] peak-contact "
                f"{other_name} <-> {canister_name}: "
                f"distance={distance * 1000.0:.2f} mm, "
                f"normal_force={force_text}"
            )
