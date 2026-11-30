"""
MuJoCo scene loading and model-name utilities for the Tracy canister task.

This module prepares a task-minimal MJCF scene, retaining the robot, table,
camera, original canister, replacement canister, and tray bodies.
"""

import copy
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from . import runtime
from .config import (
    INITIAL_CANISTER_BODY,
    INITIAL_POSE,
    REPLACEMENT_CANISTER_BODY,
)

BROKEN_FRAGMENT_BODIES = tuple(
    f"broken_canister_fragment_{i}" for i in range(1, 9)
)


def named_id(model, object_type, name: str, required: bool = True) -> int:
    """
    Resolve a named MuJoCo object to its integer ID.

    Args:
        model: Compiled MuJoCo model.
        object_type: MuJoCo object enum, e.g. mjOBJ_BODY.
        name: Exact object name.
        required: If True, raise when the object does not exist.

    Returns:
        Object ID, or -1 when not found and required=False.
    """
    mujoco = runtime.get_mujoco()
    object_id = mujoco.mj_name2id(model, object_type, name)

    if object_id < 0 and required:
        raise RuntimeError(
            f"Required MuJoCo object of type {object_type} "
            f"named '{name}' was not found."
        )

    return int(object_id)


def get_name_id(model, typ, name: str) -> int:
    """Resolve a required named MuJoCo object."""
    return named_id(model, typ, name, required=True)


def resolve_model_and_meshdir(args) -> tuple[Path, Path]:
    """
    Resolve the Tracy MJCF and flattened mesh directory.

    Explicit CLI paths take precedence over repository defaults.
    """
    repo_root = Path(__file__).resolve().parents[5]

    if args.model:
        model_candidates = [Path(args.model).expanduser()]
    else:
        model_candidates = [
            repo_root
            / "cpp/simulation_tools/Mujoco/robots/tracy/mjmodel.xml"
        ]

    model_path = next(
        (candidate.resolve() for candidate in model_candidates
         if candidate.is_file()),
        None,
    )

    if model_path is None:
        attempted = "\n".join(
            f"  - {candidate}" for candidate in model_candidates
        )
        raise FileNotFoundError(
            "Could not find the MuJoCo model XML. Tried:\n" + attempted
        )

    mesh_candidates = []
    if args.meshdir:
        mesh_candidates.append(Path(args.meshdir).expanduser())

    mesh_candidates.append(
        repo_root
        / "cpp/simulation_tools/Mujoco/robots/tracy/flattened_meshes"
    )

    meshdir = next(
        (candidate.resolve() for candidate in mesh_candidates
         if candidate.is_dir()),
        None,
    )

    if meshdir is None:
        expected = (
            repo_root
            / "cpp/simulation_tools/Mujoco/robots/tracy/flattened_meshes"
        )
        raise FileNotFoundError(
            "Could not find flattened_meshes directory. Expected:\n"
            f"{expected}"
        )

    return model_path, meshdir


def load_model_with_meshdir(xml_path: Path, meshdir: Path):
    """
    Compile a task-minimal Tracy scene.

    Retains the complete map subtree (robot, table, grippers and camera),
    yellow_floor, the original canister, and both tray bodies. A precompiled
    duplicate canister is added as the INO replacement object because MuJoCo
    model topology cannot safely be extended after model compilation.
    """
    mujoco = runtime.get_mujoco()

    xml_path = Path(xml_path).expanduser().resolve()
    meshdir = Path(meshdir).expanduser().resolve()

    if not xml_path.is_file():
        raise FileNotFoundError(f"MuJoCo XML file does not exist: {xml_path}")
    if not meshdir.is_dir():
        raise FileNotFoundError(f"Mesh directory does not exist: {meshdir}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("meshdir", str(meshdir))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("MJCF has no <worldbody> element.")

    keep_top_level_bodies = {
        "yellow_floor",
        "map",
        INITIAL_CANISTER_BODY,
        "Pump1",
        "Pump2",
        *BROKEN_FRAGMENT_BODIES,
    }

    removed = []
    for child in list(worldbody):
        if (
            child.tag == "body"
            and child.get("name") not in keep_top_level_bodies
        ):
            removed.append(child.get("name", "<unnamed body>"))
            worldbody.remove(child)

    source_canister = next(
        (
            child
            for child in list(worldbody)
            if (
                child.tag == "body"
                and child.get("name") == INITIAL_CANISTER_BODY
            )
        ),
        None,
    )

    if source_canister is None:
        raise RuntimeError(
            f"Cannot clone missing body '{INITIAL_CANISTER_BODY}'."
        )

    # Clone the original canister before compilation. Rename every named
    # descendant (including joints and geoms) to avoid MJCF name collisions.
    replacement = copy.deepcopy(source_canister)
    replacement.set("name", REPLACEMENT_CANISTER_BODY)
    replacement.set("pos", "0 0 -10")

    for element in replacement.iter():
        element_name = element.get("name")
        if element is not replacement and element_name:
            element.set(
                "name",
                f"{REPLACEMENT_CANISTER_BODY}_{element_name}",
            )

    worldbody.append(replacement)

    # Precompiled irregular, visual-only bottle shards. Mesh vertices and
    # faces are embedded in MJCF; no external mesh files are required.
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(list(root).index(worldbody), asset)

    shard_rgba = (
        (0.62, 0.82, 0.91, 0.58), (0.70, 0.88, 0.94, 0.62),
        (0.56, 0.77, 0.88, 0.55), (0.76, 0.90, 0.95, 0.60),
        (0.64, 0.84, 0.93, 0.56), (0.72, 0.87, 0.93, 0.64),
        (0.58, 0.80, 0.91, 0.58), (0.68, 0.86, 0.94, 0.60),
    )
    shard_polygons = (
        ((-.022,-.006),(-.010,-.014),(.006,-.010),(.019,-.002),(.012,.006),(-.006,.010)),
        ((-.018,-.004),(-.008,-.012),(.014,-.008),(.021,.001),(.004,.008),(-.013,.006)),
        ((-.014,-.008),(.001,-.014),(.017,-.004),(.012,.009),(-.004,.012),(-.017,.002)),
        ((-.024,-.003),(-.012,-.009),(.008,-.007),(.018,.004),(.003,.010),(-.016,.007)),
        ((-.015,-.005),(-.004,-.013),(.012,-.006),(.016,.006),(-.002,.010),(-.013,.004)),
        ((-.020,-.002),(-.009,-.010),(.010,-.008),(.022,.002),(.006,.009),(-.011,.006)),
        ((-.012,-.006),(.002,-.012),(.015,-.003),(.010,.008),(-.006,.009),(-.014,.001)),
        ((-.018,-.004),(-.006,-.011),(.009,-.007),(.016,.003),(.001,.010),(-.014,.005)),
    )
    for index, (polygon, rgba) in enumerate(zip(shard_polygons, shard_rgba), 1):
        n = len(polygon)
        vertices = []
        for layer in (-1.0, 1.0):
            for x, y in polygon:
                z_curve = 0.0007 * (x / 0.022) ** 2 - 0.00035 * (y / 0.014) ** 2
                vertices.extend((x, y, layer * 0.00085 + z_curve))
        faces = []
        for j in range(1, n - 1):
            faces.extend(((n, n+j, n+j+1), (0, j+1, j)))
        for j in range(n):
            k = (j + 1) % n
            faces.extend(((j, k, n+k), (j, n+k, n+j)))
        mesh_name = f"broken_canister_shard_mesh_{index}"
        ET.SubElement(asset, "mesh", {
            "name": mesh_name,
            "vertex": " ".join(f"{v:.6f}" for v in vertices),
            "face": " ".join(str(v) for face in faces for v in face),
        })
        fragment_name = f"broken_canister_fragment_{index}"
        fragment = ET.SubElement(worldbody, "body", {
            "name": fragment_name, "pos": "0 0 -10"
        })
        ET.SubElement(fragment, "joint", {
            "name": f"{fragment_name}_free", "type": "free", "damping": "0.02"
        })
        ET.SubElement(fragment, "geom", {
            "name": f"{fragment_name}_geom", "type": "mesh", "mesh": mesh_name,
            "rgba": " ".join(str(v) for v in rgba),
            "contype": "0", "conaffinity": "0", "density": "900",
        })

    present_bodies = {
        child.get("name")
        for child in list(worldbody)
        if child.tag == "body"
    }
    missing = keep_top_level_bodies - present_bodies

    if missing:
        raise RuntimeError(
            f"Expected task bodies missing from MJCF: {sorted(missing)}"
        )

    # Original keyframes refer to the full scene's qpos layout. They become
    # invalid after body pruning, so remove them from this reduced model.
    keyframe = root.find("keyframe")
    if keyframe is not None:
        for key in list(keyframe.findall("key")):
            keyframe.remove(key)
        if not list(keyframe):
            root.remove(keyframe)

    # Retain only mesh assets referenced by the remaining geoms.
    asset = root.find("asset")
    if asset is not None:
        used_meshes = {
            geom.get("mesh")
            for geom in root.iter("geom")
            if geom.get("mesh")
        }
        for mesh in list(asset.findall("mesh")):
            if mesh.get("name") not in used_meshes:
                asset.remove(mesh)

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix="tracy_canister_tray_",
        suffix=".xml",
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        tree.write(
            temporary_path,
            encoding="utf-8",
            xml_declaration=True,
        )
        model = mujoco.MjModel.from_xml_path(str(temporary_path))
    finally:
        try:
            temporary_path.unlink()
        except OSError:
            pass

    print(
        "[scene] retained: Tracy robot + table/floor + "
        f"{INITIAL_CANISTER_BODY} + {REPLACEMENT_CANISTER_BODY} + "
        "Pump1/Pump2"
    )
    print(
        "[scene] removed unrelated bodies: "
        f"{', '.join(removed) if removed else 'none'}"
    )
    print("[scene] tray collision boxes preserved (Pump1/Pump2)")

    return model


def reset_to_initial_pose(model, data) -> None:
    """
    Reset simulation data and apply the configured 12-joint start pose.

    The model's initial free-joint positions are restored by mj_resetData.
    The configured arm joint positions and corresponding position-actuator
    controls are then applied before forwarding the model.
    """
    mujoco = runtime.get_mujoco()

    mujoco.mj_resetData(model, data)

    for joint_name, value in INITIAL_POSE.items():
        joint_id = named_id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )
        qpos_address = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_address] = float(value)

        actuator_name = joint_name.replace("_joint", "")
        actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_name,
        )
        if actuator_id >= 0:
            data.ctrl[actuator_id] = float(value)

    mujoco.mj_forward(model, data)
