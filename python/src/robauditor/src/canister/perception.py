"""RGB-D segmentation and geometric perception for the canister task."""

import math

import numpy as np

from . import runtime
from .config import CAMERA_NAME, TRAY_BODIES
from .scene import get_name_id
from .types import PerceivedHole, PerceivedObject


def render_rgbd_segmentation(
    model, data, camera_id: int, width: int, height: int
):
    """Render RGB, metric depth, and MuJoCo geom segmentation images."""
    mujoco = runtime.get_mujoco()
    renderer = mujoco.Renderer(model, height=height, width=width)

    try:
        renderer.update_scene(data, camera=camera_id)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        try:
            renderer.update_scene(data, camera=camera_id)
            depth = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()

        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data, camera=camera_id)
            segmentation = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()

    finally:
        renderer.close()

    return rgb, depth, segmentation


def depth_mask_to_world_points(
    model,
    data,
    camera_id: int,
    depth: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Back-project masked metric depth pixels into MuJoCo world coordinates."""
    depth = np.asarray(depth)
    mask = np.asarray(mask, dtype=bool)

    if depth.ndim != 2:
        raise ValueError(f"Expected a 2-D depth image; received shape {depth.shape}.")
    if mask.shape != depth.shape:
        raise ValueError(
            f"Depth/mask shape mismatch: {depth.shape} versus {mask.shape}."
        )

    height, width = depth.shape
    v, u = np.nonzero(mask)

    if len(u) == 0:
        return np.empty((0, 3), dtype=float)

    distance = depth[v, u].astype(float)
    valid = (
        np.isfinite(distance)
        & (distance > 1e-4)
        & (distance < 5.0)
    )
    u, v, distance = u[valid], v[valid], distance[valid]

    if len(distance) == 0:
        return np.empty((0, 3), dtype=float)

    fovy = math.radians(float(model.cam_fovy[camera_id]))
    focal_y = 0.5 * height / math.tan(0.5 * fovy)
    focal_x = focal_y  # MuJoCo uses square pixels for this pinhole model.
    center_x = 0.5 * (width - 1)
    center_y = 0.5 * (height - 1)

    # MuJoCo camera convention: +X right, +Y up, looking along local -Z.
    x_camera = (u.astype(float) - center_x) * distance / focal_x
    y_camera = -(v.astype(float) - center_y) * distance / focal_y
    z_camera = -distance
    points_camera = np.column_stack(
        (x_camera, y_camera, z_camera)
    )

    camera_position = data.cam_xpos[camera_id].copy()
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()
    return points_camera @ camera_rotation.T + camera_position


def body_segmentation_mask(
    model,
    segmentation: np.ndarray,
    body_id: int,
) -> np.ndarray:
    """
    Return pixels labelled as geoms belonging to ``body_id``.

    MuJoCo's segmentation image stores object ID in channel 0 and object
    type in channel 1. Geom IDs are checked against model.geom_bodyid to
    avoid confusing body IDs with geom IDs.
    """
    mujoco = runtime.get_mujoco()
    segmentation = np.asarray(segmentation)

    if segmentation.ndim != 3 or segmentation.shape[2] < 2:
        raise RuntimeError(
            "Expected MuJoCo segmentation image with "
            "(object id, object type) channels."
        )

    object_ids = segmentation[..., 0].astype(np.int64)
    object_types = segmentation[..., 1].astype(np.int64)
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    geom_ids = np.flatnonzero(model.geom_bodyid == int(body_id))
    return (
        (object_types == geom_type)
        & np.isin(object_ids, geom_ids)
    )


def fit_circle_xy(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a least-squares circle in world XY to unordered ring samples."""
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(
            f"Expected an (N, >=2) point array; received {points.shape}."
        )

    xy = points[:, :2]
    if len(xy) < 12:
        raise RuntimeError(
            f"Too few visible tray-ring depth samples ({len(xy)})."
        )

    # x^2 + y^2 = 2*cx*x + 2*cy*y + k
    matrix = np.column_stack(
        (2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy)))
    )
    values = np.sum(xy * xy, axis=1)
    params, *_ = np.linalg.lstsq(matrix, values, rcond=None)

    center_x, center_y, constant = params
    radius_squared = constant + center_x * center_x + center_y * center_y

    if not np.isfinite(radius_squared) or radius_squared <= 0:
        raise RuntimeError(
            "Tray-ring circle fit produced a non-positive or invalid radius."
        )

    return (
        np.array([center_x, center_y], dtype=float),
        float(math.sqrt(radius_squared)),
    )


def estimate_perception(
    model,
    data,
    width: int,
    height: int,
    hole_index: int,
    place_z_offset: float,
):
    """
    Estimate the active canister pose and both tray-hole geometries.

    The active canister body is read from runtime state so perception follows
    the replacement canister after INO recovery.
    """
    mujoco = runtime.get_mujoco()

    if hole_index not in (1, 2):
        raise ValueError("--hole must be 1 or 2")
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Image dimensions must be positive; received {width}x{height}."
        )

    camera_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        CAMERA_NAME,
    )

    rgb, depth, segmentation = render_rgbd_segmentation(
        model,
        data,
        camera_id,
        width=width,
        height=height,
    )

    active_canister_name = runtime.get_canister_body()
    canister_body_id = get_name_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        active_canister_name,
    )
    canister_mask = body_segmentation_mask(
        model,
        segmentation,
        canister_body_id,
    )
    canister_points = depth_mask_to_world_points(
        model,
        data,
        camera_id,
        depth,
        canister_mask,
    )

    if len(canister_points) < 20:
        raise RuntimeError(
            "Canister perception failed: only "
            f"{len(canister_points)} valid depth points for "
            f"'{active_canister_name}'."
        )

    # The percentile bounds reduce sensitivity to isolated edge pixels.
    lower_bound = np.percentile(canister_points, 2.0, axis=0)
    upper_bound = np.percentile(canister_points, 98.0, axis=0)
    canister_center = 0.5 * (lower_bound + upper_bound)

    perceived_canister = PerceivedObject(
        center=canister_center,
        points=canister_points,
        pixel_count=int(canister_mask.sum()),
    )

    holes: list[PerceivedHole] = []

    for tray_name in TRAY_BODIES:
        tray_body_id = get_name_id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            tray_name,
        )
        tray_mask = body_segmentation_mask(
            model,
            segmentation,
            tray_body_id,
        )
        tray_points = depth_mask_to_world_points(
            model,
            data,
            camera_id,
            depth,
            tray_mask,
        )

        if len(tray_points) < 30:
            raise RuntimeError(
                f"Tray perception failed for {tray_name}: only "
                f"{len(tray_points)} valid depth points."
            )

        center_xy, radius = fit_circle_xy(tray_points)

        if not (0.015 <= radius <= 0.040):
            raise RuntimeError(
                f"Perceived {tray_name} ring radius {radius:.4f} m "
                "is outside the expected range; rejecting uncertain "
                "tray perception."
            )

        ring_top_z = float(np.percentile(tray_points[:, 2], 90.0))
        holes.append(
            PerceivedHole(
                name=tray_name,
                center_xy=center_xy,
                ring_top_z=ring_top_z,
                radius=radius,
                points=tray_points,
                pixel_count=int(tray_mask.sum()),
            )
        )

    chosen_hole = holes[hole_index - 1]
    target_center = np.array(
        [
            chosen_hole.center_xy[0],
            chosen_hole.center_xy[1],
            chosen_hole.ring_top_z + float(place_z_offset),
        ],
        dtype=float,
    )

    return rgb, perceived_canister, holes, chosen_hole, target_center
