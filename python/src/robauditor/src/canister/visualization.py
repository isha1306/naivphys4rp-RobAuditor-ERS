import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np

from . import runtime

ACTIVE_VIEWER = None

def viewer_data_lock():
    """Return MuJoCo passive-viewer lock, or a no-op context without a viewer."""
    global ACTIVE_VIEWER
    if ACTIVE_VIEWER is None:
        return nullcontext()
    try:
        return ACTIVE_VIEWER.lock()
    except Exception as exc:
        print(f"[viewer] unable to acquire viewer data lock: {exc}")
        return nullcontext()


def sync_viewer():
    """Synchronize the passive viewer after releasing any data lock."""
    global ACTIVE_VIEWER
    viewer = ACTIVE_VIEWER
    if viewer is not None:
        try:
            viewer.sync()
        except Exception as exc:
            print(f"[viewer] synchronization failed; disabling viewer updates: {exc}")
            ACTIVE_VIEWER = None


def hold_viewer_after_recovery(viewer):
    """Keep the recovered MuJoCo state visible until the viewer is closed."""
    if viewer is None:
        return
    try:
        if not viewer.is_running():
            return
        print("[viewer] recovery finished; simulation is paused at the recovered state.")
        print("[viewer] inspect the robot/canister, then close the MuJoCo window to exit.")
        while viewer.is_running():
            try:
                viewer.sync()
            except Exception as exc:
                print(f"[viewer] synchronization stopped: {exc}")
                break
            time.sleep(0.02)
    except Exception as exc:
        print(f"[viewer] unable to hold recovery view open: {exc}")

# In this kinematic demonstration the arm is moved by direct joint-coordinate
# updates. MuJoCo weld constraints are force constraints and do not automatically
# reposition a free body when qpos is edited followed only by mj_forward().
# Therefore the demo attachment explicitly carries the canister's free-joint
# pose with the gripper mount. This is a simulator-only kinematic grasp surrogate.




def save_observation(path: Path, rgb: np.ndarray):
    try:
        import imageio.v3 as iio
        iio.imwrite(path, rgb)
        return
    except Exception:
        pass
    try:
        from PIL import Image
        Image.fromarray(rgb).save(path)
    except Exception as exc:
        print(f"[warning] Could not save perception image {path}: {exc}")


def maybe_open_viewer(model, data, enabled: bool):
    if not enabled:
        return None
    try:
        return mujoco.viewer.launch_passive(model, data)
    except Exception as exc:
        print(f"[warning] Could not open MuJoCo viewer: {exc}")
        return None