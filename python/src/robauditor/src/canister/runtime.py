"""
Shared runtime state for the canister pick-and-place application.

This module stores mutable state shared across the canister package:

- MuJoCo Python module
- Active MuJoCo viewer
- Active kinematic attachment
- Current canister body name

Other modules should access this state through the getter and setter
functions rather than maintaining their own copies of these variables.
"""

from typing import Any, Optional


# ---------------------------------------------------------------------
# Shared runtime state
# ---------------------------------------------------------------------

_mujoco: Optional[Any] = None

_active_viewer: Optional[Any] = None

_kinematic_attachment: Optional[Any] = None

_canister_body: str = "canister1"


# ---------------------------------------------------------------------
# MuJoCo module
# ---------------------------------------------------------------------

def set_mujoco(module: Any) -> None:
    """
    Register the imported MuJoCo Python module.

    Called by the main entry-point after MuJoCo has been imported.
    """
    global _mujoco

    if module is None:
        raise ValueError("MuJoCo module cannot be None.")

    _mujoco = module


def get_mujoco() -> Any:
    """
    Return the registered MuJoCo Python module.

    Raises:
        RuntimeError: If MuJoCo has not been initialised.
    """
    if _mujoco is None:
        raise RuntimeError(
            "MuJoCo has not been initialised. "
            "Call runtime.set_mujoco(mujoco) first."
        )

    return _mujoco


# ---------------------------------------------------------------------
# MuJoCo viewer
# ---------------------------------------------------------------------

def set_active_viewer(viewer: Optional[Any]) -> None:
    """
    Register the active MuJoCo viewer.

    Pass None when the viewer is closed or disabled.
    """
    global _active_viewer

    _active_viewer = viewer


def get_active_viewer() -> Optional[Any]:
    """
    Return the currently registered MuJoCo viewer.

    Returns:
        The active viewer, or None if no viewer is active.
    """
    return _active_viewer


# ---------------------------------------------------------------------
# Kinematic attachment
# ---------------------------------------------------------------------

def set_attachment(attachment: Optional[Any]) -> None:
    """
    Register the active kinematic attachment.

    Pass None to clear the attachment after object release.
    """
    global _kinematic_attachment

    _kinematic_attachment = attachment


def get_attachment() -> Optional[Any]:
    """
    Return the currently active kinematic attachment.

    Returns:
        The attachment object, or None if no attachment is active.
    """
    return _kinematic_attachment


# ---------------------------------------------------------------------
# Active canister body
# ---------------------------------------------------------------------

def set_canister_body(name: str) -> None:
    """
    Update the name of the active canister body in the MuJoCo model.

    This is particularly important during INO replacement recovery,
    where the original canister may be replaced by another body.

    All modules should use get_canister_body() rather than keeping
    their own copy of the canister body name.

    Args:
        name: Name of the active canister body.

    Raises:
        TypeError: If name is not a string.
        ValueError: If name is empty or contains only whitespace.
    """
    global _canister_body

    if not isinstance(name, str):
        raise TypeError(
            "Canister body name must be a string."
        )

    name = name.strip()

    if not name:
        raise ValueError(
            "Canister body name cannot be empty."
        )

    _canister_body = name


def get_canister_body() -> str:
    """
    Return the current active canister body name.

    Returns:
        Current MuJoCo canister body name.
    """
    return _canister_body


# ---------------------------------------------------------------------
# Runtime state reset
# ---------------------------------------------------------------------

def reset_runtime_state(
    *,
    clear_mujoco: bool = False,
    clear_viewer: bool = True,
    clear_attachment: bool = True,
    reset_canister_body: bool = False,
) -> None:
    """
    Reset selected shared runtime state.

    This function is useful when starting a new simulation or cleaning
    up after a completed simulation.

    Args:
        clear_mujoco:
            Clear the registered MuJoCo module.

        clear_viewer:
            Clear the active viewer reference.

        clear_attachment:
            Clear the active kinematic attachment.

        reset_canister_body:
            Restore the default canister body name.
    """
    global _mujoco
    global _active_viewer
    global _kinematic_attachment
    global _canister_body

    if clear_mujoco:
        _mujoco = None

    if clear_viewer:
        _active_viewer = None

    if clear_attachment:
        _kinematic_attachment = None

    if reset_canister_body:
        _canister_body = "canister1"