"""
Configuration constants for the Tracy canister pick-and-place application.

Contains static MuJoCo model names, arm specifications, placement settings,
and initial joint configurations.

Mutable runtime state, including the currently active canister body name,
is managed separately in runtime.py.
"""

# ---------------------------------------------------------------------
# MuJoCo model object names
# ---------------------------------------------------------------------

# Original canister body name in the supplied Tracy model.
INITIAL_CANISTER_BODY = "canister1"

# Replacement canister body name used by INO recovery.
REPLACEMENT_CANISTER_BODY = "replacement_canister"

# Tray body names used for perception and placement.
TRAY_BODIES = (
    "Pump1",
    "Pump2",
)

# Camera used for RGB-D perception.
CAMERA_NAME = "d435_camera"


# ---------------------------------------------------------------------
# Robot arm specifications
# ---------------------------------------------------------------------

ARM_SPECS = {
    "left": {
        "joints": [
            "left_shoulder_pan_joint",
            "left_shoulder_lift_joint",
            "left_elbow_joint",
            "left_wrist_1_joint",
            "left_wrist_2_joint",
            "left_wrist_3_joint",
        ],
        "actuators": [
            "left_shoulder_pan",
            "left_shoulder_lift",
            "left_elbow",
            "left_wrist_1",
            "left_wrist_2",
            "left_wrist_3",
        ],
        "site": "left_pinch",
        "gripper": "left_fingers_actuator",
        "mount_body": "left_gripper_mount",
    },

    "right": {
        "joints": [
            "right_shoulder_pan_joint",
            "right_shoulder_lift_joint",
            "right_elbow_joint",
            "right_wrist_1_joint",
            "right_wrist_2_joint",
            "right_wrist_3_joint",
        ],
        "actuators": [
            "right_shoulder_pan",
            "right_shoulder_lift",
            "right_elbow",
            "right_wrist_1",
            "right_wrist_2",
            "right_wrist_3",
        ],
        "site": "right_pinch",
        "gripper": "right_fingers_actuator",
        "mount_body": "right_gripper_mount",
    },
}


# ---------------------------------------------------------------------
# Placement configuration
# ---------------------------------------------------------------------

# Canister centre height above the perceived ring top (metres).
DEFAULT_PLACE_Z_ABOVE_RING_TOP = 0.0450


# ---------------------------------------------------------------------
# Selected robot arm
# ---------------------------------------------------------------------

# Fixed selection: use the left Tracy arm.
ARM_TO_USE = "left"


# ---------------------------------------------------------------------
# Initial robot joint configuration
# ---------------------------------------------------------------------

INITIAL_POSE = {
    # Left arm
    "left_shoulder_pan_joint": 2.140,
    "left_shoulder_lift_joint": -1.317,
    "left_elbow_joint": 1.375,
    "left_wrist_1_joint": 5.603,
    "left_wrist_2_joint": 5.264,
    "left_wrist_3_joint": -1.053,

    # Right arm
    "right_shoulder_pan_joint": 4.109,
    "right_shoulder_lift_joint": -1.867,
    "right_elbow_joint": -1.341,
    "right_wrist_1_joint": 3.973,
    "right_wrist_2_joint": 0.849,
    "right_wrist_3_joint": 1.257,
}


# ---------------------------------------------------------------------
# Motion configuration
# ---------------------------------------------------------------------

# Number of final simulation ticks used when returning the arm home.
JOINT_FINAL_TICKS = 1000