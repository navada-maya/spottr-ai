"""Per-lift configuration: tracking signal, key joints, federation standards and fault thresholds.

All thresholds are deliberately conservative because single-camera 2D pose
estimates carry roughly +/-5-10 degrees of error. Edit them to suit a lifter
or a federation.
"""

# MediaPipe Pose landmark indices
NOSE = 0
L_EAR, R_EAR = 7, 8
MOUTH_L, MOUTH_R = 9, 10
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_INDEX, R_INDEX = 19, 20
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
    (15, 19), (16, 20),
]

# Joint angle definitions: name -> (a, vertex, c) for the LEFT side.
# The right side uses the mirrored landmark (+1).
ANGLE_DEFS = {
    "ankle": (L_KNEE, L_ANKLE, L_FOOT),
    "knee": (L_HIP, L_KNEE, L_ANKLE),
    "hip": (L_SHOULDER, L_HIP, L_KNEE),
    "shoulder": (L_HIP, L_SHOULDER, L_ELBOW),
    "elbow": (L_SHOULDER, L_ELBOW, L_WRIST),
    "wrist": (L_ELBOW, L_WRIST, L_INDEX),
}
ANGLE_VERTEX = {k: v[1] for k, v in ANGLE_DEFS.items()}

# signal: which point's vertical position drives rep detection
#   "hip", "shoulder", "wrist"  (midpoint of L/R or the visible side)
# turn: "down" -> the turnaround is the lowest point (eccentric first)
#       "up"   -> the turnaround is the highest point (concentric first)
# bar_proxy: where the bar is assumed to be when no bar tracker is seeded
LIFTS = {
    "squat": {
        "name": "Back squat",
        "signal": "hip", "turn": "down", "bar_proxy": "shoulder",
        "key_angles": ["knee", "hip", "ankle"],
        "graph_angles": ["knee", "hip"],
        "lockout": {"knee": 165, "hip": 165},
    },
    "bench": {
        "name": "Bench press",
        "signal": "wrist", "turn": "down", "bar_proxy": "wrist",
        "key_angles": ["elbow", "shoulder", "wrist"],
        "graph_angles": ["elbow", "shoulder"],
        "lockout": {"elbow": 160},
    },
    "deadlift": {
        "name": "Deadlift",
        "signal": "wrist", "turn": "up", "bar_proxy": "wrist",
        "key_angles": ["knee", "hip", "elbow"],
        "graph_angles": ["knee", "hip"],
        "lockout": {"knee": 165, "hip": 165},
    },
    "pullup": {
        "name": "Weighted pull-up",
        "signal": "shoulder", "turn": "up", "bar_proxy": "wrist",
        "key_angles": ["elbow", "shoulder", "hip"],
        "graph_angles": ["elbow", "shoulder"],
        "lockout": {"elbow": 155},  # dead hang at the bottom
    },
    "dip": {
        "name": "Weighted dip",
        "signal": "shoulder", "turn": "down", "bar_proxy": "wrist",
        "key_angles": ["elbow", "shoulder", "hip"],
        "graph_angles": ["elbow", "shoulder"],
        "lockout": {"elbow": 160},
    },
    "muscleup": {
        "name": "Muscle-up",
        "signal": "shoulder", "turn": "up", "bar_proxy": "wrist",
        "key_angles": ["elbow", "shoulder", "hip"],
        "graph_angles": ["elbow", "shoulder"],
        "lockout": {"elbow": 155},
    },
}

# Fault thresholds
TH = {
    "borderline_frac": 0.03,        # depth margin within 3% of segment length = borderline
    "hip_rise_ratio": 1.6,          # hips rising this much faster than shoulders early in the concentric
    "squat_trunk_lean_deg": 50,     # trunk past this from vertical at the bottom
    "heel_rise_frac": 0.04,         # heel lift as a fraction of shin length
    "bar_drift_frac": 0.20,         # bar this far (in shin lengths) from mid-foot
    "valgus_ratio": 0.85,           # knee width / ankle width below this (front view)
    "asym_deg": 12,                 # L-R angle difference
    "asym_height_frac": 0.04,       # L-R height difference as a fraction of torso length
    "early_arm_bend_deg": 155,      # deadlift elbow angle during the pull
    "kip_hip_range_deg": 30,        # hip angle swing during a pull-up/dip concentric
    "pause_speed_frac": 0.08,       # "motionless" = below 8% of the rep's peak speed
    "pause_min_s": 0.25,
    "hitch_frac": 0.03,             # downward bar travel as a fraction of rep range
}
