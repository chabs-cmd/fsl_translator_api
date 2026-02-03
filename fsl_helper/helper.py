import numpy as np

SINGLE_HAND_FEATURES = 1 + 63 + 5 + 5 + 10 + 3  # handedness

EXPECTED_FEATURE_LENGTH = SINGLE_HAND_FEATURES * 2

# Color coding for visualization
COLOR_MAP = {
    0: (0, 0, 255),  # Wrist - red
    5: (0, 255, 0),  # Index MCP - green
    9: (255, 0, 0),  # Middle MCP - blue
    13: (0, 255, 255),  # Ring MCP - yellow
    17: (255, 0, 255),  # Pinky MCP - magenta
    12: (255, 255, 0),  # Middle tip - cyan
    8: (0, 128, 255),  # Index tip - orange
    4: (128, 0, 255),  # Thumb tip - purple
}


# -------------------------------
# Landmark helpers
# -------------------------------
def vec(a, b):
    return np.array([b.x - a.x, b.y - a.y, b.z - a.z])


def norm(v):
    return np.linalg.norm(v) + 1e-6


# -------------------------------
# Relative landmarks (scale + translation invariant)
# -------------------------------
def landmarks_to_relative(hand):
    wrist = hand[0]
    middle_tip = hand[12]
    scale = norm(vec(wrist, middle_tip))

    out = []
    for lm in hand:
        out.extend(
            [
                (lm.x - wrist.x) / scale,
                (lm.y - wrist.y) / scale,
                (lm.z - wrist.z) / scale,
            ]
        )
    return out


# -------------------------------
# Finger extension (open / closed)
# -------------------------------
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_MCP = [2, 5, 9, 13, 17]


def finger_extensions(hand):
    wrist = hand[0]
    features = []
    for tip, mcp in zip(FINGER_TIPS, FINGER_MCP):
        extended = norm(vec(wrist, hand[tip])) > norm(vec(wrist, hand[mcp]))
        features.append(1.0 if extended else 0.0)
    return features


# -------------------------------
# Fingertip vertical offsets
# -------------------------------
def fingertip_y_offsets(hand):
    wrist_y = hand[0].y
    return [hand[i].y - wrist_y for i in FINGER_TIPS]


# -------------------------------
# Finger joint angles
# -------------------------------
def joint_angle(a, b, c):
    v1 = vec(b, a)
    v2 = vec(b, c)
    return np.dot(v1, v2) / (norm(v1) * norm(v2))


def finger_angles(hand):
    fingers = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
        [17, 18, 19, 20],
    ]
    angles = []
    for f in fingers:
        angles.append(joint_angle(hand[f[0]], hand[f[1]], hand[f[2]]))
        angles.append(joint_angle(hand[f[1]], hand[f[2]], hand[f[3]]))
    return angles


# -------------------------------
# Palm normal (orientation)
# -------------------------------
def palm_normal(hand):
    v1 = vec(hand[0], hand[5])
    v2 = vec(hand[0], hand[17])
    normal = np.cross(v1, v2)
    normal /= norm(normal)
    return normal.tolist()
