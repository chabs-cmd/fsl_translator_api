import os
import cv2
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions

from fsl_helper.helper import *

MAX_FRAMES = 15

# Load CSV
df = pd.read_csv("train.csv")

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarkerOptions = vision.HandLandmarkerOptions
HandLandmarker = vision.HandLandmarker
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
)

landmarker = HandLandmarker.create_from_options(options)

X, y = [], []
label_map = {}


def extract_single_hand_features(hand, handedness_str):
    handedness = 1.0 if handedness_str == "Right" else 0.0

    features = [handedness]
    features.extend(landmarks_to_relative(hand))
    features.extend(finger_extensions(hand))
    features.extend(fingertip_y_offsets(hand))
    features.extend(finger_angles(hand))
    features.extend(palm_normal(hand))

    return np.array(features, dtype=np.float32)


def extract_features(frame, landmarker):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    left_hand_feat = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    right_hand_feat = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)

    if result.hand_landmarks:
        for hand_lm, handed in zip(result.hand_landmarks, result.handedness):
            side = handed[0].category_name  # "Left" or "Right"
            feat = extract_single_hand_features(hand_lm, side)

            if side == "Left":
                left_hand_feat = feat
            elif side == "Right":
                right_hand_feat = feat

    return np.concatenate([left_hand_feat, right_hand_feat])


for _, row in tqdm(df.iterrows(), total=len(df)):
    vid_path = os.path.normpath(row["vid_path"])
    label_id = int(row["id_label"])
    label_name = row["label"]

    label_map[label_id] = label_name

    cap = cv2.VideoCapture(vid_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        continue

    # Uniformly sample MAX_FRAMES frame indices
    frame_indices = np.linspace(0, total_frames - 1, MAX_FRAMES).astype(int)
    sequence = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        feat = extract_features(frame, landmarker)
        sequence.append(feat)

    cap.release()

    if len(sequence) == 0:
        continue

    # Pad / truncate
    sequence = sequence[:MAX_FRAMES]
    if len(sequence) < MAX_FRAMES:
        pad = np.zeros((MAX_FRAMES - len(sequence), EXPECTED_FEATURE_LENGTH))
        sequence = np.vstack([sequence, pad])

    X.append(sequence)
    y.append(label_id)

# Convert to numpy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

os.makedirs("data", exist_ok=True)
np.save("data/X.npy", X)
np.save("data/y.npy", y)

with open("data/label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)

print("Dataset saved:", X.shape, y.shape)
