import os
import cv2
import numpy as np
from utils import get_face_landmarks

data_dir = './data'

# Supported image extensions
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# Validate data directory
if not os.path.exists(data_dir):
    raise FileNotFoundError(f"Data directory '{data_dir}' not found. "
                             "Create it and add emotion subfolders.")

emotions = sorted([
    e for e in os.listdir(data_dir)
    if os.path.isdir(os.path.join(data_dir, e)) and not e.startswith('.')
])

if not emotions:
    raise ValueError(f"No emotion subfolders found in '{data_dir}'.")

print(f"Found emotions: {emotions}\n")

output = []
skipped = 0

for emotion_indx, emotion in enumerate(emotions):
    emotion_dir = os.path.join(data_dir, emotion)
    image_files = [
        f for f in os.listdir(emotion_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ]

    print(f"[{emotion}] Processing {len(image_files)} images...")
    emotion_count = 0

    for image_file in image_files:
        image_path = os.path.join(emotion_dir, image_file)

        image = cv2.imread(image_path)

        # Skip unreadable / corrupt images
        if image is None:
            print(f"  [WARN] Skipping unreadable file: {image_file}")
            skipped += 1
            continue

        face_landmarks = get_face_landmarks(image)

        if len(face_landmarks) == 1434:
            face_landmarks.append(int(emotion_indx))
            output.append(face_landmarks)
            emotion_count += 1
        else:
            # No face detected in this image
            skipped += 1

    print(f"  [OK] {emotion_count} usable samples collected")

print(f"\nTotal samples: {len(output)}  |  Skipped: {skipped}")

if len(output) == 0:
    raise ValueError("No valid samples collected. Check your images and data folder structure.")

np.savetxt('data.txt', np.asarray(output))
print("[OK] Saved to data.txt")
