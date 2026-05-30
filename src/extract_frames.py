
import cv2
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
args = parser.parse_args()

video_path = args.video
output_dir = "data/sample_frames"
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_path = os.path.join(output_dir, f"frame_{count}.jpg")
    cv2.imwrite(frame_path, frame)

    count += 1

print(f"Extracted {count} frames")
cap.release()
