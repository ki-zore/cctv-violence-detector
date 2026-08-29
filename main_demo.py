import os
import cv2
import numpy as np
import sys

# Append src so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def create_synthetic_video(filename, is_violent):
    width, height = 320, 240
    fps = 30
    duration = 2 # seconds
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    # Create simple contrasting behaviors to guarantee the model learns *something* quickly
    for i in range(fps * duration):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40) # Dark gray background
        
        if is_violent:
            # Erratic, fast-moving bright red shape simulating a struggle
            x = np.random.randint(50, width - 100)
            y = np.random.randint(50, height - 100)
            cv2.rectangle(frame, (x, y), (x+50, y+50), (0, 0, 255), -1)
            # Add some "noise" simulating fast motion
            for _ in range(20):
                nx = np.random.randint(0, width)
                ny = np.random.randint(0, height)
                cv2.circle(frame, (nx, ny), 3, (0, 0, 200), -1)
        else:
            # Smoothly moving blue shape simulating normal walking
            x = (i * 3) % (width - 50)
            y = height // 2
            cv2.circle(frame, (x+25, y+25), 25, (255, 100, 50), -1)
            
        out.write(frame)
    out.release()
    
print("Creating synthetic datasets for demonstration...")
os.makedirs('data/Normal', exist_ok=True)
os.makedirs('data/Violent', exist_ok=True)

for i in range(10):  # 10 videos per class for a fast but stable demo
    create_synthetic_video(f'data/Normal/normal_{i}.mp4', is_violent=False)
    create_synthetic_video(f'data/Violent/violent_{i}.mp4', is_violent=True)

print("\n--- PHASE 1: Extracting Spatial Features using MobileNetV2 ---")
from extract_features import process_dataset
process_dataset('data', 'data/processed')

print("\n--- PHASE 2: Training Spatio-Temporal LSTM Model ---")
from train import train
train(data_dir='data/processed', model_save_path='violence_model.h5')

print("\n--- PHASE 3: Testing & Inference on a New Video ---")
test_video = 'data/test_violent.mp4'
create_synthetic_video(test_video, is_violent=True)

from predict import predict_video
# Set Keras logging level to hide warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

predict_video(video_path=test_video, model_path='violence_model.h5', output_path='demo_output_violent.mp4')

print("\n=============================================")
print("✅ END-TO-END PIPELINE COMPLETE!")
print("=============================================")
print(f"Output annotated video saved to: demo_output_violent.mp4 (in the root directory).")
print("\nTo train on your own REAL CCTV data:")
print("1. Place your normal videos in `data/Normal/`")
print("2. Place your violent videos in `data/Violent/`")
print("3. Run `python src/extract_features.py`")
print("4. Run `python src/train.py`")
print("5. Test on a single video: `python src/predict.py --input <path> --output <path>`")
