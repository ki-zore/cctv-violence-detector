import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# Parameters config
SEQUENCE_LENGTH = 40
IMAGE_SIZE = (224, 224)

# Load lightweight pre-trained CNN to extract frame features
print("Loading MobileNetV2 feature extractor...")
feature_extractor = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

def extract_features_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: Could not open {video_path}")
        return np.zeros((SEQUENCE_LENGTH, 1280))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0: fps = 30
    
    if total_frames <= 0:
        print(f"Warning: Empty or missing frames in {video_path}")
        cap.release()
        return np.zeros((SEQUENCE_LENGTH, 1280)) 
        
    # Temporal Anti-Aliasing Fix:
    # Instead of spacing frames over the entire video, which makes long normal 
    # videos look like ultra-fast violent motion, we sample a fixed window.
    # We'll take a 2-second clip from the middle of the video.
    chunk_frames = fps * 2
    if chunk_frames < SEQUENCE_LENGTH:
        chunk_frames = SEQUENCE_LENGTH
        
    start_frame = max(0, (total_frames - chunk_frames) // 2)
    end_frame = min(total_frames, start_frame + chunk_frames)
    
    # Subsample sequence_length uniformly within that window
    idxs = np.linspace(start_frame, end_frame - 1, SEQUENCE_LENGTH, dtype=int)
    
    frames = []
    
    for frame_idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized_frame = cv2.resize(frame_rgb, IMAGE_SIZE)
        frames.append(resized_frame)
    
    cap.release()
    
    # Pad if video is too short
    while len(frames) < SEQUENCE_LENGTH:
        frames.append(np.zeros((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8))
        
    frames_array = np.array(frames)
    preprocessed_frames = preprocess_input(frames_array)
    
    # Extract features in batch
    extracted_features = feature_extractor.predict(preprocessed_frames, verbose=0)
    return extracted_features

def process_dataset(data_dir, output_dir):
    classes = ['Normal', 'Violent']
    all_features = []
    all_labels = []
    
    os.makedirs(output_dir, exist_ok=True)
        
    for label, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            continue
            
        for video_name in os.listdir(class_dir):
            if video_name.endswith(('.mp4', '.avi', '.mov')):
                video_path = os.path.join(class_dir, video_name)
                print(f"Extracting features from {video_path}...")
                
                features = extract_features_from_video(video_path)
                all_features.append(features)
                all_labels.append(label)
                
    if len(all_features) > 0:
        np.save(os.path.join(output_dir, 'features.npy'), np.array(all_features))
        np.save(os.path.join(output_dir, 'labels.npy'), np.array(all_labels))
        print(f"Saved {len(all_labels)} videos to {output_dir}")
    else:
        print(f"No videos found in {data_dir}/Normal or {data_dir}/Violent")

if __name__ == '__main__':
    process_dataset('../data', '../data/processed')
