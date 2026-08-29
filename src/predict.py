import cv2
import numpy as np
import argparse
import os
from tensorflow.keras.models import load_model
from extract_features import extract_features_from_video

def predict_video(video_path, model_path, output_path, threshold=0.5, sequence_length=40):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please train first.")
        return

    print(f"Loading model {model_path}...")
    model = load_model(model_path)
    
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
    print("Loading MobileNetV2 feature extractor...")
    feature_extractor = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0: fps = 30
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Process video in chunks to avoid temporal aliasing on long videos
    # E.g., chunk size of 2 seconds
    chunk_frames = int(fps * 2) 
    if chunk_frames < sequence_length:
        chunk_frames = sequence_length
        
    frames_buffer = []
    annotated_buffer = []
    
    text = "Analyzing..."
    color = (0, 255, 0)
    frame_count = 0
    
    print("Processing video frames...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        annotated_buffer.append(frame.copy())
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized_frame = cv2.resize(frame_rgb, (224, 224))
        frames_buffer.append(resized_frame)
        
        # When buffer is full, make a prediction for this chunk
        if len(frames_buffer) == chunk_frames:
            # Subsample sequence_length frames from the buffer
            idxs = np.linspace(0, len(frames_buffer)-1, sequence_length, dtype=int)
            sampled_frames = np.array([frames_buffer[i] for i in idxs])
            
            preprocessed_frames = preprocess_input(sampled_frames)
            features = feature_extractor.predict(preprocessed_frames, verbose=0)
            features = np.expand_dims(features, axis=0) # Batch dim
            
            prediction = model.predict(features, verbose=0)[0]
            violent_prob = prediction[1]
            
            if violent_prob >= threshold:
                predicted_class = 1
                confidence = violent_prob
                label_text = "Violent"
                color = (0, 0, 255)
            else:
                predicted_class = 0
                confidence = prediction[0]
                label_text = "Normal"
                color = (0, 255, 0)
                
            text = f"{label_text} Activity ({confidence:.2f})"
            print(f"Chunk Prediction: {text}")
            
            # Write annotated frames
            for bf in annotated_buffer:
                cv2.putText(bf, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
                out.write(bf)
                frame_count += 1
                
            # Clear buffers for next chunk
            frames_buffer.clear()
            annotated_buffer.clear()
            
    # Process remaining frames in buffer if any
    if len(frames_buffer) > 0:
        # Pad or interpolate
        # For simplicity, we write out remaining with the last known text
        for bf in annotated_buffer:
            cv2.putText(bf, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            out.write(bf)
            frame_count += 1

    cap.release()
    out.release()
    print(f"Saved {frame_count} annotated frames to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Path to input video')
    parser.add_argument('--model', type=str, default='../violence_model.h5', help='Path to model')
    parser.add_argument('--output', type=str, default='../output.mp4', help='Path to output video')
    parser.add_argument('--threshold', type=float, default=0.5, help='Confidence threshold for violent predictions (e.g., 0.8)')
    args = parser.parse_args()
    
    predict_video(args.input, args.model, args.output, threshold=args.threshold)
