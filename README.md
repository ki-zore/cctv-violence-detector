
# Violence Detection in CCTV Footage (ML Project)

This project detects violent activity in CCTV video by classifying frames as **violent** or **normal**.

## Project Structure
violence_detection_project
│
├── data/
│   └── sample_frames/
│
├── models/
│   └── violence_model.h5
│
├── src/
│   ├── extract_frames.py
│   ├── train_model.py
│   └── detect_violence.py
│
└── requirements.txt

## Steps to Run

1. Install dependencies
pip install -r requirements.txt

2. Extract frames from video
python src/extract_frames.py --video input_video.mp4

3. Train the model
python src/train_model.py

4. Run detection
python src/detect_violence.py --video input_video.mp4

## Dataset
You can place violent and non-violent images inside:

data/
   violent/
   normal/

## Output
The system prints:
- Normal Activity
- Violence Detected
