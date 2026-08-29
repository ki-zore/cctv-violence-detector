# CCTV Violence Detection

An end-to-end framework for classifying normal and violent activities in CCTV footage using a CNN-RNN (MobileNetV2 + LSTM) architecture.

## How it works
1. **Feature Extraction**: Given an input video, frames are periodically extracted. A pre-trained CNN (`MobileNetV2`) compresses each frame into a dense 1D feature vector that captures the spatial context.
2. **Sequential Modeling**: An LSTM network processes this sequence of frames to capture temporal (motion) dependencies and detect whether violent actions are taking place.
3. **Inference**: A new video can be processed and labeled with "Violent" or "Normal", complete with its confidence level.

## Getting Started

First, install the required packages:
```bash
pip install -r requirements.txt
```

### Try the Working Project Immediately
Run the main demonstration file. It automatically generates a small subset of synthetic data, runs feature extraction, trains the LSTM sequence model, tests on a new synthetic video, and generated an annotated output video:
```bash
python main_demo.py
```

### Training on Custom Real CCTV Data
1. Put your video files (`.mp4`, `.avi`, etc.) into `data/Normal/` and `data/Violent/` respectively.
2. Navigate to `src` directory, or from the root run:
   ```bash
   python src/extract_features.py
   ```
   *This extracts and saves preprocessed feature arrays to `data/processed/`.*
3. Train the model:
   ```bash
   python src/train.py
   ```
   *This creates `violence_model.h5` in the root folder.*

### Running Inference
Test your model out on any video you want:
```bash
python src/predict.py --input path/to/your/cctv.mp4 --output annotated_output.mp4
```
