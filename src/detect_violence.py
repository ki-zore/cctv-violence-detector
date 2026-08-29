
import cv2
import numpy as np
import argparse
from tensorflow.keras.models import load_model

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
args = parser.parse_args()

model = load_model("models/violence_model.h5")
img_size = 128

cap = cv2.VideoCapture(args.video)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (img_size, img_size))
    img = img / 255.0
    img = np.reshape(img, (1,img_size,img_size,3))

    pred = model.predict(img)[0][0]

    label = "Violence Detected" if pred > 0.5 else "Normal Activity"

    cv2.putText(frame, label, (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

    cv2.imshow("Violence Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
