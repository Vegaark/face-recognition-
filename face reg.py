import cv2
import face_recognition
import numpy as np

print("Face Registration Started")
print("Look at the camera...")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found")
    exit()

ret, frame = cap.read()
cap.release()

if not ret:
    print("Failed to capture image")
    exit()

# Convert BGR to RGB
rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Detect face and encode
encodings = face_recognition.face_encodings(rgb_frame)

if len(encodings) == 0:
    print("No face detected. Try again.")
else:
    face_encoding = encodings[0]
    np.save("face_data.npy", face_encoding)
    print("Face registered successfully")
