# -*- coding: utf-8 -*-
"""
Created on Sat Jun 14 22:47:11 2025

@author: User
"""

import cv2
import numpy as np

# Open the input video
vid = cv2.VideoCapture(r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\street.mp4")

# ✅ Check if video loaded successfully
if not vid.isOpened():
    print("❌ Failed to open video.")
    exit()
else:
    print("✅ Video loaded.")

# ✅ Get the actual width and height of the input video
width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = vid.get(cv2.CAP_PROP_FPS)
print(f"Video resolution: {width}x{height}, FPS: {fps}")

# Output video writer
out = cv2.VideoWriter(
    r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\outputs\processed_video.avi",
    cv2.VideoWriter_fourcc(*"MJPG"), 
    fps, 
    (width, height)
)

# Load Haar cascade model for face detection
face_cascade = cv2.CascadeClassifier(
    r"C:\Users\User\anaconda3\Lib\site-packages\cv2\data\haarcascade_frontalface_default.xml"
)

# Frame processing
frame_count = 0
while True:
    success, frame = vid.read()
    if not success:
        print("✅ Finished processing all frames.")
        break

    # Detect and blur faces
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        face_region = frame[y:y+h, x:x+w]
        blurred = cv2.GaussianBlur(face_region, (51, 51), 30)
        frame[y:y+h, x:x+w] = blurred

    out.write(frame)
    frame_count += 1

print(f"✅ Total frames written: {frame_count}")

# Cleanup
vid.release()
out.release()
cv2.destroyAllWindows()

