# -*- coding: utf-8 -*-
"""
Task A: Brightness Detection + Face Blur
Created on Jun 14, 2025
"""

import cv2
import numpy as np
import os

#File Paths, need to change to your path
input_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\alley.mp4"
output_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\outputs\processed_video.avi"
face_model = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\face_detector.xml"

#Load Haar cascade
face_cascade = cv2.CascadeClassifier(face_model)

#Open video
vid = cv2.VideoCapture(input_path)
if not vid.isOpened():
    print("Failed to open video.")
    exit()
else:
    print("Video loaded.")

#Get frame size
width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = 50
#change the fps according to the video, can use the code below to check the fps
#fps = vid.get(cv2.CAP_PROP_FPS)
#print(f"FPS: {fps}")

#Prepare video writer
os.makedirs(os.path.dirname(output_path), exist_ok=True)
out = cv2.VideoWriter(output_path,
                      cv2.VideoWriter_fourcc(*'MJPG'),
                      fps,
                      (width, height))

#Read first frame and check brightness
success, first_frame = vid.read()
if not success:
    print("Failed to read first frame.")
    vid.release()
    exit()

gray_first = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
brightness = np.mean(gray_first)
night = brightness < 100

print(f"Brightness = {brightness:.2f}")
print("Night detected" if night else " Daytime detected")

#Reset video position to beginning before processing in loop
vid.set(cv2.CAP_PROP_POS_FRAMES, 0)

#Get total number of frames
total_no_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))

#Process all frames using a for loop
frame_counter = 0
for frame_count in range(0, total_no_frames):

    success, frame = vid.read()
    if not success:
        print(f"Failed to read frame {frame_count}")
        break

    #Increasing the brightness if it's night
    if night:
        frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=50) #may change the brightness according to the video

    #blurring the faces
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=7,
    minSize=(40, 40),  # Increased slightly
    maxSize=(300, 300) # Example max size, adjust based on your video
)
    filtered_faces = []
    for (x, y, w, h) in faces:
        if w > 40 and h > 40:  # filter out small regions
            aspect_ratio = w / h
            if 0.6 <= aspect_ratio <= 1.5:  # face-like shape
                filtered_faces.append((x, y, w, h))
        
    for (x, y, w, h) in filtered_faces:
        padding = 20
        x1 = max(x - padding, 0)
        y1 = max(y - padding, 0)
        x2 = min(x + w + padding, frame.shape[1])
        y2 = min(y + h + padding, frame.shape[0])

        roi = frame[y1:y2, x1:x2]
        blur_size = max(15, int(min(w, h) * 0.5))
        if blur_size % 2 == 0:
            blur_size += 1
        blurred = cv2.GaussianBlur(roi, (blur_size, blur_size), 30)
        frame[y1:y2, x1:x2] = blurred

    out.write(frame)
    frame_counter += 1

#Clean up
vid.release()
out.release()

print(f"Finished! Total frames written: {frame_counter}")
print(f"Output saved to: {output_path}")


