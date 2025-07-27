# ---------------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------------

import cv2          # OpenCV used for image/video processing
import numpy as np  # NumPy helps with matrix and array operations



# ---------------------------------------------------------
# FILE PATHS AND PARAMETERS
# ---------------------------------------------------------

# Paths point to the input videos, watermarks, face detection model, and output file.
input_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\alley.mp4"                        # Main background video that will be processed.
pip_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\talking.mp4"                        # Small video overlay (Picture-in-Picture, or PiP) that will appear on top of the main video.
endscreen_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\endscreen.mp4"                # Outro clip that will be added at the very end of the final video.
watermark1_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\watermark1.png"                    # Path to the first watermark image.
watermark2_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\watermark2.png"                    # Path to the second watermark image.
face_model_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\New folder\face_detector.xml"           # XML file containing a pre-trained model to detect faces in the video frames.
    output_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\outputs\final_video_alley.avi"    # Where the final processed video will be saved.

# Configuration parameters
output_fps = 30.0           # Fixed frames per second (FPS) for the output video because of input videos having different FPS.
pip_scale = 0.25            # Resizing factor for the Picture-in-Picture (PiP) video, 0.25 means the PiP video will be 25% of the main video's size.
pip_margin = 20             # Margin (space) from the top and left edges for the PiP overlay, in pixels.
brightness_threshold = 100  # Value used to decide if a video scene is considered "dark." If the average brightness of the first frame is below this, the scene is dark.



# ---------------------------------------------------------
# WATERMARK PREPARATION FUNCTION
# ---------------------------------------------------------

# This function prepares a watermark image to be easily overlaid on a video frame.
# This function was used because of the watermark images isn't png with transparent background (only containing the texts), so we need to create a white watermark.
def prepare_white_watermark(path, video_dimensions):
    # Read watermark image using OpenCV. `cv2.imread()` loads an image from the given path.
    watermark_img = cv2.imread(path)
    if watermark_img is None:
        return None, None  # If the image fails to load (file not found or corrupted), return nothing.

    # Resize the watermark image to match the dimensions (width, height) of the main video.
    # `interpolation=cv2.INTER_AREA` is used to ensures the watermark maintains good visual quality without introducing stuff that could make it look distorted or unprofessional final output, to ensure it fits well in the video.
    resized = cv2.resize(watermark_img, video_dimensions, interpolation=cv2.INTER_AREA)

    # Convert the resized watermark image to grayscale to prepare for creating masks.
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Convert the grayscale image to a binary image (black and white) using thresholding.
    # `cv2.THRESH_BINARY` makes pixels brighter than 10 into white (255) and others into black (0), this helps create a "mask" that identifies where the watermark is.
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)  # Invert the mask (white areas become black, and black areas become white) to clear the area where the watermark will go.

    # Create a completely white image (all pixels are 255) with the same size as the resized watermark.
    # This will be used to make the watermark appear white, due to previous attempts to only extract the text, resulting in having an unclear white text watermark overlaid.
    white_layer = np.full(resized.shape, (255, 255, 255), dtype=np.uint8)

    # Use bitwise AND operation with the `mask` to extract only the parts of the `white_layer`
    # where the watermark actually exists (based on the original `mask`), this creates the white watermark foreground.
    white_foreground = cv2.bitwise_and(white_layer, white_layer, mask=mask)

    # Return the white version of the watermark (foreground) and its inverted mask.
    return white_foreground, mask_inv




face_cascade = cv2.CascadeClassifier(face_model_path)
if face_cascade.empty():
    exit()

video_capture = cv2.VideoCapture(input_video_path)
pip_capture = cv2.VideoCapture(pip_video_path)
endscreen_capture = cv2.VideoCapture(endscreen_video_path)

if not video_capture.isOpened():
    exit()
if not pip_capture.isOpened():
    exit()
if not endscreen_capture.isOpened():
    exit()

main_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
main_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
main_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'MJPG')
video_writer = cv2.VideoWriter(output_video_path, fourcc, output_fps, (main_width, main_height))

wm1_fg, wm1_mask_inv = prepare_white_watermark(watermark1_path, (main_width, main_height))
wm2_fg, wm2_mask_inv = prepare_white_watermark(watermark2_path, (main_width, main_height))
if wm1_fg is None or wm2_fg is None:
    exit()
watermarks = [{"fg": wm1_fg, "mask_inv": wm1_mask_inv}, {"fg": wm2_fg, "mask_inv": wm2_mask_inv}]

pip_width = int(main_width * pip_scale)
pip_height = int(main_height * pip_scale)

success, first_frame = video_capture.read()
if not success:
    video_capture.release()
    exit()

gray_first = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
brightness = np.mean(gray_first)
night = brightness < brightness_threshold

video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

frame_counter = 0
pip_is_active = True

while True:
    success, frame = video_capture.read()
    if not success:
        break

    if night:
        frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=50)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,1.15,8)

    filtered_faces = []
    for (x, y, w, h) in faces:
        if w > 40 and h > 40:
            aspect_ratio = w / h
            if 0.6 <= aspect_ratio <= 1.5:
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

    if pip_is_active:
        pip_success, pip_frame = pip_capture.read()
        if pip_success:
            pip_resized = cv2.resize(pip_frame, (pip_width, pip_height))
            frame[pip_margin:pip_margin+pip_height, pip_margin:pip_margin+pip_width] = pip_resized
        else:
            pip_is_active = False

    current_time_sec = frame_counter / output_fps
    watermark_index = int(current_time_sec / 5) % 2
    active_watermark = watermarks[watermark_index]
    frame_bg = cv2.bitwise_and(frame, frame, mask=active_watermark["mask_inv"])
    frame = cv2.add(frame_bg, active_watermark["fg"])

    video_writer.write(frame)
    frame_counter += 1

while True:
    success, end_frame = endscreen_capture.read()
    if not success:
        break
    resized_end = cv2.resize(end_frame, (main_width, main_height))
    video_writer.write(resized_end)

video_capture.release()
pip_capture.release()
endscreen_capture.release()
video_writer.release()
cv2.destroyAllWindows()
