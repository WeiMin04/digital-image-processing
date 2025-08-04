# ---------------------------------------------------------------------------------------------
# Alley Video
# The same code is used for the other 3 videos, except for Face Detection section
# All the resources are from the data folder as per path, and output will be saved into output folder
# ---------------------------------------------------------------------------------------------

# ---------------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------------

import cv2          # OpenCV used for image/video processing
import numpy as np  # NumPy helps with matrix and array operations



# ---------------------------------------------------------
# FILE PATHS AND PARAMETERS - FOR ALLEY VIDEO
# ---------------------------------------------------------

# Paths point to the input videos, watermarks, face detection model, and output file.
input_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\alley.mp4"                  # Main background video that will be processed.
pip_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\talking.mp4"                  # Small video overlay (Picture-in-Picture, or PiP) that will appear on top of the main video.
endscreen_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\endscreen.mp4"          # Outro clip that will be added at the very end of the final video.
watermark1_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\watermark1.png"              # Path to the first watermark image.
watermark2_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\watermark2.png"              # Path to the second watermark image.
face_model_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\data\face_detector.xml"           # XML file containing a pre-trained model to detect faces in the video frames.
output_video_path = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\outputs\final_video_alley.avi"  # Where the final processed video will be saved.

# Configuration parameters
output_fps = 30.0           # Fixed frames per second (FPS) for the output video because of input videos having different FPS.
pip_scale = 0.25            # Resizing factor for the Picture-in-Picture (PiP) video, 0.25 means the PiP video will be 25% of the main video's size.
pip_margin = 20             # Margin (space) from the top and left edges for the PiP overlay, in pixels.
brightness_threshold = 100  # Value used to decide if a video scene is considered "dark." If the average brightness of the first frame is below this, the scene is dark.

print("Script initialized with all paths and parameters.")


# ---------------------------------------------------------
# WATERMARK PREPARATION FUNCTION
# ---------------------------------------------------------

# This function prepares a watermark image to be easily overlaid on a video frame.
# This function was used because of the watermark images isn't png with transparent background (only containing the texts), so we need to create a white watermark.
def prepare_white_watermark(path, video_dimensions):
    print(f"   - Preparing watermark from: {path}")
    # Read watermark image using OpenCV. `cv2.imread()` loads an image from the given path.
    watermark_img = cv2.imread(path)
    if watermark_img is None:
        print(f"   - ERROR: Failed to read watermark image at {path}.")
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

    print(f"   - Watermark prepared successfully.")
    # Return the white version of the watermark (foreground) and its inverted mask.
    return white_foreground, mask_inv



# ---------------------------------------------------------
# LOAD FACE DETECTOR (Haar Cascade Classifier)
# ---------------------------------------------------------
print("\nLoading face detection model...")
# Loading the pre-trained face detection model from the group assignment zip file.
face_cascade = cv2.CascadeClassifier(face_model_path) # `cv2.CascadeClassifier()` initializes the face detection model using the XML file.
if face_cascade.empty():
    print("Error: Face model failed to load. Please check the path.") # Print an error message if the model couldn't be loaded.
    exit()  # Exit the program if the face detection model isn't loaded correctly.
print("Face detection model loaded successfully.")


# ---------------------------------------------------------
# OPEN VIDEO STREAMS
# ---------------------------------------------------------
print("\nOpening video files...")
# Open each video file using `cv2.VideoCapture` for the program to read frames from the videos.
video_capture = cv2.VideoCapture(input_video_path)       # Opens the main input video.
pip_capture = cv2.VideoCapture(pip_video_path)           # Opens the Picture-in-Picture video.
endscreen_capture = cv2.VideoCapture(endscreen_video_path)  # Opens the end screen video.

# Exit if any of the videos fail to load (incorrect path or corrupted file).
if not video_capture.isOpened() or not pip_capture.isOpened() or not endscreen_capture.isOpened():
    print("Error: One or more video files failed to load. Please check the paths.") # Informing the error.
    exit() # Stop the program if any video cannot be opened.
print("All video files opened successfully.")


# ---------------------------------------------------------
# GET VIDEO PROPERTIES
# ---------------------------------------------------------
print("\nReading video properties and setting up writer")
# Get the width and height of the main video to set up the output video and resize overlays correctly.
main_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))   # Get the width of the video frames.
main_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))  # Get the height of the video frames.
print(f"   - Main video dimensions: {main_width}x{main_height}")
print(f"   - Output FPS set to: {output_fps}")

# Create a `cv2.VideoWriter` object to save the processed video.
# `output_video_path`: Where the video will be saved.
# `fourcc`: A 4-character code (codec) for compressing the video (MJPG is a common codec for AVI files).
# `output_fps`: The frames per second for the output video.
# `(main_width, main_height)`: The resolution of the output video.
fourcc = cv2.VideoWriter_fourcc(*'MJPG') # Define the video codec.
video_writer = cv2.VideoWriter(output_video_path, fourcc, output_fps, (main_width, main_height))
print(f"Video writer configured for output: {output_video_path}")


# ---------------------------------------------------------
# PREPARE WATERMARK IMAGES
# ---------------------------------------------------------
print("\nPreparing watermarks...")
# Call the `prepare_white_watermark` function for both watermark images.
wm1_fg, wm1_mask_inv = prepare_white_watermark(watermark1_path, (main_width, main_height))  # Prepare the first watermark image.
wm2_fg, wm2_mask_inv = prepare_white_watermark(watermark2_path, (main_width, main_height))  # Prepare the second watermark image.

# If either watermark failed to load (returned None), then stop the process.
if wm1_fg is None or wm2_fg is None:
    print("Error: One or both watermarks failed to load or prepare.")  # Informing the error.
    exit()  # Exit the program if watermarks aren't ready.

# Store both watermark data (foreground and inverted mask) in a list, this makes it easy to switch between them later for alternating.
watermarks = [{"fg": wm1_fg, "mask_inv": wm1_mask_inv}, {"fg": wm2_fg, "mask_inv": wm2_mask_inv}]
print("Both watermarks are ready.")

# Calculate the precise dimensions for the Picture-in-Picture (PiP) video based on the scaling factor, to ensure the PiP video fits correctly in the main video as an overlay.
pip_width = int(main_width * pip_scale)
pip_height = int(main_height * pip_scale)
print(f"   - PiP dimensions calculated: {pip_width}x{pip_height}")


# ---------------------------------------------------------
# DETECT IF VIDEO IS DARK (Low Brightness)
# ---------------------------------------------------------
print("\nAnalyzing video brightness...")
# Read the first frame of the main video to determine its overall brightness.
success, first_frame = video_capture.read()
if not success:
    print("Error: Could not read the first frame of the main video.") # Error message if no frame can be read.
    video_capture.release() # Release the video capture object.
    exit() # Exit the program.

gray_first = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)          # Convert the first frame to grayscale, as brightness calculations are easier in grayscale.
brightness = np.mean(gray_first)                                    # Calculate the average pixel intensity (brightness) of the grayscale frame.
print(f"   - Average brightness of first frame: {brightness:.2f}")
night = brightness < brightness_threshold                           # Set `night` to True if the brightness is below the defined threshold, indicating a dark scene.

if night:
    print("   - Dark scene detected. Brightness will be enhanced.")
else:
    print("   - Bright scene detected. No brightness enhancement needed.")

video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)               # Reset the video capture to the beginning, so we can process the video from the start again after checking brightness.
frame_counter = 0                                           # Initialize a frame counter to keep track of the current frame number.
pip_is_active = True                                        # Flag to control whether the PiP video should be active. Starts as True.
print("   - Resetting video to start processing from frame 0.")


# ---------------------------------------------------------
# PROCESS EACH FRAME IN MAIN VIDEO
# ---------------------------------------------------------
print("\nStarting main video processing loop...")
# This is the main loop that processes the `input_video_path` frame by frame.
while True:
    success, frame = video_capture.read() # Read the next frame from the main video.
    if not success:
        print("\nReached end of main video.")
        break  # If `success` is False, it means we've reached the end of the video, so we break the loop.

    if frame_counter % 100 == 0:
        print(f"   - Processing frame #{frame_counter}...")
    
    # ------------------- DARK SCENE BRIGHTENING -------------------
    # If the `night` flag is True (meaning the video is dark), enhance the brightness of the current frame.
    # `alpha` controls contrast (1.3 increases it slightly), `beta` controls brightness (50 adds to pixel values).
    if night:
        frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=50) # Makes the dark scenes brighter and a bit more contrasted.

    
    # ------------------- FACE DETECTION -------------------
    # Convert the current frame to grayscale for face detection, as face detection models usually work better on grayscale.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Detect faces in the grayscale frame.
    # `1.15`: scale factor (how much the image is shrunk at each step of detection).
    # `8`: minNeighbors (how many neighboring rectangles need to be detected to consider a face found).
    faces = face_cascade.detectMultiScale(gray, 1.15, 8)

    '''
    # Haar Cascade adjustment for other videos
    # Office Video
    faces = face_cascade.detectMultiScale(gray, 1.2, 8)
    
    # Singapore Video
    faces = face_cascade.detectMultiScale(gray, 1.05, 10)

    # Traffic Video
    faces = face_cascade.detectMultiScale(gray, 1.15, 8)
    '''

    # Filter faces based on size and aspect ratio to avoid detecting very small or oddly shaped objects as faces.
    filtered_faces = []
    for (x, y, w, h) in faces: # Loop through each detected face (x, y are top-left coordinates; w, h are width and height).
        if w > 40 and h > 40:  # Only consider detections larger than 40x40 pixels to avoid blurring small objects that are not faces.
            # Calculate the aspect ratio of the detected face.
            aspect_ratio = w / h
            if 0.6 <= aspect_ratio <= 1.5: # Ensure the face is somewhat square-like (aspect ratio between 0.6 and 1.5).
                filtered_faces.append((x, y, w, h)) # Add valid faces to the list.

    
    # ------------------- FACE BLURRING -------------------
    # Loop through the `filtered_faces` and apply a blur to each detected face area.
    if len(filtered_faces) > 0 and frame_counter % 100 == 0:
        print(f"      - Detected and blurring {len(filtered_faces)} face(s) in frame #{frame_counter}.")
        
    for (x, y, w, h) in filtered_faces:
        padding = 20 # Add some extra space around the detected face for the blur.
        x1 = max(x - padding, 0) # Calculate the top-left X coordinate for the blur region, ensuring it doesn't go below 0.
        y1 = max(y - padding, 0) # Calculate the top-left Y coordinate, ensuring it doesn't go below 0.
        x2 = min(x + w + padding, frame.shape[1]) # Calculate the bottom-right X coordinate, ensuring it stays within frame width.
        y2 = min(y + h + padding, frame.shape[0]) # Calculate the bottom-right Y coordinate, ensuring it stays within frame height.

        roi = frame[y1:y2, x1:x2] # Extract the Region of Interest (roi), which is the part of the frame where the face is.
        blur_size = max(15, int(min(w, h) * 0.5)) # Determine the blur strength (at least 15, or half the smaller dimension of the face).
        if blur_size % 2 == 0: # Gaussian blur kernel size must be odd, if even, make it odd. This ensures proper centering, symmertry, and mathematical correctness for convolution operation (Gaussian blur).
            blur_size += 1
        blurred = cv2.GaussianBlur(roi, (blur_size, blur_size), 30) # Apply Gaussian blur to the roi (Region of Interest).
        frame[y1:y2, x1:x2] = blurred # Place the blurred roi (Region of Interest) back into the original frame.

    
    # ------------------- PICTURE-IN-PICTURE (PiP) -------------------
    # If the `pip_is_active` flag is True, try to overlay the PiP video.
    if pip_is_active:
        pip_success, pip_frame = pip_capture.read() # Read a frame from the PiP video.
        if pip_success: # If a frame was successfully read from the PiP video:
            pip_resized = cv2.resize(pip_frame, (pip_width, pip_height)) # Resize the PiP frame to the calculated PiP dimensions.
            frame[pip_margin:pip_margin+pip_height, pip_margin:pip_margin+pip_width] = pip_resized # Overlay the resized PiP frame onto the main video frame at the specified margin position.
        else:
            print("   - PiP video has ended. Deactivating PiP overlay.")
            pip_is_active = False  # If the PiP video runs out of frames, set `pip_is_active` to False to stop trying to overlay it.

    
    # ------------------- WATERMARK OVERLAY -------------------
    current_time_sec = frame_counter / output_fps # Calculate the current time in seconds based on the frame counter and output FPS.
    watermark_index = int(current_time_sec / 5) % 2 # Decide which watermark to use (alternates every 5 seconds (0 or 1)).
    active_watermark = watermarks[watermark_index] # Select the current watermark data (foreground and mask) from the list.

    # Apply the watermark:
    # 1. Clear the area where the watermark will go using the inverted mask.
    #    `bitwise_and(frame, frame, mask=active_watermark["mask_inv"])` makes the watermark area black in the `frame_bg`.
    frame_bg = cv2.bitwise_and(frame, frame, mask=active_watermark["mask_inv"])
    # 2. Add the white watermark foreground to the cleared background.
    #    `cv2.add()` adds the pixel values of the background and the white watermark, placing the watermark.
    frame = cv2.add(frame_bg, active_watermark["fg"])

    
    # ------------------- DISPLAY FRAME -------------------
    video_writer.write(frame) # Write the processed frame to the output video file.
    frame_counter += 1 # Increment the frame counter for the next loop iteration.



# ---------------------------------------------------------
# APPEND END SCREEN VIDEO
# ---------------------------------------------------------
print("\nAppending end screen video...")
# After the main video is processed, this loop appends the end screen video.
while True:
    success, end_frame = endscreen_capture.read() # Read a frame from the end screen video.
    if not success:
        print("End screen video appended successfully.")
        break # If no more frames, break the loop.
    resized_end = cv2.resize(end_frame, (main_width, main_height)) # Resize the end screen frame to match the main video's resolution.
    video_writer.write(resized_end) # Write the resized end screen frame to the output video.



# ---------------------------------------------------------
# RELEASE ALL VIDEO FILES AND CLOSE WINDOWS
# ---------------------------------------------------------
print("\nReleasing all video resources...")
# Release all the video capture and writer objects to free up resources and ensure the output video file is properly saved.
video_capture.release()          # Releases the main input video.
pip_capture.release()            # Releases the PiP video.
endscreen_capture.release()      # Releases the end screen video.
video_writer.release()           # Releases the video writer, finalizing the output video file.
cv2.destroyAllWindows()          # Closes all OpenCV windows that might have been opened.

print(f"\nProcessing complete! Final video saved to: {output_video_path}")
