# ---------------------------------------------------------------------------------------------
# Converted folder is the file containing all the original report .png with all the paragraphs
# Result folder is where all the extracted paragraphs will be saved into
# ---------------------------------------------------------------------------------------------

# ---------------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------------
import cv2          # OpenCV used for image loading, processing, & saving.
import numpy as np  # NumPy used for array operations, pixel analysis, & histogram projections.


# ---------------------------------------------------------
# DETECT COLUMN GAPS & SPLIT DOCUMENT INTO MULTIPLE COLUMNS
# ---------------------------------------------------------
# Identifies gaps in vertical projection to split multi-column layouts.
# This is necessary to extract paragraphs in the correct reading order.
# Each column must be separated first, especially for multi-column documents.

def find_column_splits(vertical_projection, document_width, min_gap_ratio=0.03):
    # Threshold defines how low the value in the projection must be to be considered as a gap.
    threshold = np.max(vertical_projection) * 0.05
    
    # Find column indices where value in the projection is lower than threshold.
    gap_indices = np.where(vertical_projection < threshold)[0]
    
    # If no gap detected, return empty list to be treated as a single column.
    if len(gap_indices) == 0:
        return []

    # Split gap indices & group them into blocks.
    gap_blocks = []
    start_index = gap_indices[0]
    for i in range(1, len(gap_indices)):
        # Start a new block if there's a gap in the sequence.
        if gap_indices[i] != gap_indices[i-1] + 1:
            gap_blocks.append(gap_indices[start_index:i])
            start_index = i
            
    # Appends the last block.
    gap_blocks.append(gap_indices[start_index:])

    # Minimum width defined in pixels, for the valid gap to be considered a column seperator.
    min_gap_width = int(document_width * min_gap_ratio)
    
    # Filters & exclude out the gaps that are too narrow.
    valid_gaps = [block for block in gap_blocks if len(block) > min_gap_width]

    # Return the midpoints of valid gap blocks to be used as column seperators.
    return sorted([int(np.mean(gap)) for gap in valid_gaps])


# ---------------------------------------------------------
# IDENTIFY IF BLOCK AS TABLE OR BORDERED FIGURE
# ---------------------------------------------------------
# Determines if a block is a table by checking for horizontal & vertical solid lines.
# This is to avoid extracting structured data or figures as paragraphs.
# Tables have horizontal & vertical lines, which this function detects.
# Filtering these ensures only real paragraph content is included in the output.

def is_block_a_table(binary_block, line_density_thresh=0.7, min_lines=2):
    # Gets the horizontol projection by summing pixels values across each rows. 
    horizontal_projection = np.sum(binary_block, axis=1) / 255
    
    # Gets width of block to evaluate horizontal line density.
    block_width = binary_block.shape[1]
    
    # Identify rows that have a high density of white pixels to be considered solid horizontal lines.
    solid_lines = np.where(horizontal_projection > block_width * line_density_thresh)[0]

    # Checks if there are enough strong horizontal lines to possibly indicate a table.
    if len(solid_lines) >= min_lines:
        # Gets the vertical projection by summing pixels across each columns.
        vertical_projection = np.sum(binary_block, axis=0) / 255
        
        # Gets the height of block for column density comparison.
        block_height = binary_block.shape[0]
        
        # Identify columns with high density of white pixels as possible vertical borders.
        solid_cols = np.where(vertical_projection > block_height * 0.6)[0]
        
        # Returns true if there are enough solid vertical lines to be considered a table.
        if len(solid_cols) >= min_lines:
            return True  # Detected as table.
    return False         # Not a table structure.


# ---------------------------------------------------------
# IDENTIFY IF BLOCK IS A PARAGRAPH
# ---------------------------------------------------------
# Determines whether a binary block has the right pixel density to be a paragraph.
# This is done to filter out blocks such as noise, images, or overly dense regions.
# Paragraphs usually have moderate text density, which helps filter out non-paragraph blocks.

def is_likely_paragraph(binary_block, density_range=(0.05, 0.35)):
    # Calculate total number of pixels in the block by height × width.
    total_pixels = binary_block.size
    
    # If calcuated as 0 pixels, returns false.
    if total_pixels == 0:
        return False
        
    # Determine total text pixels by summing white pixel values.
    text_pixels = np.sum(binary_block) / 255
    
    # Calculate text density: ratio of text pixels to total pixels in the block.
    density = text_pixels / total_pixels
    
    # Split the density range into lower & upper bounds.
    min_density, max_density = density_range
    
    # Confirm paragraph if density is within lower & upper bounds.
    return min_density < density < max_density


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
# These utility functions are used to clean & prepare filenames for saving outputs.
# For the filenames stay consistent & readable when saving paragraph images.

# Extracts the base filename from a full path, removing all directory components.
def get_basename(path):
    return path.split("\\")[-1].split("/")[-1]  # Handles both Windows & Unix-style paths

# Removes file extension.
def get_filename_wo_ext(filename):
    parts = filename.split(".")      # Split the filename by dots
    if len(parts) > 1:
        return ".".join(parts[:-1])  # Join everything except the last part (the extension)
    return filename  # Return original if no extension found


# ---------------------------------------------------------
# EXTRACT PARAGRAPHS FROM IMAGE
# ---------------------------------------------------------
# Loads & processes an image of a document to extract paragraph blocks.
# Handles different column layouts & filters out non-paragraph content.

def process_document(image_path, output_dir, padding_ratio=0.15):
    # Get only the file name from the full image path.
    filename = get_basename(image_path)

    # Remove file extension to use in the saved output filename.
    file_basename = get_filename_wo_ext(filename)

    print(f"\n{'='*45}\n Processing Document: {filename}\n{'='*45}")

    # Load the image using OpenCV.
    img = cv2.imread(image_path)
    
    # If the image fails to load, skip processing.
    if img is None:
        print(f"   -> Could not read image: {image_path}")
        return

    # Convert the image to grayscale to simplify thresholding.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply Otsu’s thresholding (inverted) to binarize the image: text becomes white (255).
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # Get the dimensions of the thresholded image.
    height, width = thresh.shape

    # Compute vertical histogram to detect column structures.
    vertical_projection = np.sum(thresh, axis=0)

    # Detect vertical gaps that separate the columns.
    split_points = find_column_splits(vertical_projection, width)
    print(f"   -> Detected {len(split_points) + 1} column(s).")

    # Prepare to store each column’s image & binary version.
    columns = []
    last_split_x = 0
    all_boundaries = split_points + [width]  # Add the right-most edge as the final boundary

    # Extract each column based on split points.
    for split_x in all_boundaries:
        col_img = img[:, last_split_x:split_x]      # Original color column
        col_thresh = thresh[:, last_split_x:split_x]  # Binary (thresholded) version
        columns.append((col_img, col_thresh))        # Store both for paragraph processing
        last_split_x = split_x  # Move to next column segment

    paragraph_count = 0  # Counter to track how many paragraphs have been saved

    # Loop through each column to identify & extract paragraphs.
    for orig_col, thresh_col in columns:
        # Skip narrow columns (likely noise or unstructured content).
        if thresh_col.shape[1] < 100:
            continue

        # Compute horizontal projection to find rows containing text.
        horizontal_projection = np.sum(thresh_col, axis=1)

        # Get row indices where text appears.
        text_rows = np.where(horizontal_projection > 0)[0]
        
        if len(text_rows) == 0:
            continue  # Skip if no text is found

        # Calculate spacing between text lines.
        gaps = np.diff(text_rows)
        line_gaps = gaps[gaps > 1]  # Ignore 1-pixel spacing (still part of same line)

        # Determine paragraph break threshold: larger gaps mean a new paragraph.
        paragraph_gap_threshold = np.median(line_gaps) * 2.5 if len(line_gaps) > 0 else 20

        # Identify where paragraphs are separated by large vertical gaps.
        para_breaks = np.where(gaps > paragraph_gap_threshold)[0]

        # Group text rows into paragraph blocks based on break points.
        text_blocks_indices = np.split(text_rows, para_breaks + 1)

        for block in text_blocks_indices:
            if len(block) < 5:
                continue  # Skip very small blocks (not a real paragraph)

            y_start, y_end = block[0], block[-1]  # Vertical span of the paragraph
            binary_crop = thresh_col[y_start:y_end, :]  # Crop binary region for classification

            # Check if block is actually a table (should be skipped).
            if is_block_a_table(binary_crop):
                print("      -> Skipped block: Identified as a table or bordered figure.")
            
            # Check if it's not dense enough to be a paragraph (e.g., image or noise).
            elif not is_likely_paragraph(binary_crop):
                print("      -> Skipped block: Identified as a dense image.")
            
            else:
                # Crop horizontal bounds tightly around the text.
                x_coords = np.where(np.sum(binary_crop, axis=0) > 0)[0]
                if len(x_coords) == 0:
                    continue  # Skip if no text pixels are found

                x_start, x_end = x_coords[0], x_coords[-1]
                tight_crop = orig_col[y_start:y_end, x_start:x_end]

                # Calculate padding to give space around the cropped paragraph.
                crop_h, crop_w = tight_crop.shape[:2]
                v_padding = int(crop_h * padding_ratio)
                h_padding = int(crop_w * padding_ratio)

                # Create a white canvas & place the cropped paragraph in the center.
                canvas = np.full((crop_h + 2 * v_padding, crop_w + 2 * h_padding, 3), 255, dtype=np.uint8)
                canvas[v_padding:v_padding + crop_h, h_padding:h_padding + crop_w] = tight_crop

                # Save the cropped paragraph image to the output directory.
                paragraph_count += 1
                save_name = file_basename + "_paragraph_" + str(paragraph_count) + ".png"
                save_path = output_dir + "/" + save_name
                cv2.imwrite(save_path, canvas)
                print(f"      -> Saved {save_name}")


# ---------------------------------------------------------
# MAIN SCRIPT EXECUTION
# ---------------------------------------------------------
# This block runs when the script is executed directly.
# Loops through the input images & processes each one to extract paragraphs.

if __name__ == '__main__':
    # Set the path to the folder containing input document images.
    input_dir = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\Task B\Converted"

    # Set the path to the folder where the paragraph images will be saved.
    output_dir = r"C:\Users\User\OneDrive\Desktop\Digital Image Processing Assignment\Task B\Result"

    # Loop through images named 001.png to 008.png.
    for i in range(1, 9):
        # Construct the filename using leading zeroes (e.g., 001.png, 002.png, etc.).
        file_name = f"{i:03d}.png"

        # Combine input folder path with the filename to get full image path.
        image_path = input_dir + "\\" + file_name

        # Process the document image to extract & save paragraphs.
        process_document(image_path, output_dir, padding_ratio=0.15)
