import cv2
import numpy as np

def find_column_splits(vertical_projection, document_width, min_gap_ratio=0.03):
    threshold = np.max(vertical_projection) * 0.05
    gap_indices = np.where(vertical_projection < threshold)[0]
    if len(gap_indices) == 0:
        return []

    gap_blocks = []
    start_index = gap_indices[0]
    for i in range(1, len(gap_indices)):
        if gap_indices[i] != gap_indices[i-1] + 1:
            gap_blocks.append(gap_indices[start_index:i])
            start_index = i
    gap_blocks.append(gap_indices[start_index:])

    min_gap_width = int(document_width * min_gap_ratio)
    valid_gaps = [block for block in gap_blocks if len(block) > min_gap_width]

    return sorted([int(np.mean(gap)) for gap in valid_gaps])

def is_block_a_table(binary_block, line_density_thresh=0.7, min_lines=2):
    horizontal_projection = np.sum(binary_block, axis=1) / 255
    block_width = binary_block.shape[1]
    solid_lines = np.where(horizontal_projection > block_width * line_density_thresh)[0]

    if len(solid_lines) >= min_lines:
        vertical_projection = np.sum(binary_block, axis=0) / 255
        block_height = binary_block.shape[0]
        solid_cols = np.where(vertical_projection > block_height * 0.6)[0]
        if len(solid_cols) >= min_lines:
            return True
    return False

def is_likely_paragraph(binary_block, density_range=(0.05, 0.35)):
    total_pixels = binary_block.size
    if total_pixels == 0:
        return False
        
    text_pixels = np.sum(binary_block) / 255
    density = text_pixels / total_pixels
    
    min_density, max_density = density_range
    return min_density < density < max_density

def get_basename(path):
    return path.split("\\")[-1].split("/")[-1]

def get_filename_wo_ext(filename):
    parts = filename.split(".")
    if len(parts) > 1:
        return ".".join(parts[:-1])
    return filename

def process_document(image_path, output_dir, padding_ratio=0.15):
    filename = get_basename(image_path)
    file_basename = get_filename_wo_ext(filename)

    print(f"\n{'='*45}\n Processing Document: {filename}\n{'='*45}")

    img = cv2.imread(image_path)
    if img is None:
        print(f"   -> Could not read image: {image_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    height, width = thresh.shape
    vertical_projection = np.sum(thresh, axis=0)

    split_points = find_column_splits(vertical_projection, width)
    print(f"   -> Detected {len(split_points) + 1} column(s).")

    columns = []
    last_split_x = 0
    all_boundaries = split_points + [width]

    for split_x in all_boundaries:
        col_img = img[:, last_split_x:split_x]
        col_thresh = thresh[:, last_split_x:split_x]
        columns.append((col_img, col_thresh))
        last_split_x = split_x

    paragraph_count = 0
    for orig_col, thresh_col in columns:
        if thresh_col.shape[1] < 100:
            continue

        horizontal_projection = np.sum(thresh_col, axis=1)
        text_rows = np.where(horizontal_projection > 0)[0]
        if len(text_rows) == 0:
            continue

        gaps = np.diff(text_rows)
        line_gaps = gaps[gaps > 1]
        paragraph_gap_threshold = np.median(line_gaps) * 2.5 if len(line_gaps) > 0 else 20
        para_breaks = np.where(gaps > paragraph_gap_threshold)[0]
        text_blocks_indices = np.split(text_rows, para_breaks + 1)

        for block in text_blocks_indices:
            if len(block) < 5:
                continue

            y_start, y_end = block[0], block[-1]
            binary_crop = thresh_col[y_start:y_end, :]

            if is_block_a_table(binary_crop):
                print("      -> Skipped block: Identified as a table or bordered figure.")
            elif not is_likely_paragraph(binary_crop):
                print("      -> Skipped block: Identified as a dense image.")
            else:
                x_coords = np.where(np.sum(binary_crop, axis=0) > 0)[0]
                if len(x_coords) == 0: continue
                x_start, x_end = x_coords[0], x_coords[-1]
                tight_crop = orig_col[y_start:y_end, x_start:x_end]

                crop_h, crop_w = tight_crop.shape[:2]
                v_padding = int(crop_h * padding_ratio)
                h_padding = int(crop_w * padding_ratio)

                canvas = np.full((crop_h + 2*v_padding, crop_w + 2*h_padding, 3), 255, dtype=np.uint8)
                canvas[v_padding:v_padding+crop_h, h_padding:h_padding+crop_w] = tight_crop

                paragraph_count += 1
                save_name = file_basename + "_paragraph_" + str(paragraph_count) + ".png"
                save_path = output_dir + "/" + save_name
                cv2.imwrite(save_path, canvas)
                print(f"      -> Saved {save_name}")

if __name__ == '__main__':
    input_dir = r"C:\Users\Rayna\Downloads\Task B\Converted"
    output_dir = r"C:\Users\Rayna\Downloads\Task B\Result"

    for i in range(1, 9):
        file_name = f"{i:03d}.png"
        image_path = input_dir + "\\" + file_name
        process_document(image_path, output_dir, padding_ratio=0.15)
