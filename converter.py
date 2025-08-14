# thermal_image_converter.py
import cv2
import numpy as np
import os

def convert_image_to_thermal(input_path: str, output_path: str):
    """
    Converts a single standard image to a simulated thermal image and saves it.
    This version is optimized for batch processing and does not display the image.

    Args:
        input_path (str): The file path for the input image.
        output_path (str): The file path to save the output thermal image.
    """
    # --- 1. Load the Image ---
    image_bgr = cv2.imread(input_path)
    if image_bgr is None:
        print(f"❌ Warning: Could not read or skipping file: {os.path.basename(input_path)}")
        return False

    # --- 2. Image Processing Pipeline ---
    try:
        # Step A: Convert to grayscale.
        gray_frame = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Step B: Enhance contrast using CLAHE.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast_enhanced_gray = clahe.apply(gray_frame)

        # Step C: Apply a Gaussian blur.
        gray_blurred = cv2.GaussianBlur(contrast_enhanced_gray, (15, 15), 0)

        # Step D: Apply the 'JET' colormap.
        thermal_image = cv2.applyColorMap(gray_blurred, cv2.COLORMAP_JET)

        # --- 3. Save the Result ---
        cv2.imwrite(output_path, thermal_image)
        return True

    except Exception as e:
        print(f"❌ Error processing {os.path.basename(input_path)}: {e}")
        return False

def process_folder(input_folder: str, output_folder: str):
    """
    Finds all images in an input folder, converts them to thermal images,
    and saves them in an output folder.

    Args:
        input_folder (str): Path to the folder containing original images.
        output_folder (str): Path to the folder where thermal images will be saved.
    """
    # --- 1. Validate Paths and Create Output Folder ---
    if not os.path.isdir(input_folder):
        print(f"❌ Error: Input folder not found at '{input_folder}'")
        return

    if not os.path.exists(output_folder):
        print(f"ℹ️ Output folder not found. Creating folder: '{output_folder}'")
        os.makedirs(output_folder)

    # --- 2. Find all valid image files ---
    supported_formats = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_formats)]

    if not image_files:
        print(f"⚠️ No images found in '{input_folder}'. Please check the folder and file extensions.")
        return

    print(f"✅ Found {len(image_files)} images to convert.")
    
    # --- 3. Loop Through Images and Convert ---
    success_count = 0
    for filename in image_files:
        input_path = os.path.join(input_folder, filename)
        
        # Create a new filename for the output image
        base, ext = os.path.splitext(filename)
        output_filename = f"{base}_thermal{ext}"
        output_path = os.path.join(output_folder, output_filename)

        print(f"-> Converting '{filename}'...")
        if convert_image_to_thermal(input_path, output_path):
            success_count += 1

    print("\n--- Conversion Complete ---")
    print(f"Successfully converted {success_count} out of {len(image_files)} images.")
    print(f"All thermal images are saved in: '{output_folder}'")


# --- HOW TO USE THIS SCRIPT ---
if __name__ == '__main__':
    # 1. IMPORTANT: Set the path to the folder containing your original images.
    #    For example: 'C:/Users/YourUser/Pictures/MyPhotos'
    input_directory = r'D:/guru/newmodel/dataset/healthy'


    # 2. IMPORTANT: Set the path to the folder where you want to save the results.
    #    For example: 'C:/Users/YourUser/Pictures/ThermalOutput'
    output_directory = r'D:/guru/newmodel/dataset/healthy2'

    # 3. Run the script.
    process_folder(input_directory, output_directory)
