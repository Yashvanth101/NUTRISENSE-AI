# prepare_analyzer_datasets.py
from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# --- 1. UPDATE THESE PATHS ---
# Path to your newly trained local detector model
MODEL_PATH = "D:\\guru\\newmodel\\runs\\classify\\train\\weights\\best.pt"  # Using the first training run

# Path to your original dataset folder, sorted by deficiency
# (e.g., full_deficiency_dataset/iron/, full_deficiency_dataset/vit_a/, etc.)
SOURCE_DATA_DIR = Path("D:\\guru\\newmodel\\dataset\\")

# Path where the new cropped datasets will be saved
OUTPUT_DIR = Path("D:\\guru\\newmodel\\classifier\\")
# --- End Configuration ---


def prepare_data():
    """
    Uses a trained YOLO detector to find landmarks, crop them, and save them
    into a new directory structure for classification training.
    """

    try:
        model = YOLO(MODEL_PATH)
        print(f"✅ Successfully loaded detector model from {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    class_names = model.names

    for deficiency_folder in SOURCE_DATA_DIR.iterdir():
        if not deficiency_folder.is_dir():
            continue
        
        deficiency_name = deficiency_folder.name
        print(f"\nProcessing category: {deficiency_name}...")

        for image_path in deficiency_folder.glob('*.*'):
            try:
                # Skip if not an image file
                if image_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                    continue
                    
                img = cv2.imread(str(image_path))
                if img is None:
                    print(f"  Warning: Could not load image {image_path.name}")
                    continue

                results = model(image_path, verbose=False)
                
                # Check if results exist and have boxes
                if not results or len(results) == 0:
                    print(f"  Warning: No results for {image_path.name}")
                    continue
                    
                result = results[0]
                if not hasattr(result, 'boxes') or result.boxes is None or len(result.boxes) == 0:
                    print(f"  Warning: No detections found in {image_path.name}")
                    continue

                # Process each detected box
                for i, box in enumerate(result.boxes):
                    try:
                        class_id = int(box.cls[0])
                        class_name = class_names[class_id]
                        
                        save_path_dir = OUTPUT_DIR / class_name / deficiency_name
                        os.makedirs(save_path_dir, exist_ok=True)
                        
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        # Validate coordinates
                        h, w = img.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        
                        if x2 <= x1 or y2 <= y1:
                            print(f"  Warning: Invalid box coordinates for {image_path.name}")
                            continue
                            
                        cropped_image = img[y1:y2, x1:x2]

                        if cropped_image.size > 0:
                            save_file_path = save_path_dir / f"{image_path.stem}_{class_name}_{i}.jpg"
                            cv2.imwrite(str(save_file_path), cropped_image)
                            
                    except Exception as box_error:
                        print(f"  Error processing box {i} in {image_path.name}: {box_error}")
                        continue

            except Exception as e:
                print(f"  Error processing {image_path}: {e}")
                continue

    print("\n✅ Finished creating analyzer datasets!")

if __name__ == '__main__':
    prepare_data()