# train_local_classifier.py
from ultralytics import YOLO
import torch

def main():
    # Check CUDA availability
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --- This line is correct. It loads the classification model. ---
    model = YOLO('yolov8n-cls.pt')

    # Train the model
    results = model.train(
        # --- This line is correct. It points to your dataset folder. ---
        # The model will learn the class names ('healthy', 'iron', etc.)
        # from the subfolders inside this directory.
        data=r'D:\\guru\\newmodel\\dataset',
        epochs=50,
        imgsz=224,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        workers=0  # This is a good setting for Windows
    )
    
    print(f"\nTraining complete! Best model saved to: {results.save_dir}")

if __name__ == '__main__':
    main()