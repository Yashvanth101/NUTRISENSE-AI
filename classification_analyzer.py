# classification_analyzer.py
"""
Script to analyze and organize images using a trained classification model.
This script takes a trained YOLO classification model and processes images 
to organize them by their predicted class and actual deficiency type.
"""

from ultralytics import YOLO
import cv2
import os
import shutil
from pathlib import Path
import numpy as np

# --- 1. UPDATE THESE PATHS ---
# Path to your trained classification model
MODEL_PATH = "D:\\guru\\newmodel\\runs\\classify\\train\\weights\\best.pt"

# Path to your original dataset folder
SOURCE_DATA_DIR = Path("D:\\guru\\newmodel\\dataset\\")

# Path where the analyzed results will be saved
OUTPUT_DIR = Path("D:\\guru\\newmodel\\classification_analysis\\")
# --- End Configuration ---


def analyze_classification_results():
    """
    Uses a trained YOLO classification model to predict classes for images
    and organizes them for analysis.
    """
    
    try:
        model = YOLO(MODEL_PATH)
        print(f"✅ Successfully loaded classification model from {MODEL_PATH}")
        print(f"📊 Model classes: {model.names}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Create analysis structure
    analysis_dir = OUTPUT_DIR / "predictions"
    confusion_dir = OUTPUT_DIR / "confusion_analysis"
    os.makedirs(analysis_dir, exist_ok=True)
    os.makedirs(confusion_dir, exist_ok=True)
    
    # Statistics tracking
    total_processed = 0
    correct_predictions = 0
    class_stats = {}
    
    print("\n🔍 Starting classification analysis...")
    
    for deficiency_folder in SOURCE_DATA_DIR.iterdir():
        if not deficiency_folder.is_dir():
            continue
        
        actual_class = deficiency_folder.name
        print(f"\nProcessing category: {actual_class}...")
        
        # Initialize stats for this class
        if actual_class not in class_stats:
            class_stats[actual_class] = {
                'total': 0,
                'correct': 0,
                'predictions': {}
            }
        
        category_processed = 0
        category_correct = 0
        
        for image_path in deficiency_folder.glob('*.*'):
            try:
                # Skip if not an image file
                if image_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                    continue
                
                # Load and check image
                img = cv2.imread(str(image_path))
                if img is None:
                    print(f"  ⚠️  Could not load image {image_path.name}")
                    continue
                
                # Run classification
                results = model(image_path, verbose=False)
                
                if not results or len(results) == 0:
                    print(f"  ⚠️  No results for {image_path.name}")
                    continue
                
                result = results[0]
                
                # Get prediction
                if hasattr(result, 'probs') and result.probs is not None:
                    # Classification result
                    predicted_class_id = result.probs.top1
                    predicted_class_name = model.names[predicted_class_id]
                    confidence = result.probs.top1conf.item()
                    
                    # Update statistics
                    total_processed += 1
                    category_processed += 1
                    class_stats[actual_class]['total'] += 1
                    
                    if predicted_class_name not in class_stats[actual_class]['predictions']:
                        class_stats[actual_class]['predictions'][predicted_class_name] = 0
                    class_stats[actual_class]['predictions'][predicted_class_name] += 1
                    
                    # Check if prediction is correct
                    is_correct = (predicted_class_name.lower() == actual_class.lower() or 
                                actual_class.lower() in predicted_class_name.lower() or
                                predicted_class_name.lower() in actual_class.lower())
                    
                    if is_correct:
                        correct_predictions += 1
                        category_correct += 1
                        class_stats[actual_class]['correct'] += 1
                    
                    # Create output directories for predicted class
                    pred_dir = analysis_dir / predicted_class_name / actual_class
                    os.makedirs(pred_dir, exist_ok=True)
                    
                    # Copy image to predicted directory with confidence info
                    output_filename = f"{image_path.stem}_conf{confidence:.3f}{image_path.suffix}"
                    output_path = pred_dir / output_filename
                    shutil.copy2(image_path, output_path)
                    
                    # Also organize by correctness
                    correctness = "correct" if is_correct else "incorrect"
                    confusion_subdir = confusion_dir / correctness / f"actual_{actual_class}" / f"predicted_{predicted_class_name}"
                    os.makedirs(confusion_subdir, exist_ok=True)
                    shutil.copy2(image_path, confusion_subdir / output_filename)
                    
                else:
                    print(f"  ⚠️  No classification probabilities for {image_path.name}")
                    continue
                    
            except Exception as e:
                print(f"  ❌ Error processing {image_path.name}: {e}")
                continue
        
        # Print category summary
        if category_processed > 0:
            accuracy = (category_correct / category_processed) * 100
            print(f"  📊 {actual_class}: {category_correct}/{category_processed} correct ({accuracy:.1f}%)")
    
    # Print overall summary
    print("\n" + "="*60)
    print("📊 CLASSIFICATION ANALYSIS SUMMARY")
    print("="*60)
    
    if total_processed > 0:
        overall_accuracy = (correct_predictions / total_processed) * 100
        print(f"Overall Accuracy: {correct_predictions}/{total_processed} ({overall_accuracy:.1f}%)")
        print()
        
        # Print detailed class statistics
        print("📋 Per-Class Results:")
        print("-" * 40)
        for class_name, stats in class_stats.items():
            if stats['total'] > 0:
                class_accuracy = (stats['correct'] / stats['total']) * 100
                print(f"{class_name:15}: {stats['correct']:3}/{stats['total']:3} ({class_accuracy:5.1f}%)")
                
                # Show top predictions for this class
                if stats['predictions']:
                    sorted_preds = sorted(stats['predictions'].items(), key=lambda x: x[1], reverse=True)
                    top_pred = sorted_preds[0]
                    print(f"                 Most predicted as: {top_pred[0]} ({top_pred[1]} times)")
        
        print(f"\n✅ Analysis complete! Results saved to: {OUTPUT_DIR}")
        print(f"📁 Organized predictions: {analysis_dir}")
        print(f"📁 Confusion analysis: {confusion_dir}")
        
    else:
        print("❌ No images were successfully processed!")


if __name__ == '__main__':
    analyze_classification_results()
