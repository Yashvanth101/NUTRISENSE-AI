import cv2
import torch
import numpy as np
from ultralytics import YOLO
import os

try:
    from api import get_remedies_from_llm
except ImportError:
    print("❌ FATAL ERROR: 'api.py' not found. Please ensure it is in the same directory.")
    exit()

# --- Configuration ---
CLASSIFICATION_MODEL_PATH = "runs/classify/train/weights/best.pt"
PROTOTXT_PATH = "models/deploy.prototxt"
MODEL_PATH = "models/res10_300x300_ssd_iter_140000_fp16.caffemodel"

# --- Load models ---
def load_models():
    try:
        classification_model = YOLO(CLASSIFICATION_MODEL_PATH)
        print("✅ Classification model loaded successfully.")
        print(f"📊 Available classes: {list(classification_model.names.values())}")

        if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(MODEL_PATH):
            print("❌ Face detection model files not found.")
            return classification_model, None

        face_net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
        print("✅ DNN face detector loaded successfully.")
        return classification_model, face_net

    except Exception as e:
        print(f"❌ Error loading models. {e}")
        return None, None

# --- DNN Face Detection ---
def detect_faces(image, net, confidence_threshold=0.6):
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return np.array(faces)

# --- Webcam Capture with Face Detection ---
def capture_photo_with_face_detection(face_net):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return None

    print("\n📸 Camera ready! Aim at face | Press 'C' to Capture | Press 'ESC' to Quit")
    captured_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_faces(frame, face_net)
        preview = frame.copy()

        for i, (x, y, w, h) in enumerate(faces):
            color = (0, 255, 0)
            cv2.rectangle(preview, (x, y), (x + w, y + h), color, 2)
            cv2.putText(preview, f"Face {i+1}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(preview, "Press 'C' to Capture | ESC to Quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if len(faces) == 0:
            cv2.putText(preview, "❌ No Face Detected", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Camera Preview", preview)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            print("❌ Capture cancelled.")
            break
        elif key == ord('c'):
            if len(faces) > 0:
                captured_frame = frame
                print("📸 Photo captured with face(s) detected.")
                break
            else:
                print("⚠️ No face detected. Try again.")

    cap.release()
    #cv2.destroyAllWindows()
    return captured_frame

# --- Analyze Image ---
def analyze_image_with_face_check(image_bgr, classification_model, face_net):
    print("\n👤 Checking for faces...")
    faces = detect_faces(image_bgr, face_net)

    if len(faces) == 0:
        print("❌ No face detected in the image!")
        result_frame = image_bgr.copy()
        cv2.putText(result_frame, "NO FACE DETECTED", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return None, result_frame

    print(f"✅ {len(faces)} face(s) detected. Running analysis...")

    face_overlay = image_bgr.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(face_overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Thermal-like processing
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0)
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (15, 15), 0)
    thermal = cv2.applyColorMap(blurred, cv2.COLORMAP_JET)

    results = classification_model(thermal, verbose=False)

    if results and len(results) > 0:
        probs = results[0].probs
        pred_class = classification_model.names[probs.top1]
        confidence = probs.top1conf.item()

        output = thermal.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(output, (x, y), (x + w, y + h), (255, 255, 255), 2)

        cv2.putText(output, f"Prediction: {pred_class}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(output, f"Confidence: {confidence:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        print(f"🎯 Classification: {pred_class} ({confidence:.2f})")
        return pred_class, output
    else:
        print("❌ Classification failed.")
        return None, face_overlay

# --- Main App ---
if __name__ == '__main__':
    classification_model, face_net = load_models()

    if classification_model and face_net:
        photo = capture_photo_with_face_detection(face_net)

        if photo is not None:
            deficiency, result_img = analyze_image_with_face_check(photo, classification_model, face_net)

            cv2.imshow("Result", result_img)
            if deficiency:
                if deficiency.lower() != 'healthy2':
                    print(f"⚠️ Detected Deficiency: {deficiency}")
                    print("Press 'r' for remedy advice, any other key to exit.")
                    key = cv2.waitKey(0) & 0xFF
                    if key == ord('r'):
                        remedy = get_remedies_from_llm(deficiency)
                        print("\n💡 Remedy Advice:\n" + "-"*50)
                        print(remedy)
                        print("-"*50)
                else:
                    print("✅ You appear healthy!")
                    print("🎉 No deficiency detected.")
                    cv2.waitKey(0)
            else:
                print("⚠️ No valid classification result.")
                cv2.waitKey(0)
        else:
            print("⚠️ No photo captured.")
    else:
        print("❌ Models failed to load.")

    print("\n👋 App Finished.")
    #cv2.destroyAllWindows()
