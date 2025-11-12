import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis        # type: ignore
import onnxruntime as ort                       # type: ignore

# Set your input video path
video_path = "./videos/shahzaib_magnitude.mp4"

# Use the video file name (without extension) as the output folder name
parent_folder = os.path.basename(os.path.dirname(video_path))
video_name = os.path.splitext(os.path.basename(video_path))[0]
OUTPUT_DIR = f"detected_faces_{parent_folder}_{video_name}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use GPU
if 'CUDAExecutionProvider' not in ort.get_available_providers():
    raise RuntimeError("CUDAExecutionProvider not available! Check your ONNX Runtime and CUDA installation.")
app = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# Open video file
cap = cv2.VideoCapture(video_path)
frame_count = 0
saved_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    # Detect faces
    faces = app.get(frame)
    h, w = frame.shape[:2]
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        # Clamp coordinates to frame size
        x1 = max(0, min(x1, w-1))
        x2 = max(0, min(x2, w-1))
        y1 = max(0, min(y1, h-1))
        y2 = max(0, min(y2, h-1))
        if x2 > x1 and y2 > y1:
            face_img = frame[y1:y2, x1:x2]
            if face_img.size > 0:
                # Add padding
                pad = int(0.95 * max(x2 - x1, y2 - y1))  # 25% of face size as padding
                # Calculate new coordinates with padding
                x1_pad = max(0, x1 - pad)
                y1_pad = max(0, y1 - pad)
                x2_pad = min(w, x2 + pad)
                y2_pad = min(h, y2 + pad)
                face_img_padded = frame[y1_pad:y2_pad, x1_pad:x2_pad]

                # Resize to model input size (e.g., 112x112)
                face_img_resized = cv2.resize(face_img_padded, (640, 640))
                save_path = os.path.join(OUTPUT_DIR, f"face_{frame_count}_{i}.jpg")
                # Save with highest quality
                cv2.imwrite(save_path, face_img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
                saved_count += 1

    # Dynamically resize frame for display
    display_width = 800
    h, w = frame.shape[:2]
    scale = display_width / w
    display_height = int(h * scale)
    resized_frame = cv2.resize(frame, (display_width, display_height))

    cv2.imshow("Face Detection", resized_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done! Faces saved in:", OUTPUT_DIR)
print("Total faces saved:", saved_count)