import sys
import cv2
from multiprocessing import Process, cpu_count, set_start_method
import requests
from requests import HTTPError
import time
from collections import defaultdict
from datetime import datetime, timedelta

sys.path.append("../")

from detections import FaceDetector
from recognition import FaceRecognizer
from tracker import FaceTracker  # New import
from streams import ReadStreams
from router import (
    post_employee_detection,
    post_batch_employee_detections,
    post_unknown_face_detection,
    LOCATION_ID
)

# Configuration
SAVE_TO_API = True  # Set to False for testing without API calls
DETECTION_COOLDOWN = 300  # Seconds between detections for same employee (5 minutes)
BATCH_MODE = False  # Set to True to use batch posting instead of individual posts


class DetectionTracker:
    """Track recent detections to avoid duplicate API calls"""
    
    def __init__(self, cooldown_seconds=300):
        self.cooldown = cooldown_seconds
        self.last_detection = defaultdict(lambda: datetime.min)
        self.posted_track_ids = set()  # Track which track IDs we've already posted
    
    def should_post(self, track_id: int) -> bool:
        """Check if this track_id has been posted"""
        if track_id not in self.posted_track_ids:
            self.posted_track_ids.add(track_id)
            return True
        return False
    
    def should_post_employee(self, employee_id: str) -> bool:
        """Check if enough time has passed since last detection (for re-entry)"""
        now = datetime.now()
        last_time = self.last_detection[employee_id]
        
        if (now - last_time).total_seconds() >= self.cooldown:
            self.last_detection[employee_id] = now
            return True
        return False
    
    def force_post(self, employee_id: str):
        """Force update the last detection time"""
        self.last_detection[employee_id] = datetime.now()


def get_multiple_streams(stream_link, core_id=0, testing=False, camera_id=None):
    """
    Per-process entrypoint: initializes detector, recognizer & tracker inside the process.
    Tracks faces across frames and only posts to API once per track.
    """
    # Initialize models inside the process (important for CUDA/multiprocessing)
    detector = FaceDetector()
    face_recognition_system = FaceRecognizer(embeddings_path="./embed.pkl")
    
    # Initialize tracker
    tracker = FaceTracker(
        max_age=30,  # Keep track for 30 frames without detection
        min_hits=3,   # Require 3 consecutive detections to confirm
        iou_threshold=0.3,
        embedding_threshold=0.6
    )
    
    # Initialize detection tracker to avoid spam
    detection_tracker = DetectionTracker(cooldown_seconds=DETECTION_COOLDOWN)
    
    # Set camera_id if not provided
    if camera_id is None:
        camera_id = f"CAMERA_{core_id:03d}"

    stream_reader = ReadStreams(stream_link)
    
    # For batch mode - accumulate detections
    batch_detections = []
    last_batch_post = datetime.now()
    BATCH_INTERVAL = 10  # Post batch every 10 seconds

    try:
        frame_count = 0
        while True:
            frame, status = stream_reader.read_streams()
            
            # Throttle/skip tick
            if status == "skip":
                continue

            # End of stream
            if status == "eof":
                # Post any remaining batch detections before exit
                if BATCH_MODE and batch_detections:
                    try:
                        post_batch_employee_detections(
                            detections=batch_detections,
                            location_id=LOCATION_ID,
                            camera_id=camera_id,
                            is_save=SAVE_TO_API
                        )
                    except Exception as e:
                        print(f"[ERROR] Failed to post final batch: {e}")
                break

            frame_count += 1
            img_in = frame

            # Detection
            face_detections = detector.detect_faces(img_in)

            # Default image to display
            display_img = img_in.copy()

            if face_detections:
                # Recognize faces
                recognitions = face_recognition_system.recognize_faces(face_detections)
                
                # Prepare detections for tracker
                detections_for_tracker = []
                for i, recognition in enumerate(recognitions):
                    # Get embedding from original detection
                    embedding = face_detections[i].embedding
                    
                    detections_for_tracker.append({
                        'bbox': recognition['bbox'],
                        'embedding': embedding,
                        'name': recognition.get('name', 'Unknown'),
                        'confidence': 1.0 - recognition.get('score', 1.0)  # Convert distance to confidence
                    })
                
                # Update tracker with detections
                tracked_faces = tracker.update(detections_for_tracker)
                
                # Draw tracked faces
                for tracked_face in tracked_faces:
                    print ("name", tracked_face['name'])
                    print ("confidence", tracked_face['confidence'])
                    (x1, y1, x2, y2) = tracked_face['bbox']
                    name = tracked_face['name'] if tracked_face['name'] else "Unknown"
                    track_id = tracked_face['track_id']
                    
                    # Color coding
                    if name == "Shahzaib":
                        color = (0, 0, 255)
                    elif name == "Unknown":
                        color = (255, 0, 255)
                    else:
                        color = (0, 255, 0)
                    
                    # Draw bounding box with track ID
                    cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
                    label = f"{name} (ID:{track_id})"
                    cv2.putText(display_img, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Post to API only once per track (when first confirmed)
                    if tracked_face['confidence'] > 0.4:
                        if detection_tracker.should_post(track_id):
                            current_timestamp = datetime.now()
                            
                            # Generate employee ID (you may want to use actual IDs)
                            employee_id = name.replace(" ", "_").upper()
                            
                            if not BATCH_MODE:
                                # Post immediately
                                try:
                                    print(f"[POSTING] New track detected: {name} (Track ID: {track_id})")
                                    post_employee_detection(
                                        employee_id=employee_id,
                                        employee_name=name,
                                        confidence=tracked_face['confidence'],
                                        timestamp=current_timestamp,
                                        location_id=LOCATION_ID,
                                        camera_id=camera_id,
                                        frame=frame,
                                        is_save=SAVE_TO_API
                                    )
                                except Exception as e:
                                    print(f"[ERROR] Failed to post detection for {name}: {e}")
                            else:
                                # Add to batch
                                batch_detections.append({
                                    "employee_id": employee_id,
                                    "employee_name": name,
                                    "confidence": tracked_face['confidence'],
                                    "bbox": tracked_face['bbox']
                                })
                
                # Post batch if interval has passed
                if BATCH_MODE and batch_detections:
                    now = datetime.now()
                    if (now - last_batch_post).total_seconds() >= BATCH_INTERVAL:
                        try:
                            post_batch_employee_detections(
                                detections=batch_detections,
                                location_id=LOCATION_ID,
                                camera_id=camera_id,
                                is_save=SAVE_TO_API
                            )
                            batch_detections = []
                            last_batch_post = now
                        except Exception as e:
                            print(f"[ERROR] Failed to post batch: {e}")
            
            # Show tracking info on frame
            cv2.putText(display_img, f"Frame: {frame_count} | Active Tracks: {len(tracker.tracks)}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Show the processed frame
            cv2.imshow(f"Stream {core_id}: {stream_link}", display_img)

            # Press 'q' to quit this window/process
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except requests.RequestException as e:
        print(f"[ERROR] {e}")
        raise HTTPError(f"Request error: {str(e)}")

    finally:
        # Ensure resources are released
        try:
            stream_reader.release()
        except Exception:
            pass
        cv2.destroyAllWindows()


def main(stream_urls, testing=False, camera_ids=None):
    num_cores = cpu_count()
    print(f"Number of CPU cores available: {num_cores}")
    print(f"API Posting Enabled: {SAVE_TO_API}")
    print(f"Batch Mode: {BATCH_MODE}")
    print(f"Detection Cooldown: {DETECTION_COOLDOWN} seconds")
    print(f"Tracking: ENABLED")
    print("-" * 60)

    processes = []
    
    # Generate camera IDs if not provided
    if camera_ids is None:
        camera_ids = [f"CAMERA_{i:03d}" for i in range(len(stream_urls))]

    for idx, stream in enumerate(stream_urls):
        camera_id = camera_ids[idx] if idx < len(camera_ids) else f"CAMERA_{idx:03d}"
        
        p = Process(
            target=get_multiple_streams,
            args=(stream, idx % num_cores, testing, camera_id),
            daemon=False
        )
        print(f"Starting stream: {stream}")
        print(f"  Camera ID: {camera_id}")
        print(f"  Core: {idx % num_cores}")
        p.start()
        processes.append(p)

    for p in processes:
        p.join()


if __name__ == "__main__":
    # Use 'spawn' to avoid CUDA/fork problems on some platforms
    try:
        set_start_method("spawn")
    except RuntimeError:
        pass

    stream_urls = [
        "./videos/meeting_room.mp4"
    ]
    
    # Optional: Provide specific camera IDs
    camera_ids = [
        "1"
    ]
    
    main(stream_urls=stream_urls, camera_ids=camera_ids)