# app.py
import sys
import cv2
from multiprocessing import Process, cpu_count, set_start_method
from collections import defaultdict
from datetime import datetime
import time

sys.path.append("../")

from streams import ReadStreams
from router import (
    post_employee_detection,
    post_batch_employee_detections,
    post_unknown_face_detection,
    LOCATION_ID
)

# Import your new advanced analyzer
from recognition import EmployeeVideoAnalyzer


# Configuration
SAVE_TO_API = True
BATCH_MODE = False  # Recommended with new tracker
BATCH_INTERVAL = 15  # seconds

class StreamProcessor:
    """Handles one stream using EmployeeVideoAnalyzer with API integration"""
    
    def __init__(self, stream_link, camera_id, core_id=0):
        self.stream_link = stream_link
        self.camera_id = camera_id
        self.core_id = core_id
        
        # Initialize analyzer per process (critical for CUDA)
        self.analyzer = EmployeeVideoAnalyzer(
            db_path="employee_db",
            similarity_threshold=0.6,
            min_presence_frames=5,
            disappearance_delay=45,  # ~1.5 sec
            device=None  # auto-detect CUDA
        )
        
        self.stream_reader = ReadStreams(stream_link)
        
        # For batch posting
        self.batch_detections = []
        self.last_batch_post = datetime.now()
        
        # Track last logged event per employee to avoid duplicates
        self.last_logged = defaultdict(lambda: {"type": None, "time": None})

    def post_event(self, employee_name, event_type, confidence=0.8, duration=None):
        """Post APPLIED/DISAPPEARED event to API"""
        now = datetime.now()
        employee_id = employee_name.replace(" ", "_").upper()  # Customize as needed
        print ("inside post event")
        
        event_key = f"{employee_name}_{event_type}"
        last = self.last_logged[event_key]
        if last["type"] == event_type and (now - last["time"]).total_seconds() < 10:
            return  # Avoid spam

        self.last_logged[event_key] = {"type": event_type, "time": now}

        detection = {
            "employee_id": employee_id,
            "employee_name": employee_name,
            "confidence": round(confidence, 3),
            "event": event_type,
            "duration_seconds": round(duration, 1) if duration else None,
            "timestamp": now,
        }

        if BATCH_MODE:
            self.batch_detections.append(detection)
        else:
            try:
                post_employee_detection(
                    employee_id=employee_id,
                    employee_name=employee_name,
                    confidence=confidence,
                    timestamp=now,
                    location_id=LOCATION_ID,
                    camera_id=self.camera_id,
                    frame=None,  # Or crop face if needed
                    is_save=SAVE_TO_API,
                )
            except Exception as e:
                print(f"[ERROR] Failed to post {event_type} for {employee_name}: {e}")

    def post_batch_if_needed(self):
        if not BATCH_MODE or not self.batch_detections:
            return
        
        now = datetime.now()
        if (now - self.last_batch_post).total_seconds() >= BATCH_INTERVAL:
            try:
                post_batch_employee_detections(
                    detections=self.batch_detections,
                    location_id=LOCATION_ID,
                    camera_id=self.camera_id,
                    is_save=SAVE_TO_API
                )
                print(f"[BATCH POST] {len(self.batch_detections)} events from {self.camera_id}")
                self.batch_detections = []
                self.last_batch_post = now
            except Exception as e:
                print(f"[ERROR] Batch post failed: {e}")

    def run(self):
        print(f"[STARTING] Stream {self.core_id} | Camera: {self.camera_id} | URL: {self.stream_link}")
        
        # Hook into analyzer logs
        original_logs = self.analyzer.employee_logs
        self.analyzer.employee_logs = []  # We'll manage our own

        frame_count = 0
        fps_estimate = 30.0

        try:
            while True:
                frame, status = self.stream_reader.read_streams()
                frame_count += 1

                if status == "skip":
                    time.sleep(0.001)
                    continue
                if status == "eof":
                    print(f"[EOF] Stream ended: {self.camera_id}")
                    break

                if frame is None:
                    continue

                # Estimate FPS dynamically
                if frame_count % 30 == 0:
                    fps_estimate = 30.0 / (time.time() - getattr(self, 'last_time', time.time()))
                    self.last_time = time.time()

                current_timestamp = frame_count / fps_estimate

                # Process every 3rd frame for performance
                if frame_count % 3 == 0:
                    # Use analyzer's internal processing
                    embeddings = self.analyzer.extract_face_embeddings(frame)
                    detected_employees = set()

                    for embedding in embeddings:
                        name, conf = self.analyzer.identify_employee(embedding)
                        if name != "Unknown" and conf >= self.analyzer.similarity_threshold:
                            detected_employees.add(name)

                    # Update tracking
                    self.analyzer.update_presence_tracking(
                        detected_employees, frame_count, current_timestamp
                    )

                    # Check for new events
                    for log_entry in self.analyzer.employee_logs[-10:]:  # Only new ones
                        if log_entry in original_logs:
                            continue
                        original_logs.append(log_entry)

                        name = log_entry['employee_name']
                        event = log_entry['event_type']
                        conf = log_entry['confidence']
                        duration = log_entry.get('duration_seconds')

                        if event == 'APPEARED':
                            print(f"POST → {name} ENTERED ({self.camera_id})")
                            self.post_event(name, "ENTERED", conf)
                        elif event == 'DISAPPEARED':
                            print(f"POST → {name} LEFT ({self.camera_id}) after {duration}s")
                            self.post_event(name, "LEFT", conf, duration)

                    # Draw UI
                    frame = self.analyzer.draw_detections(frame, [])

                # Display
                cv2.imshow(f"Camera {self.camera_id} | {self.stream_link}", frame)

                # Post batch periodically
                self.post_batch_if_needed()

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except Exception as e:
            print(f"[CRASH] Stream {self.camera_id}: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # Final batch + save logs
            self.post_batch_if_needed()
            if self.batch_detections:
                try:
                    post_batch_employee_detections(
                        detections=self.batch_detections,
                        location_id=LOCATION_ID,
                        camera_id=self.camera_id,
                        is_save=SAVE_TO_API
                    )
                except: pass

            self.analyzer.save_logs()
            self.stream_reader.release()
            cv2.destroyAllWindows()
            print(f"[STOPPED] {self.camera_id}")


def get_multiple_streams(stream_link, core_id=0, testing=False, camera_id=None):
    if camera_id is None:
        camera_id = f"CAMERA_{core_id:03d}"
    
    processor = StreamProcessor(stream_link, camera_id, core_id)
    processor.run()


def main(stream_urls, testing=False, camera_ids=None):
    num_cores = cpu_count()
    print(f"Using {num_cores} CPU cores")
    print(f"API Posting: {'ON' if SAVE_TO_API else 'OFF'}")
    print(f"Batch Mode: {BATCH_MODE}")
    print("-" * 60)

    if camera_ids is None:
        camera_ids = [f"CAM_{i}" for i in range(len(stream_urls))]

    processes = []
    for idx, stream in enumerate(stream_urls):
        cam_id = camera_ids[idx] if idx < len(camera_ids) else f"CAM_{idx}"
        p = Process(
            target=get_multiple_streams,
            args=(stream, idx % num_cores, testing, cam_id),
            daemon=False
        )
        p.start()
        processes.append(p)
        time.sleep(1)  # Stagger startup

    for p in processes:
        p.join()


if __name__ == "__main__":
    try:
        set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    stream_urls = [
        "./videos/meeting_room.mp4",
        # "rtsp://your-camera-ip:554/stream",
    ]

    camera_ids = [
        "MEETING_ROOM_01",
    ]

    main(stream_urls=stream_urls, camera_ids=camera_ids)