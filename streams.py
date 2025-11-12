import cv2
import time
from configs.config import logger

class ReadStreams:
    def __init__(self, stream_url, target_fps=25):
        self.stream_url = stream_url
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        self.last_frame_time = 0
        self.capture = cv2.VideoCapture(stream_url)

        if not self.capture.isOpened():
            raise ValueError(f"Could not open stream {stream_url}")

        # Determine FPS
        self.source_fps = self.capture.get(cv2.CAP_PROP_FPS)
        if self.source_fps <= 0:
            self.source_fps = target_fps

    def read_streams(self):
        current_time = time.time()

        if current_time - self.last_frame_time < self.frame_interval:
            return None, "skip"

        ret, frame = self.capture.read()
        if not ret:
            return None, "eof"

        self.last_frame_time = current_time
        return frame, "ok"

    def release(self):
        if self.capture.isOpened():
            self.capture.release()
