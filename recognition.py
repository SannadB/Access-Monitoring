import pickle
from typing import List, Dict
import numpy as np
from scipy.spatial.distance import cosine
import cv2


class FaceRecognizer:
    def __init__(self, embeddings_path: str, threshold: float = 1.0, score_threshold: float = 0.6):
        self.threshold = threshold
        self.score_threshold = score_threshold
        self.stored_embeddings = self.load_embeddings(embeddings_path)

    @staticmethod
    def load_embeddings(path: str) -> Dict[str, List[np.ndarray]]:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError("Embeddings file not found.")
        except Exception as e:
            raise RuntimeError(f"Error loading embeddings: {e}")

    @staticmethod
    def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        return embedding / np.linalg.norm(embedding)

    def recognize_faces(self, detections: List[dict]):
        """
        Takes detector output and returns list of dicts:
        [{ 'bbox': (x1,y1,x2,y2), 'name': str or None, 'score': float }]
        """
        results = []

        for face in detections:
            if face["det_score"] < self.score_threshold:
                continue

            embedding = face.embedding
            normalized_face_embedding = self.normalize_embedding(embedding)

            min_distance = float("inf")
            recognized_name = None

            for name, stored_embeddings in self.stored_embeddings.items():
                distances = [
                    cosine(normalized_face_embedding, self.normalize_embedding(emb))
                    for emb in stored_embeddings
                ]
                avg_distance = np.mean(distances)

                if avg_distance < min_distance:
                    min_distance = avg_distance
                    recognized_name = name

            if min_distance > self.threshold:
                recognized_name = None

            x1, y1, x2, y2 = map(int, map(float, face["bbox"]))
            results.append({
                "bbox": (x1, y1, x2, y2),
                "name": recognized_name,
                "score": min_distance
            })

        return results

    @staticmethod
    def draw_results(frame: np.ndarray, recognized_faces: List[dict]) -> np.ndarray:
        """
        Draw bounding boxes and names on the frame.
        """
        for face in recognized_faces:
            (x1, y1, x2, y2) = face["bbox"]
            name = face["name"] if face["name"] else "Unknown"

            if name == "Shahzaib":
                color = (0, 0, 255)
            elif name == "Unknown":
                color = (255, 0, 255)
            else:
                color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame
