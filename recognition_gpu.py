import pickle
from typing import List, Dict
import numpy as np
import faiss
import cv2


class FaceRecognizer:
    def __init__(self, embeddings_path: str, threshold: float = 1.0, score_threshold: float = 0.6):
        self.threshold = threshold
        self.score_threshold = score_threshold

        # Load all stored embeddings
        self.stored_embeddings = self.load_embeddings(embeddings_path)
        self.name_labels, self.emb_matrix = self._prepare_faiss_data(self.stored_embeddings)

        # Initialize FAISS index on GPU
        self.index = self._build_faiss_index(self.emb_matrix)

    # --------------------------
    # Load embeddings from pickle
    # --------------------------
    @staticmethod
    def load_embeddings(path: str) -> Dict[str, List[np.ndarray]]:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError("Embeddings file not found.")
        except Exception as e:
            raise RuntimeError(f"Error loading embeddings: {e}")

    # --------------------------
    # Normalize vectors
    # --------------------------
    @staticmethod
    def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        return embedding / np.linalg.norm(embedding)

    # --------------------------
    # Prepare embeddings for FAISS
    # --------------------------
    def _prepare_faiss_data(self, stored_embeddings: Dict[str, List[np.ndarray]]):
        """
        Flatten dict of embeddings into:
        - name_labels: list of names (one per embedding)
        - emb_matrix: numpy array (N, D)
        """
        name_labels = []
        emb_list = []
        for name, embs in stored_embeddings.items():
            for emb in embs:
                emb_list.append(self.normalize_embedding(np.asarray(emb, dtype=np.float32)))
                name_labels.append(name)
        emb_matrix = np.vstack(emb_list).astype('float32')
        return name_labels, emb_matrix

    # --------------------------
    # Build FAISS GPU index
    # --------------------------
    def _build_faiss_index(self, emb_matrix: np.ndarray):
        d = emb_matrix.shape[1]
        index = faiss.IndexFlatIP(d)  # Inner Product (for cosine)
        index = faiss.index_cpu_to_all_gpus(index)  # move to GPU(s)
        faiss.normalize_L2(emb_matrix)
        index.add(emb_matrix)
        return index

    # --------------------------
    # Recognize faces
    # --------------------------
    def recognize_faces(self, detections: List[dict]):
        """
        Takes detector output and returns:
        [{'bbox': (x1,y1,x2,y2), 'name': str or None, 'score': float}]
        """
        results = []

        for face in detections:
            if face["det_score"] < self.score_threshold:
                continue

            # Prepare query embedding
            emb = np.asarray(face.embedding, dtype=np.float32)
            emb = emb / np.linalg.norm(emb)
            emb = emb.reshape(1, -1).astype('float32')

            # FAISS search (find most similar embedding)
            faiss.normalize_L2(emb)
            sim, idx = self.index.search(emb, 1)  # top-1 match

            similarity = float(sim[0][0])
            matched_name = self.name_labels[idx[0][0]]
            distance = 1 - similarity  # convert to cosine distance

            if distance > self.threshold:
                matched_name = None

            x1, y1, x2, y2 = map(int, map(float, face["bbox"]))
            results.append({
                "bbox": (x1, y1, x2, y2),
                "name": matched_name,
                "score": distance
            })

        return results

    # --------------------------
    # Draw results on frame
    # --------------------------
    @staticmethod
    def draw_results(frame: np.ndarray, recognized_faces: List[dict]) -> np.ndarray:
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