# import torch                              # type: ignore
# import numpy as np
# from typing import List, Tuple, Optional
# from insightface.app import FaceAnalysis  # type: ignore


# class FaceDetector:
#     def __init__(
#         self,
#         model_name: str = "buffalo_l",  # <-- Using buffalo_l as requested
#         root="../models/access_monitoring_models/",
#         providers: Optional[List[str]] = None,
#         det_size: Tuple[int, int] = (640, 640),
#     ) -> None:
#         """
#         Face detector using InsightFace FaceAnalysis.

#         Args:
#             model_name (str): Model name (e.g., buffalo_s, buffalo_l).
#             providers (Optional[List[str]]): Inference backends (default = GPU if available).
#             det_size (Tuple[int,int]): Detection input size.
#         """
#         self.model_name = model_name
#         self.root = root
#         self.det_size = det_size

#         # Automatically select CUDA or CPU provider
        
#         if providers is None:
#             if torch.cuda.is_available():
#                 print("cuda available")
#                 self.providers = ["CUDAExecutionProvider"]
#             else:
#                 self.providers = ["CPUExecutionProvider"]
#         else:
#             self.providers = providers

#         # Delay model initialization (important for multiprocessing + CUDA)
#         self.model = None
#         self.ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1

#     def _initialize_model(self):
#         """Lazily initialize the model (per process)."""
#         self.model = FaceAnalysis(
#             name=self.model_name,
#             root=self.root,
#             providers=self.providers
#         )
#         self.model.prepare(ctx_id=self.ctx_id, det_size=self.det_size)

#     def detect_faces(self, frame: np.ndarray):
#         """
#         Detect faces in a frame.

#         Args:
#             frame (np.ndarray): Input image (BGR).
#         Returns:
#             List of detected faces with bbox, score, embedding.
#         """
#         if self.model is None:
#             self._initialize_model()

#         return self.model.get(frame)




import torch                              # type: ignore
import numpy as np
from typing import List, Tuple, Optional
from insightface.app import FaceAnalysis  # type: ignore


class FaceDetector:
    def __init__(
        self,
        model_name: str = "buffalo_l",  # keep high-accuracy model
        root: str = "../models/access_monitoring_models/",
        providers: Optional[List[str]] = None,
        det_size: Tuple[int, int] = (640, 640),
    ) -> None:
        """
        Face detector using InsightFace FaceAnalysis.

        Args:
            model_name (str): Model name (e.g., buffalo_s, buffalo_l).
            root (str): model root directory.
            providers (Optional[List[str]]): Inference backends (default = GPU if available).
            det_size (Tuple[int,int]): Detection input size used by FaceAnalysis.prepare().
        """
        self.model_name = model_name
        self.root = root
        self.det_size = det_size

        # Choose providers: prefer pure CUDAExecutionProvider if CUDA is available.
        if providers is None:
            if torch.cuda.is_available():
                print("[FaceDetector] CUDA available -> using CUDAExecutionProvider")
                self.providers = ["CUDAExecutionProvider"]
            else:
                print("[FaceDetector] CUDA NOT available -> using CPUExecutionProvider")
                self.providers = ["CPUExecutionProvider"]
        else:
            self.providers = providers

        # Lazy model initialization (per process)
        self.model = None
        self.ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1

    def _initialize_model(self):
        """Lazily initialize the model (per process)."""
        print(f"[FaceDetector] Initializing FaceAnalysis (name={self.model_name}) with providers={self.providers}")
        # create FaceAnalysis instance
        self.model = FaceAnalysis(
            name=self.model_name,
            root=self.root,
            providers=self.providers
        )

        # Remove heavy/unneeded sub-models before prepare to reduce memory & startup cost
        try:
            if hasattr(self.model, "models") and "genderage" in self.model.models:
                # remove gender/age if present and not required
                print("[FaceDetector] Removing 'genderage' submodel to reduce overhead")
                self.model.models.pop("genderage", None)
        except Exception as e:
            # safe to ignore if API incompatibility; log for debugging
            print(f"[FaceDetector] Warning while pruning models: {e}")

        # Prepare model (this loads networks to the chosen provider)
        self.model.prepare(ctx_id=self.ctx_id, det_size=self.det_size)
        print("[FaceDetector] Model prepared")

    def detect_faces(self, frame: np.ndarray):
        """
        Detect faces in a frame.

        Args:
            frame (np.ndarray): Input image (BGR).
        Returns:
            detection results from FaceAnalysis.get(frame)
        """
        if self.model is None:
            self._initialize_model()

        # run detection on full-resolution frame (no resizing here)
        try:
            return self.model.get(frame)
        except Exception as e:
            # if something goes wrong, log and return empty list instead of crashing the whole process
            print(f"[FaceDetector] Error during detection: {e}")
            return []
