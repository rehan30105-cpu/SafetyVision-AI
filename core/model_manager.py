import os
import time


class ModelManager:
    """Thread-safe singleton for the YOLO model.

    The model file is loaded on demand via :meth:`load_model` so that WSGI / Gunicorn
    startup on a CPU-only cloud server (Render) does not import PyTorch, Ultralytics
    or ``models/best.pt``.  In production cloud mode, the pipeline stack stays
    lightweight until an edge/client explicitly asks for inference.
    """

    _instance = None

    @classmethod
    def get_instance(cls, model_path=None, load_model=True):
        """Return the singleton instance.

        ``load_model`` (default True) is honoured at call time, which lets caller
        (e.g. the edge server) request eager model loading while cloud/render code
        can request a model-free instance.
        """
        if cls._instance is None:
            cls._instance = ModelManager(model_path)
        if load_model and not cls._instance._model_loaded:
            cls._instance.load_model()
        return cls._instance

    def __init__(self, model_path=None):
        self.model_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'best.pt'
        )

        # Model is NOT loaded here. Call load_model() explicitly.
        self.model = None
        self._model_loaded = False
        self.classes = {}

        # Real performance tracking metrics
        self.total_inferences = 0
        self.total_latency_ms = 0.0
        self.last_latency_ms = 0.0
        self.last_fps = 0.0
        self.total_confidence_sum = 0.0
        self.total_detections_count = 0
        self.model_loaded_time = time.time()

    # ------------------------------------------------------------------
    # Lazy device detection (avoids importing torch at import time)
    # ------------------------------------------------------------------
    @property
    def device(self):
        """'cuda' if a CUDA-capable GPU is available, otherwise 'cpu'."""
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'

    @property
    def device_name(self):
        """Human readable CUDA device name or 'CPU'."""
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return 'CPU'

    def load_model(self):
        """Load the YOLO model from disk.

        Safe to call repeatedly: after the first successful load the call is a no-op.
        Raises ``FileNotFoundError`` if ``model_path`` does not exist.
        """
        if self._model_loaded:
            return
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")

        import torch
        from ultralytics import YOLO

        self.model = YOLO(self.model_path)
        self.classes = self.model.names
        self._model_loaded = True

    def predict(self, frame_or_path, conf=0.35, iou=0.45, imgsz=640):
        """Run centralized YOLO inference on a numpy frame or image path.

        Raises ``RuntimeError`` if the model has not been loaded.  Cloud deployments
        must not call this until an edge/root process loads the model.
        """
        if self.model is None:
            raise RuntimeError(
                'Model not loaded. ModelManager.load_model() was not called. '
                'Cloud deployments must not perform inference without an edge agent.'
            )
        start_t = time.perf_counter()
        results = self.model.predict(
            source=frame_or_path,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self.device,
            verbose=False
        )
        latency_ms = (time.perf_counter() - start_t) * 1000.0

        self.last_latency_ms = round(latency_ms, 1)
        self.last_fps = round(1000.0 / max(latency_ms, 1.0), 1)
        self.total_inferences += 1
        self.total_latency_ms += latency_ms

        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                cls_name = self.classes.get(cls_id, f"Class {cls_id}")

                self.total_confidence_sum += confidence
                self.total_detections_count += 1

                detections.append({
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'confidence': round(confidence, 3),
                    'bbox': [round(x, 1) for x in xyxy],  # [x1, y1, x2, y2]
                    'color': self.class_colors.get(cls_name, '#94A3B8')
                })

        return detections, results[0]

    def get_stats(self):
        avg_latency = round(self.total_latency_ms / max(self.total_inferences, 1), 1)
        avg_conf = round(self.total_confidence_sum / max(self.total_detections_count, 1), 3) if self.total_detections_count > 0 else 0.0
        return {
            'model_name': 'YOLOv8n PPE & Hazard Detector',
            'model_path': self.model_path,
            'device': self.device.upper(),
            'device_name': self.device_name,
            'classes': self.classes,
            'total_inferences': self.total_inferences,
            'total_detections': self.total_detections_count,
            'last_latency_ms': self.last_latency_ms,
            'average_latency_ms': avg_latency,
            'current_fps': self.last_fps,
            'average_confidence': avg_conf,
            'uptime_seconds': round(time.time() - self.model_loaded_time, 1)
        }

