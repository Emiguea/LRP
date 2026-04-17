import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from ultralytics import YOLO
import os


class YOLODetector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = 'cpu'
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
        if model_path is None:
            model_path = os.path.join('models', 'yolov8n.pt')
        
        self.model_path = model_path
        self.model = self._load_model()
    
    def _load_model(self) -> YOLO:
        try:
            model = YOLO(self.model_path)
            model.to(self.device)
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from {self.model_path}: {e}")
    
    def detect(
        self,
        image: np.ndarray,
        save_crops: bool = False,
        output_dir: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")
        
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id] if result.names else str(class_id)
                
                license_plate_crop = image[y1:y2, x1:x2].copy()
                
                detection = {
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': class_name,
                    'crop': license_plate_crop
                }
                
                if save_crops and output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    crop_path = os.path.join(output_dir, f'plate_{i}_{confidence:.2f}.jpg')
                    cv2.imwrite(crop_path, license_plate_crop)
                    detection['crop_path'] = crop_path
                
                detections.append(detection)
        
        return detections
    
    def detect_from_file(
        self,
        image_path: str,
        save_crops: bool = False,
        output_dir: Optional[str] = None
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image from {image_path}")
        
        detections = self.detect(image, save_crops, output_dir)
        return image, detections
    
    def update_parameters(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ):
        if confidence_threshold is not None:
            if 0.0 <= confidence_threshold <= 1.0:
                self.confidence_threshold = confidence_threshold
            else:
                raise ValueError("Confidence threshold must be between 0 and 1")
        
        if iou_threshold is not None:
            if 0.0 <= iou_threshold <= 1.0:
                self.iou_threshold = iou_threshold
            else:
                raise ValueError("IOU threshold must be between 0 and 1")
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'model_path': self.model_path,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'device': self.device,
            'model_type': 'YOLOv8'
        }
