import cv2
import numpy as np
import os
import time
from typing import Tuple, Optional, Dict, Any, List
from datetime import datetime


def load_image(image_path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    image = cv2.imread(image_path, flags)
    if image is None:
        raise ValueError(f"Failed to read image from: {image_path}")
    
    return image


def save_image(image_path: str, image: np.ndarray) -> bool:
    if image is None or image.size == 0:
        raise ValueError("Invalid image to save")
    
    os.makedirs(os.path.dirname(image_path), exist_ok=True)
    return cv2.imwrite(image_path, image)


def draw_bounding_box(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: Optional[str] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    output = image.copy()
    
    cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
    
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        (text_width, text_height), _ = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        
        cv2.rectangle(
            output,
            (x1, y1 - text_height - 10),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        cv2.putText(
            output,
            label,
            (x1, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness
        )
    
    return output


def generate_unique_filename(extension: str = 'jpg') -> str:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f'{timestamp}.{extension}'


def ensure_dir_exists(directory: str) -> None:
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def calculate_processing_time(start_time: float) -> float:
    return time.time() - start_time


def format_processing_time(seconds: float) -> str:
    if seconds < 1:
        return f'{seconds * 1000:.2f} ms'
    elif seconds < 60:
        return f'{seconds:.2f} s'
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f'{minutes} min {secs:.2f} s'


def resize_with_aspect_ratio(
    image: np.ndarray,
    max_size: int = 1024
) -> Tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    
    if max(h, w) <= max_size:
        return image, 1.0
    
    if h > w:
        scale = max_size / h
        new_h, new_w = max_size, int(w * scale)
    else:
        scale = max_size / w
        new_h, new_w = int(h * scale), max_size
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def convert_to_rgb(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def convert_to_bgr(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


def validate_license_plate_text(text: str) -> bool:
    if not text:
        return False
    
    text = text.strip().replace(' ', '')
    
    if len(text) < 7 or len(text) > 8:
        return False
    
    return True


def clean_license_plate_text(text: str) -> str:
    if not text:
        return ''
    
    text = text.strip().upper()
    text = text.replace(' ', '').replace('-', '').replace('.', '')
    
    return text


def combine_detection_recognition(
    detections: List[Dict[str, Any]],
    recognitions: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    combined = []
    
    for i, det in enumerate(detections):
        det_bbox = det['bbox']
        det_center = ((det_bbox[0] + det_bbox[2]) / 2, (det_bbox[1] + det_bbox[3]) / 2)
        
        best_recog = None
        min_distance = float('inf')
        
        for recog in recognitions:
            rec_bbox = recog['bbox']
            rec_center = ((rec_bbox[0] + rec_bbox[2]) / 2, (rec_bbox[1] + rec_bbox[3]) / 2)
            
            distance = ((det_center[0] - rec_center[0]) ** 2 + 
                       (det_center[1] - rec_center[1]) ** 2) ** 0.5
            
            if distance < min_distance:
                min_distance = distance
                best_recog = recog
        
        combined_item = {
            'detection': det,
            'recognition': best_recog,
            'plate_text': best_recog['text'] if best_recog else None,
            'confidence': {
                'detection': det['confidence'],
                'recognition': best_recog['confidence'] if best_recog else 0.0
            }
        }
        
        combined.append(combined_item)
    
    return combined


class Timer:
    def __init__(self, name: str = 'Process'):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.time()
    
    @property
    def elapsed(self) -> float:
        if self.start_time is None:
            return 0.0
        
        if self.end_time is None:
            return time.time() - self.start_time
        
        return self.end_time - self.start_time
    
    @property
    def elapsed_formatted(self) -> str:
        return format_processing_time(self.elapsed)
