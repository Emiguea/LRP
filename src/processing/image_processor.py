import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Union
import os


class ImageProcessor:
    def __init__(self):
        pass
    
    @staticmethod
    def load_image(image_path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = cv2.imread(image_path, flags)
        if image is None:
            raise ValueError(f"Failed to read image from: {image_path}")
        
        return image
    
    @staticmethod
    def save_image(image_path: str, image: np.ndarray) -> bool:
        if image is None or image.size == 0:
            raise ValueError("Invalid image to save")
        
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        return cv2.imwrite(image_path, image)
    
    @staticmethod
    def resize(
        image: np.ndarray,
        width: Optional[int] = None,
        height: Optional[int] = None,
        interpolation: int = cv2.INTER_AREA
    ) -> np.ndarray:
        if image is None:
            raise ValueError("Invalid input image")
        
        (h, w) = image.shape[:2]
        
        if width is None and height is None:
            return image
        
        if width is None:
            r = height / float(h)
            dim = (int(w * r), height)
        elif height is None:
            r = width / float(w)
            dim = (width, int(h * r))
        else:
            dim = (width, height)
        
        resized = cv2.resize(image, dim, interpolation=interpolation)
        return resized
    
    @staticmethod
    def convert_color(image: np.ndarray, code: str) -> np.ndarray:
        color_codes = {
            'BGR2GRAY': cv2.COLOR_BGR2GRAY,
            'BGR2RGB': cv2.COLOR_BGR2RGB,
            'RGB2GRAY': cv2.COLOR_RGB2GRAY,
            'RGB2BGR': cv2.COLOR_RGB2BGR,
            'BGR2HSV': cv2.COLOR_BGR2HSV,
            'HSV2BGR': cv2.COLOR_HSV2BGR
        }
        
        if code not in color_codes:
            raise ValueError(f"Unsupported color conversion code: {code}")
        
        return cv2.cvtColor(image, color_codes[code])
    
    @staticmethod
    def grayscale(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return ImageProcessor.convert_color(image, 'BGR2GRAY')
        return image
    
    @staticmethod
    def gaussian_blur(
        image: np.ndarray,
        kernel_size: Tuple[int, int] = (5, 5),
        sigma_x: float = 0
    ) -> np.ndarray:
        return cv2.GaussianBlur(image, kernel_size, sigma_x)
    
    @staticmethod
    def bilateral_filter(
        image: np.ndarray,
        d: int = 9,
        sigma_color: float = 75,
        sigma_space: float = 75
    ) -> np.ndarray:
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    @staticmethod
    def histogram_equalization(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = ImageProcessor.grayscale(image)
            return cv2.equalizeHist(gray)
        return cv2.equalizeHist(image)
    
    @staticmethod
    def adaptive_threshold(
        image: np.ndarray,
        max_value: int = 255,
        adaptive_method: str = 'GAUSSIAN',
        threshold_type: str = 'BINARY',
        block_size: int = 11,
        c: float = 2
    ) -> np.ndarray:
        gray = ImageProcessor.grayscale(image)
        
        methods = {
            'GAUSSIAN': cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            'MEAN': cv2.ADAPTIVE_THRESH_MEAN_C
        }
        
        types = {
            'BINARY': cv2.THRESH_BINARY,
            'BINARY_INV': cv2.THRESH_BINARY_INV
        }
        
        method = methods.get(adaptive_method, cv2.ADAPTIVE_THRESH_GAUSSIAN_C)
        thresh_type = types.get(threshold_type, cv2.THRESH_BINARY)
        
        return cv2.adaptiveThreshold(
            gray, max_value, method, thresh_type, block_size, c
        )
    
    @staticmethod
    def sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
        kernel = np.array([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ], dtype=np.float32)
        
        sharpened = cv2.filter2D(image, -1, kernel * strength)
        return sharpened
    
    @staticmethod
    def rotate(image: np.ndarray, angle: float, center: Optional[Tuple[int, int]] = None) -> np.ndarray:
        (h, w) = image.shape[:2]
        
        if center is None:
            center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h))
        return rotated
    
    @staticmethod
    def crop(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return image[y1:y2, x1:x2].copy()
    
    @staticmethod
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
    
    @staticmethod
    def draw_landmarks(
        image: np.ndarray,
        points: List[Tuple[int, int]],
        color: Tuple[int, int, int] = (0, 0, 255),
        radius: int = 3
    ) -> np.ndarray:
        output = image.copy()
        
        for point in points:
            cv2.circle(output, point, radius, color, -1)
        
        return output
    
    @staticmethod
    def put_text(
        image: np.ndarray,
        text: str,
        position: Tuple[int, int],
        font_scale: float = 0.8,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        output = image.copy()
        
        cv2.putText(
            output,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness
        )
        
        return output
    
    @staticmethod
    def to_rgb(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    @staticmethod
    def to_bgr(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image
    
    def preprocess_license_plate(
        self,
        image: np.ndarray,
        enhance: bool = True
    ) -> np.ndarray:
        processed = image.copy()
        
        if enhance:
            processed = self.bilateral_filter(processed)
            processed = self.sharpen(processed, strength=0.8)
        
        return processed
    
    def visualize_detection(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        draw_crops: bool = False
    ) -> np.ndarray:
        output = image.copy()
        
        for i, detection in enumerate(detections):
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            label = f'Plate: {confidence:.2f}'
            
            output = self.draw_bounding_box(
                output,
                bbox,
                label=label,
                color=(0, 255, 0),
                thickness=2
            )
        
        return output
    
    def visualize_recognition(
        self,
        image: np.ndarray,
        recognitions: List[Dict[str, Any]]
    ) -> np.ndarray:
        output = image.copy()
        
        for recognition in recognitions:
            bbox = recognition['bbox']
            text = recognition['text']
            confidence = recognition['confidence']
            
            label = f'{text} ({confidence:.2f})'
            
            output = self.draw_bounding_box(
                output,
                bbox,
                label=label,
                color=(255, 0, 0),
                thickness=2
            )
        
        return output
    
    def visualize_full_result(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        recognitions: List[Dict[str, Any]]
    ) -> np.ndarray:
        output = image.copy()
        
        output = self.visualize_detection(output, detections)
        output = self.visualize_recognition(output, recognitions)
        
        return output
