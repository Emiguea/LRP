import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import os

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False


class OCRRecognizer:
    def __init__(
        self,
        language: str = 'ch',
        use_angle_cls: bool = True,
        show_log: bool = False,
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        cls_model_dir: Optional[str] = None
    ):
        if not PADDLEOCR_AVAILABLE:
            raise ImportError(
                "PaddleOCR is not installed. "
                "Please install it with: pip install paddleocr paddlepaddle"
            )
        
        self.language = language
        self.use_angle_cls = use_angle_cls
        self.show_log = show_log
        
        self.ocr = self._initialize_ocr(
            det_model_dir, rec_model_dir, cls_model_dir
        )
    
    def _initialize_ocr(
        self,
        det_model_dir: Optional[str],
        rec_model_dir: Optional[str],
        cls_model_dir: Optional[str]
    ) -> PaddleOCR:
        ocr_kwargs = {
            'lang': self.language,
            'use_angle_cls': self.use_angle_cls
        }
        
        if det_model_dir:
            ocr_kwargs['det_model_dir'] = det_model_dir
        if rec_model_dir:
            ocr_kwargs['rec_model_dir'] = rec_model_dir
        if cls_model_dir:
            ocr_kwargs['cls_model_dir'] = cls_model_dir
        
        try:
            ocr_kwargs['show_log'] = self.show_log
            return PaddleOCR(**ocr_kwargs)
        except (TypeError, ValueError) as e:
            if 'show_log' in str(e) or '未知参数' in str(e):
                del ocr_kwargs['show_log']
                return PaddleOCR(**ocr_kwargs)
            else:
                raise e
    
    def recognize(
        self,
        image: np.ndarray,
        return_detailed: bool = False
    ) -> List[Dict[str, Any]]:
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")
        
        results = self.ocr.ocr(image, cls=self.use_angle_cls)
        
        recognitions = []
        
        if results is None or len(results) == 0:
            return recognitions
        
        for line in results:
            if line is None:
                continue
            
            for word_info in line:
                if word_info is None:
                    continue
                
                box = word_info[0]
                text_info = word_info[1]
                
                if text_info is None:
                    continue
                
                text, confidence = text_info
                
                box_points = np.array(box, dtype=np.int32)
                x1, y1 = box_points[0]
                x2, y2 = box_points[2]
                
                recognition = {
                    'text': text,
                    'confidence': float(confidence),
                    'bbox_points': box_points.tolist(),
                    'bbox': (int(x1), int(y1), int(x2), int(y2))
                }
                
                if return_detailed:
                    recognition['raw_box'] = box
                
                recognitions.append(recognition)
        
        return recognitions
    
    def recognize_from_file(
        self,
        image_path: str,
        return_detailed: bool = False
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image from {image_path}")
        
        recognitions = self.recognize(image, return_detailed)
        return image, recognitions
    
    def recognize_text_only(
        self,
        image: np.ndarray
    ) -> str:
        recognitions = self.recognize(image)
        if not recognitions:
            return ""
        
        texts = [r['text'] for r in recognitions]
        return ' '.join(texts)
    
    def get_recognizer_info(self) -> Dict[str, Any]:
        return {
            'language': self.language,
            'use_angle_cls': self.use_angle_cls,
            'show_log': self.show_log,
            'model_version': 'PP-OCRv4'
        }
    
    @staticmethod
    def is_license_plate_format(text: str) -> bool:
        if not text:
            return False
        
        text = text.strip().replace(' ', '')
        
        if len(text) < 7 or len(text) > 8:
            return False
        
        return True
    
    @staticmethod
    def clean_license_plate(text: str) -> str:
        text = text.strip().upper()
        
        replacements = {
            '0': 'O', 'O': '0',
            '1': 'I', 'I': '1',
            '2': 'Z', 'Z': '2',
            '5': 'S', 'S': '5',
            '8': 'B', 'B': '8'
        }
        
        if len(text) >= 1:
            first_char = text[0]
            if first_char in replacements:
                pass
        
        text = text.replace(' ', '').replace('-', '').replace('.', '')
        
        return text
