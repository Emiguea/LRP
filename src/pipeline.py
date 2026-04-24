import cv2
import numpy as np
import os
import time
from typing import List, Tuple, Optional, Dict, Any, Union
from datetime import datetime

from .detection import YOLODetector
from .recognition import OCRRecognizer
from .processing import ImageProcessor
from .utils import Config, Timer, combine_detection_recognition, generate_unique_filename


class LicensePlatePipeline:
    def __init__(
        self,
        config_path: Optional[str] = None,
        yolo_model_path: Optional[str] = None,
        ocr_language: str = 'ch',
        use_angle_cls: bool = True,
        confidence_threshold: float = 0.5,
        device: str = 'cpu'
    ):
        if config_path and os.path.exists(config_path):
            self.config = Config(config_path)
        else:
            self.config = Config()
        
        if yolo_model_path:
            self.config.update('yolo.model_path', yolo_model_path)
        
        self.image_processor = ImageProcessor()
        
        yolo_config = self.config.get_yolo_config()
        self.detector = YOLODetector(
            model_path=yolo_config.get('model_path'),
            confidence_threshold=confidence_threshold,
            iou_threshold=yolo_config.get('iou_threshold', 0.45),
            device=device
        )
        
        ocr_config = self.config.get_ocr_config()
        self.recognizer = OCRRecognizer(
            language=ocr_language,
            use_angle_cls=use_angle_cls,
            show_log=ocr_config.get('show_log', False),
            det_model_dir=ocr_config.get('det_model_dir'),
            rec_model_dir=ocr_config.get('rec_model_dir'),
            cls_model_dir=ocr_config.get('cls_model_dir')
        )
        
        self.output_config = self.config.get_output_config()
    
    def process_image(
        self,
        image: np.ndarray,
        save_output: bool = False,
        return_visualization: bool = True,
        enable_deskew: bool = True,
        deskew_output_size: Tuple[int, int] = (200, 60)
    ) -> Dict[str, Any]:
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")
        
        overall_timer = Timer('Overall')
        overall_timer.__enter__()
        
        detection_timer = Timer('Detection')
        detection_timer.__enter__()
        
        detections = self.detector.detect(image)
        
        detection_timer.__exit__()
        
        recognition_timer = Timer('Recognition')
        recognition_timer.__enter__()
        
        all_recognizations = []
        recognized_plates = []
        deskew_info_list = []
        
        for detection in detections:
            plate_crop = detection['crop']
            
            if plate_crop is not None and plate_crop.size > 0:
                deskew_info = {}
                processed_plate = plate_crop
                
                if enable_deskew:
                    try:
                        corrected_plate, correction_info = self.image_processor.deskew_and_correct(
                            plate_crop,
                            enhance=self.config.get('image.enhance', True),
                            output_size=deskew_output_size
                        )
                        
                        if corrected_plate.size > 0:
                            processed_plate = corrected_plate
                            deskew_info = correction_info
                            deskew_info['original_crop_shape'] = plate_crop.shape
                            deskew_info['corrected_crop_shape'] = corrected_plate.shape
                        else:
                            deskew_info['error'] = 'Corrected plate is empty'
                            processed_plate = self.image_processor.preprocess_license_plate(
                                plate_crop,
                                enhance=self.config.get('image.enhance', True)
                            )
                    except Exception as e:
                        deskew_info['error'] = str(e)
                        processed_plate = self.image_processor.preprocess_license_plate(
                            plate_crop,
                            enhance=self.config.get('image.enhance', True)
                        )
                else:
                    processed_plate = self.image_processor.preprocess_license_plate(
                        plate_crop,
                        enhance=self.config.get('image.enhance', True)
                    )
                    deskew_info['enabled'] = False
                
                deskew_info_list.append(deskew_info)
                
                recognitions = self.recognizer.recognize(processed_plate)
                
                for recog in recognitions:
                    recog_bbox = recog['bbox']
                    det_bbox = detection['bbox']
                    
                    adjusted_bbox = (
                        det_bbox[0] + recog_bbox[0],
                        det_bbox[1] + recog_bbox[1],
                        det_bbox[0] + recog_bbox[2],
                        det_bbox[1] + recog_bbox[3]
                    )
                    
                    adjusted_recog = recog.copy()
                    adjusted_recog['bbox'] = adjusted_bbox
                    adjusted_recog['original_crop_bbox'] = recog_bbox
                    adjusted_recog['plate_index'] = len(recognized_plates)
                    adjusted_recog['deskew_info'] = deskew_info
                    
                    all_recognizations.append(adjusted_recog)
                    
                    recognized_plates.append({
                        'plate_text': recog['text'],
                        'confidence': {
                            'detection': detection['confidence'],
                            'recognition': recog['confidence']
                        },
                        'detection_bbox': detection['bbox'],
                        'recognition_bbox': adjusted_bbox,
                        'plate_crop': plate_crop,
                        'corrected_plate': processed_plate if enable_deskew else plate_crop,
                        'deskew_info': deskew_info
                    })
        
        recognition_timer.__exit__()
        overall_timer.__exit__()
        
        visualization = None
        if return_visualization:
            visualization = self.image_processor.visualize_full_result(
                image, detections, all_recognizations
            )
        
        output_dir = self.output_config.get('output_dir', 'outputs')
        if save_output and output_dir:
            timestamp = generate_unique_filename()
            
            if visualization is not None:
                viz_path = os.path.join(output_dir, 'visualizations', f'viz_{timestamp}')
                self.image_processor.save_image(viz_path, visualization)
            
            for i, detection in enumerate(detections):
                plate_crop = detection['crop']
                if plate_crop is not None:
                    crop_path = os.path.join(
                        output_dir, 'crops', 
                        f'plate_{i}_{detection["confidence"]:.2f}_{timestamp}'
                    )
                    self.image_processor.save_image(crop_path, plate_crop)
                    
                    if i < len(recognized_plates):
                        corrected_plate = recognized_plates[i].get('corrected_plate')
                        if corrected_plate is not None:
                            corrected_path = os.path.join(
                                output_dir, 'corrected', 
                                f'corrected_{i}_{timestamp}'
                            )
                            self.image_processor.save_image(corrected_path, corrected_plate)
        
        result = {
            'success': True,
            'num_plates_detected': len(detections),
            'num_plates_recognized': len(recognized_plates),
            'detections': detections,
            'recognitions': all_recognizations,
            'plates': recognized_plates,
            'deskew_info': deskew_info_list,
            'enable_deskew': enable_deskew,
            'visualization': visualization,
            'processing_time': {
                'total': overall_timer.elapsed,
                'total_formatted': overall_timer.elapsed_formatted,
                'detection': detection_timer.elapsed,
                'detection_formatted': detection_timer.elapsed_formatted,
                'recognition': recognition_timer.elapsed,
                'recognition_formatted': recognition_timer.elapsed_formatted
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def process_image_from_file(
        self,
        image_path: str,
        save_output: bool = False,
        return_visualization: bool = True,
        enable_deskew: bool = True,
        deskew_output_size: Tuple[int, int] = (200, 60)
    ) -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = self.image_processor.load_image(image_path)
        
        result = self.process_image(
            image,
            save_output=save_output,
            return_visualization=return_visualization,
            enable_deskew=enable_deskew,
            deskew_output_size=deskew_output_size
        )
        
        result['image_path'] = image_path
        
        return result
    
    def process_video_frame(
        self,
        frame: np.ndarray,
        resize_width: Optional[int] = None,
        enable_deskew: bool = True
    ) -> Dict[str, Any]:
        if resize_width:
            frame = self.image_processor.resize(frame, width=resize_width)
        
        return self.process_image(
            frame,
            save_output=False,
            return_visualization=True,
            enable_deskew=enable_deskew
        )
    
    def update_detection_parameters(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ):
        self.detector.update_parameters(
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold
        )
        
        if confidence_threshold is not None:
            self.config.update('yolo.confidence_threshold', confidence_threshold)
        if iou_threshold is not None:
            self.config.update('yolo.iou_threshold', iou_threshold)
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        return {
            'detector': self.detector.get_model_info(),
            'recognizer': self.recognizer.get_recognizer_info(),
            'config': self.config.full_config
        }
    
    @staticmethod
    def extract_plate_texts(result: Dict[str, Any]) -> List[str]:
        if not result or 'plates' not in result:
            return []
        
        return [plate['plate_text'] for plate in result['plates']]
    
    @staticmethod
    def format_result_summary(result: Dict[str, Any]) -> str:
        if not result.get('success', False):
            return "Processing failed"
        
        lines = []
        lines.append("=" * 50)
        lines.append("车牌识别结果摘要")
        lines.append("=" * 50)
        lines.append(f"检测到的车牌数量: {result['num_plates_detected']}")
        lines.append(f"识别成功的车牌数量: {result['num_plates_recognized']}")
        lines.append(f"总处理时间: {result['processing_time']['total_formatted']}")
        lines.append("-" * 50)
        
        for i, plate in enumerate(result['plates'], 1):
            lines.append(f"\n车牌 {i}:")
            lines.append(f"  识别结果: {plate['plate_text']}")
            lines.append(f"  检测置信度: {plate['confidence']['detection']:.2%}")
            lines.append(f"  识别置信度: {plate['confidence']['recognition']:.2%}")
        
        lines.append("\n" + "=" * 50)
        
        return '\n'.join(lines)
