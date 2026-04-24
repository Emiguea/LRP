import os
import yaml
import shutil
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass
import numpy as np


@dataclass
class HighResolutionConfig:
    train_size: Tuple[int, int] = (1280, 1280)
    eval_size: Tuple[int, int] = (1280, 1280)
    batch_size: int = 4
    epochs: int = 100
    learning_rate: float = 0.001
    warmup_epochs: int = 5
    patience: int = 20
    weight_decay: float = 0.0005
    mosaic: float = 1.0
    mixup: float = 0.1
    copy_paste: float = 0.3
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic_epochs: int = 80
    close_mosaic: int = 10
    small_object_weights: float = 2.0
    small_object_area_threshold: float = 1000.0


class HighResolutionTrainer:
    PRESET_CONFIGS = {
        'nano_640': {
            'name': 'YOLOv8n 640x640',
            'model': 'yolov8n.pt',
            'train_size': (640, 640),
            'eval_size': (640, 640),
            'batch_size': 16,
            'epochs': 100,
            'description': '轻量级模型，适合快速训练和部署'
        },
        'nano_1280': {
            'name': 'YOLOv8n 1280x1280',
            'model': 'yolov8n.pt',
            'train_size': (1280, 1280),
            'eval_size': (1280, 1280),
            'batch_size': 4,
            'epochs': 100,
            'description': '轻量级高分辨率，小目标检测增强'
        },
        'small_640': {
            'name': 'YOLOv8s 640x640',
            'model': 'yolov8s.pt',
            'train_size': (640, 640),
            'eval_size': (640, 640),
            'batch_size': 8,
            'epochs': 100,
            'description': '小模型，平衡速度和精度'
        },
        'small_1280': {
            'name': 'YOLOv8s 1280x1280',
            'model': 'yolov8s.pt',
            'train_size': (1280, 1280),
            'eval_size': (1280, 1280),
            'batch_size': 2,
            'epochs': 100,
            'description': '小模型高分辨率，精度优先'
        },
        'medium_640': {
            'name': 'YOLOv8m 640x640',
            'model': 'yolov8m.pt',
            'train_size': (640, 640),
            'eval_size': (640, 640),
            'batch_size': 4,
            'epochs': 100,
            'description': '中等模型，精度较高'
        },
        'medium_1280': {
            'name': 'YOLOv8m 1280x1280',
            'model': 'yolov8m.pt',
            'train_size': (1280, 1280),
            'eval_size': (1280, 1280),
            'batch_size': 1,
            'epochs': 100,
            'description': '中等模型高分辨率，高精度'
        },
        'license_plate_nano': {
            'name': '车牌专用 Nano',
            'model': 'yolov8n.pt',
            'train_size': (960, 960),
            'eval_size': (960, 960),
            'batch_size': 8,
            'epochs': 150,
            'mosaic': 1.0,
            'mixup': 0.15,
            'copy_paste': 0.4,
            'close_mosaic': 15,
            'small_object_weights': 3.0,
            'small_object_area_threshold': 800.0,
            'description': '车牌检测专用配置，小目标增强'
        },
        'license_plate_small': {
            'name': '车牌专用 Small',
            'model': 'yolov8s.pt',
            'train_size': (1280, 1280),
            'eval_size': (1280, 1280),
            'batch_size': 4,
            'epochs': 150,
            'mosaic': 1.0,
            'mixup': 0.15,
            'copy_paste': 0.4,
            'close_mosaic': 15,
            'small_object_weights': 3.0,
            'small_object_area_threshold': 800.0,
            'description': '车牌检测专用高精度配置'
        }
    }
    
    def __init__(
        self,
        config: Optional[HighResolutionConfig] = None,
        preset_name: Optional[str] = None,
        work_dir: str = './runs'
    ):
        if preset_name and preset_name in self.PRESET_CONFIGS:
            preset = self.PRESET_CONFIGS[preset_name]
            self.config = self._create_config_from_preset(preset)
        else:
            self.config = config or HighResolutionConfig()
        
        self.work_dir = work_dir
        self.model_name = 'yolov8n.pt'
        self.preset_name = preset_name
    
    def _create_config_from_preset(self, preset: Dict[str, Any]) -> HighResolutionConfig:
        config = HighResolutionConfig()
        
        config.train_size = preset.get('train_size', (640, 640))
        config.eval_size = preset.get('eval_size', (640, 640))
        config.batch_size = preset.get('batch_size', 8)
        config.epochs = preset.get('epochs', 100)
        config.mosaic = preset.get('mosaic', 1.0)
        config.mixup = preset.get('mixup', 0.1)
        config.copy_paste = preset.get('copy_paste', 0.3)
        config.close_mosaic = preset.get('close_mosaic', 10)
        config.small_object_weights = preset.get('small_object_weights', 2.0)
        config.small_object_area_threshold = preset.get('small_object_area_threshold', 1000.0)
        
        self.model_name = preset.get('model', 'yolov8n.pt')
        
        return config
    
    def generate_yaml_config(
        self,
        data_yaml: str,
        output_path: Optional[str] = None
    ) -> str:
        train_config = {
            'task': 'detect',
            'mode': 'train',
            'model': os.path.join('models', self.model_name),
            'data': data_yaml,
            'epochs': self.config.epochs,
            'time': None,
            'patience': self.config.patience,
            'batch': self.config.batch_size,
            'imgsz': self.config.train_size[0],
            'save': True,
            'save_period': -1,
            'cache': False,
            'device': None,
            'workers': 8,
            'project': self.work_dir,
            'name': 'train',
            'exist_ok': False,
            'pretrained': True,
            'optimizer': 'auto',
            'verbose': True,
            'seed': 0,
            'deterministic': True,
            'single_cls': False,
            'rect': False,
            'cos_lr': True,
            'close_mosaic': self.config.close_mosaic,
            'resume': False,
            'amp': True,
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'lr0': self.config.learning_rate,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': self.config.weight_decay,
            'warmup_epochs': self.config.warmup_epochs,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'pose': 12.0,
            'kobj': 1.0,
            'label_smoothing': 0.0,
            'nbs': 64,
            'hsv_h': self.config.hsv_h,
            'hsv_s': self.config.hsv_s,
            'hsv_v': self.config.hsv_v,
            'degrees': self.config.degrees,
            'translate': self.config.translate,
            'scale': self.config.scale,
            'shear': self.config.shear,
            'perspective': self.config.perspective,
            'flipud': self.config.flipud,
            'fliplr': self.config.fliplr,
            'mosaic': self.config.mosaic,
            'mixup': self.config.mixup,
            'copy_paste': self.config.copy_paste,
            'auto_augment': 'randaugment',
            'erasing': 0.4,
            'crop_fraction': 1.0,
            'cfg': None,
            'tracker': 'botsort.yaml',
            'show': False,
            'save_frames': False,
            'save_txt': False,
            'save_conf': False,
            'save_crop': False,
            'show_labels': True,
            'show_conf': True,
            'show_boxes': True,
            'line_width': None,
            'format': 'torchscript',
            'keras': False,
            'optimize': False,
            'int8': False,
            'dynamic': False,
            'simplify': False,
            'opset': None,
            'workspace': 4,
            'nms': False,
            'lr0': self.config.learning_rate,
            'batch': self.config.batch_size
        }
        
        if output_path is None:
            output_path = os.path.join(self.work_dir, 'train_config.yaml')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(train_config, f, default_flow_style=False, allow_unicode=True)
        
        return output_path
    
    def generate_data_yaml(
        self,
        train_path: str,
        val_path: str,
        class_names: List[str] = ['license_plate'],
        output_path: Optional[str] = None,
        test_path: Optional[str] = None
    ) -> str:
        data_config = {
            'path': os.path.dirname(os.path.abspath(train_path)) if os.path.dirname(train_path) else '.',
            'train': train_path,
            'val': val_path,
            'nc': len(class_names),
            'names': {i: name for i, name in enumerate(class_names)}
        }
        
        if test_path:
            data_config['test'] = test_path
        
        if output_path is None:
            output_path = os.path.join(self.work_dir, 'data.yaml')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
        
        return output_path
    
    def get_training_info(self) -> Dict[str, Any]:
        preset_info = {}
        if self.preset_name and self.preset_name in self.PRESET_CONFIGS:
            preset_info = self.PRESET_CONFIGS[self.preset_name]
        
        return {
            'preset_name': self.preset_name,
            'preset_description': preset_info.get('description', 'Custom configuration'),
            'model': self.model_name,
            'train_size': self.config.train_size,
            'eval_size': self.config.eval_size,
            'batch_size': self.config.batch_size,
            'epochs': self.config.epochs,
            'learning_rate': self.config.learning_rate,
            'mosaic': self.config.mosaic,
            'mixup': self.config.mixup,
            'copy_paste': self.config.copy_paste,
            'close_mosaic': self.config.close_mosaic,
            'small_object_weights': self.config.small_object_weights,
            'small_object_area_threshold': self.config.small_object_area_threshold,
            'work_dir': self.work_dir
        }
    
    @classmethod
    def list_presets(cls) -> Dict[str, Dict[str, Any]]:
        return {
            name: {
                'name': preset['name'],
                'description': preset['description'],
                'model': preset['model'],
                'train_size': preset['train_size'],
                'batch_size': preset['batch_size'],
                'epochs': preset['epochs']
            }
            for name, preset in cls.PRESET_CONFIGS.items()
        }
    
    @classmethod
    def get_preset_help(cls, preset_name: str) -> str:
        if preset_name not in cls.PRESET_CONFIGS:
            return f"Preset '{preset_name}' not found. Available presets: {list(cls.PRESET_CONFIGS.keys())}"
        
        preset = cls.PRESET_CONFIGS[preset_name]
        
        help_text = f"""
Preset: {preset['name']}
{'=' * 50}

描述: {preset['description']}

配置详情:
  - 模型: {preset['model']}
  - 训练尺寸: {preset['train_size']}
  - 评估尺寸: {preset['eval_size']}
  - Batch Size: {preset['batch_size']}
  - Epochs: {preset['epochs']}
  - Mosaic: {preset.get('mosaic', 1.0)}
  - MixUp: {preset.get('mixup', 0.1)}
  - CopyPaste: {preset.get('copy_paste', 0.3)}
  - 小目标权重: {preset.get('small_object_weights', 2.0)}
  - 小目标面积阈值: {preset.get('small_object_area_threshold', 1000.0)}
"""
        return help_text


class DatasetStructureGenerator:
    @staticmethod
    def generate_yolo_structure(
        base_dir: str,
        class_names: List[str] = ['license_plate']
    ) -> Dict[str, str]:
        structure = {
            'train_images': os.path.join(base_dir, 'images', 'train'),
            'train_labels': os.path.join(base_dir, 'labels', 'train'),
            'val_images': os.path.join(base_dir, 'images', 'val'),
            'val_labels': os.path.join(base_dir, 'labels', 'val'),
            'test_images': os.path.join(base_dir, 'images', 'test'),
            'test_labels': os.path.join(base_dir, 'labels', 'test'),
            'data_yaml': os.path.join(base_dir, 'data.yaml')
        }
        
        for path in structure.values():
            os.makedirs(path, exist_ok=True)
        
        data_config = {
            'path': base_dir,
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(class_names),
            'names': {i: name for i, name in enumerate(class_names)}
        }
        
        with open(structure['data_yaml'], 'w', encoding='utf-8') as f:
            yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
        
        return structure
    
    @staticmethod
    def convert_to_yolo_format(
        bbox: Tuple[float, float, float, float],
        image_width: int,
        image_height: int,
        class_id: int = 0
    ) -> str:
        x1, y1, x2, y2 = bbox
        
        x_center = (x1 + x2) / 2.0
        y_center = (y1 + y2) / 2.0
        width = x2 - x1
        height = y2 - y1
        
        x_center_norm = x_center / image_width
        y_center_norm = y_center / image_height
        width_norm = width / image_width
        height_norm = height / image_height
        
        return f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n"
    
    @staticmethod
    def create_sample_dataset(
        output_dir: str,
        num_samples: int = 100,
        image_size: Tuple[int, int] = (1280, 1280),
        class_names: List[str] = ['license_plate']
    ) -> Dict[str, Any]:
        import cv2
        
        structure = DatasetStructureGenerator.generate_yolo_structure(
            output_dir,
            class_names
        )
        
        for i in range(num_samples):
            image = np.full((*image_size, 3), dtype=np.uint8)
            image[:, :] = np.random.randint(100, 200, 3, dtype=np.uint8)
            
            x1 = np.random.randint(100, image_size[0] - 300)
            y1 = np.random.randint(100, image_size[1] - 100)
            x2 = x1 + np.random.randint(150, 250)
            y2 = y1 + np.random.randint(50, 80)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), -1)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)
            
            image_path = os.path.join(structure['train_images'], f'sample_{i:06d}.jpg')
            cv2.imwrite(image_path, image)
            
            label_content = DatasetStructureGenerator.convert_to_yolo_format(
                (x1, y1, x2, y2),
                image_size[0],
                image_size[1],
                0
            )
            
            label_path = os.path.join(structure['train_labels'], f'sample_{i:06d}.txt')
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write(label_content)
        
        for i in range(min(20, num_samples // 5)):
            image = np.full((*image_size, 3), dtype=np.uint8)
            image[:, :] = np.random.randint(100, 200, 3, dtype=np.uint8)
            
            x1 = np.random.randint(100, image_size[0] - 300)
            y1 = np.random.randint(100, image_size[1] - 100)
            x2 = x1 + np.random.randint(150, 250)
            y2 = y1 + np.random.randint(50, 80)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), -1)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)
            
            image_path = os.path.join(structure['val_images'], f'val_{i:06d}.jpg')
            cv2.imwrite(image_path, image)
            
            label_content = DatasetStructureGenerator.convert_to_yolo_format(
                (x1, y1, x2, y2),
                image_size[0],
                image_size[1],
                0
            )
            
            label_path = os.path.join(structure['val_labels'], f'val_{i:06d}.txt')
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write(label_content)
        
        return {
            'structure': structure,
            'train_samples': num_samples,
            'val_samples': min(20, num_samples // 5),
            'image_size': image_size,
            'classes': class_names
        }
