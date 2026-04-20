import os
import yaml
import copy
from typing import Dict, Any, Optional


class Config:
    _default_config = {
        'yolo': {
            'model_path': 'models/yolov8n.pt',
            'confidence_threshold': 0.5,
            'iou_threshold': 0.45,
            'device': 'cpu'
        },
        'ocr': {
            'language': 'ch',
            'use_angle_cls': True,
            'show_log': False,
            'det_model_dir': None,
            'rec_model_dir': None,
            'cls_model_dir': None
        },
        'image': {
            'resize_width': 640,
            'resize_height': None,
            'interpolation': 'INTER_AREA',
            'enhance': True
        },
        'output': {
            'save_crops': True,
            'save_visualization': True,
            'output_dir': 'outputs'
        },
        'streamlit': {
            'page_title': '车牌识别系统',
            'page_icon': '🚗',
            'layout': 'wide',
            'initial_sidebar_state': 'expanded'
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = copy.deepcopy(self._default_config)
        
        if config_path and os.path.exists(config_path):
            self._load_from_file(config_path)
        
        self._create_output_dirs()
    
    def _load_from_file(self, config_path: str) -> None:
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                file_config = yaml.safe_load(f)
                if file_config:
                    self._deep_update(self.config, file_config)
        except Exception as e:
            raise RuntimeError(f"Failed to load config from {config_path}: {e}")
    
    def _deep_update(self, base: Dict, update: Dict) -> None:
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value
    
    def _create_output_dirs(self) -> None:
        output_dir = self.config.get('output', {}).get('output_dir', 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        crops_dir = os.path.join(output_dir, 'crops')
        viz_dir = os.path.join(output_dir, 'visualizations')
        
        os.makedirs(crops_dir, exist_ok=True)
        os.makedirs(viz_dir, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_yolo_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config.get('yolo', {}))
    
    def get_ocr_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config.get('ocr', {}))
    
    def get_image_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config.get('image', {}))
    
    def get_output_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config.get('output', {}))
    
    def get_streamlit_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config.get('streamlit', {}))
    
    def update(self, key: str, value: Any) -> None:
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, config_path: str) -> None:
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            raise RuntimeError(f"Failed to save config to {config_path}: {e}")
    
    @property
    def full_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config)
