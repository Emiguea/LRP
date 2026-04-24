import os
import sys
import yaml
import shutil
from typing import Dict, Any, Optional, Tuple, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


@dataclass
class TrainingConfig:
    model_name: str = 'yolov8n.pt'
    epochs: int = 100
    batch_size: int = 16
    imgsz: int = 640
    patience: int = 20
    device: str = ''
    workers: int = 8
    project: str = 'runs/train'
    name: str = 'license_plate'
    exist_ok: bool = False
    pretrained: bool = True
    optimizer: str = 'auto'
    verbose: bool = True
    seed: int = 0
    deterministic: bool = True
    single_cls: bool = False
    rect: bool = False
    cos_lr: bool = True
    close_mosaic: int = 10
    resume: bool = False
    amp: bool = True
    fraction: float = 1.0
    profile: bool = False
    freeze: Optional[List[int]] = None
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: int = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5
    label_smoothing: float = 0.0
    nbs: int = 64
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
    mosaic: float = 1.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    auto_augment: str = 'randaugment'
    erasing: float = 0.4
    crop_fraction: float = 1.0
    small_object_boost: bool = True
    small_object_area_threshold: float = 1000.0
    small_object_weight: float = 2.0


PRESET_CONFIGS = {
    'nano_640': TrainingConfig(
        model_name='yolov8n.pt',
        epochs=100,
        batch_size=16,
        imgsz=640,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.3,
        small_object_boost=True,
        small_object_weight=2.0
    ),
    'nano_1280': TrainingConfig(
        model_name='yolov8n.pt',
        epochs=100,
        batch_size=4,
        imgsz=1280,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.4,
        small_object_boost=True,
        small_object_weight=3.0,
        small_object_area_threshold=800.0
    ),
    'small_640': TrainingConfig(
        model_name='yolov8s.pt',
        epochs=100,
        batch_size=8,
        imgsz=640,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.3,
        small_object_boost=True
    ),
    'small_1280': TrainingConfig(
        model_name='yolov8s.pt',
        epochs=100,
        batch_size=2,
        imgsz=1280,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.4,
        small_object_boost=True,
        small_object_weight=3.0
    ),
    'license_plate_fast': TrainingConfig(
        model_name='yolov8n.pt',
        epochs=50,
        batch_size=16,
        imgsz=640,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        small_object_boost=True
    ),
    'license_plate_standard': TrainingConfig(
        model_name='yolov8n.pt',
        epochs=100,
        batch_size=8,
        imgsz=960,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.3,
        small_object_boost=True,
        small_object_weight=2.5
    ),
    'license_plate_high_precision': TrainingConfig(
        model_name='yolov8s.pt',
        epochs=150,
        batch_size=4,
        imgsz=1280,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.4,
        close_mosaic=15,
        patience=30,
        small_object_boost=True,
        small_object_weight=3.0,
        small_object_area_threshold=600.0
    )
}


class LicensePlateTrainer:
    def __init__(
        self,
        config: Optional[TrainingConfig] = None,
        preset_name: Optional[str] = None,
        data_yaml: Optional[str] = None
    ):
        if preset_name and preset_name in PRESET_CONFIGS:
            self.config = PRESET_CONFIGS[preset_name]
            self.preset_name = preset_name
        else:
            self.config = config or TrainingConfig()
            self.preset_name = 'custom'
        
        self.data_yaml = data_yaml
        self.training_results: Dict[str, Any] = {}
        self.model = None
    
    def load_ultralytics(self):
        try:
            from ultralytics import YOLO
            return YOLO
        except ImportError as e:
            raise ImportError(
                "ultralytics 未安装。请运行: pip install ultralytics"
            ) from e
    
    def train(
        self,
        data_yaml: Optional[str] = None,
        model_path: Optional[str] = None,
        callbacks: Optional[Dict[str, Callable]] = None
    ) -> Dict[str, Any]:
        YOLO = self.load_ultralytics()
        
        data_path = data_yaml or self.data_yaml
        if not data_path:
            raise ValueError("必须提供 data_yaml 路径")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"data.yaml 不存在: {data_path}")
        
        model_file = model_path or self.config.model_name
        if not os.path.isabs(model_file):
            model_file = os.path.join('models', model_file)
        
        print(f"{'=' * 60}")
        print(f"车牌检测模型训练")
        print(f"{'=' * 60}")
        print(f"预设配置: {self.preset_name}")
        print(f"模型: {model_file}")
        print(f"数据配置: {data_path}")
        print(f"训练尺寸: {self.config.imgsz}x{self.config.imgsz}")
        print(f"Batch Size: {self.config.batch_size}")
        print(f"Epochs: {self.config.epochs}")
        print(f"小目标增强: {'启用' if self.config.small_object_boost else '禁用'}")
        if self.config.small_object_boost:
            print(f"  - 面积阈值: {self.config.small_object_area_threshold}")
            print(f"  - 权重: {self.config.small_object_weight}")
        print(f"{'=' * 60}")
        
        self.model = YOLO(model_file)
        
        train_args = self._get_train_args()
        train_args['data'] = data_path
        
        start_time = datetime.now()
        
        try:
            results = self.model.train(**train_args)
            
            end_time = datetime.now()
            training_duration = (end_time - start_time).total_seconds()
            
            self.training_results = {
                'success': True,
                'start_time': start_time.isoformat(),
                'end_time': end_time.isoformat(),
                'duration_seconds': training_duration,
                'config': self._config_to_dict(),
                'data_yaml': data_path,
                'model_path': model_file
            }
            
            print(f"\n{'=' * 60}")
            print("训练完成!")
            print(f"训练时长: {training_duration / 60:.2f} 分钟")
            print(f"{'=' * 60}")
            
            return self.training_results
            
        except Exception as e:
            end_time = datetime.now()
            self.training_results = {
                'success': False,
                'start_time': start_time.isoformat(),
                'end_time': end_time.isoformat(),
                'error': str(e),
                'config': self._config_to_dict()
            }
            raise
    
    def _get_train_args(self) -> Dict[str, Any]:
        args = {
            'epochs': self.config.epochs,
            'batch': self.config.batch_size,
            'imgsz': self.config.imgsz,
            'patience': self.config.patience,
            'device': self.config.device if self.config.device else None,
            'workers': self.config.workers,
            'project': self.config.project,
            'name': self.config.name,
            'exist_ok': self.config.exist_ok,
            'pretrained': self.config.pretrained,
            'optimizer': self.config.optimizer,
            'verbose': self.config.verbose,
            'seed': self.config.seed,
            'deterministic': self.config.deterministic,
            'single_cls': self.config.single_cls,
            'rect': self.config.rect,
            'cos_lr': self.config.cos_lr,
            'close_mosaic': self.config.close_mosaic,
            'resume': self.config.resume,
            'amp': self.config.amp,
            'fraction': self.config.fraction,
            'profile': self.config.profile,
            'freeze': self.config.freeze,
            'lr0': self.config.lr0,
            'lrf': self.config.lrf,
            'momentum': self.config.momentum,
            'weight_decay': self.config.weight_decay,
            'warmup_epochs': self.config.warmup_epochs,
            'warmup_momentum': self.config.warmup_momentum,
            'warmup_bias_lr': self.config.warmup_bias_lr,
            'box': self.config.box,
            'cls': self.config.cls,
            'dfl': self.config.dfl,
            'label_smoothing': self.config.label_smoothing,
            'nbs': self.config.nbs,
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
            'auto_augment': self.config.auto_augment,
            'erasing': self.config.erasing,
            'crop_fraction': self.config.crop_fraction,
        }
        
        return {k: v for k, v in args.items() if v is not None}
    
    def _config_to_dict(self) -> Dict[str, Any]:
        return {
            'preset_name': self.preset_name,
            'model_name': self.config.model_name,
            'epochs': self.config.epochs,
            'batch_size': self.config.batch_size,
            'imgsz': self.config.imgsz,
            'patience': self.config.patience,
            'mosaic': self.config.mosaic,
            'mixup': self.config.mixup,
            'copy_paste': self.config.copy_paste,
            'small_object_boost': self.config.small_object_boost,
            'small_object_area_threshold': self.config.small_object_area_threshold,
            'small_object_weight': self.config.small_object_weight,
            'lr0': self.config.lr0,
            'weight_decay': self.config.weight_decay
        }
    
    def validate(
        self,
        model_path: Optional[str] = None,
        data_yaml: Optional[str] = None,
        split: str = 'val'
    ) -> Dict[str, Any]:
        YOLO = self.load_ultralytics()
        
        if model_path:
            model = YOLO(model_path)
        elif self.model:
            model = self.model
        else:
            raise ValueError("需要提供模型路径或已训练的模型")
        
        data_path = data_yaml or self.data_yaml
        if not data_path:
            raise ValueError("必须提供 data_yaml 路径")
        
        results = model.val(
            data=data_path,
            split=split,
            imgsz=self.config.imgsz,
            batch=self.config.batch_size,
            device=self.config.device if self.config.device else None
        )
        
        return {
            'metrics': results.results_dict,
            'speed': results.speed,
            'save_dir': str(results.save_dir) if results.save_dir else None
        }
    
    def export(
        self,
        model_path: Optional[str] = None,
        format: str = 'onnx',
        output_path: Optional[str] = None
    ) -> str:
        YOLO = self.load_ultralytics()
        
        if model_path:
            model = YOLO(model_path)
        elif self.model:
            model = self.model
        else:
            raise ValueError("需要提供模型路径或已训练的模型")
        
        exported_path = model.export(format=format)
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            shutil.copy2(exported_path, output_path)
            return output_path
        
        return exported_path
    
    @staticmethod
    def list_presets() -> Dict[str, Dict[str, Any]]:
        presets = {}
        for name, config in PRESET_CONFIGS.items():
            presets[name] = {
                'model': config.model_name,
                'imgsz': config.imgsz,
                'batch_size': config.batch_size,
                'epochs': config.epochs,
                'mosaic': config.mosaic,
                'mixup': config.mixup,
                'copy_paste': config.copy_paste,
                'small_object_boost': config.small_object_boost
            }
        return presets
    
    @staticmethod
    def get_preset_info(preset_name: str) -> Optional[Dict[str, Any]]:
        if preset_name not in PRESET_CONFIGS:
            return None
        
        config = PRESET_CONFIGS[preset_name]
        
        descriptions = {
            'nano_640': '轻量级模型，快速训练，适合640x640分辨率',
            'nano_1280': '轻量级高分辨率模型，适合小目标检测',
            'small_640': '小型模型，平衡速度和精度',
            'small_1280': '小型高分辨率模型，精度优先',
            'license_plate_fast': '快速训练配置，适合快速迭代',
            'license_plate_standard': '标准车牌检测配置',
            'license_plate_high_precision': '高精度车牌检测配置，适合生产环境'
        }
        
        return {
            'name': preset_name,
            'description': descriptions.get(preset_name, '自定义配置'),
            'config': {
                'model': config.model_name,
                'imgsz': config.imgsz,
                'batch_size': config.batch_size,
                'epochs': config.epochs,
                'mosaic': config.mosaic,
                'mixup': config.mixup,
                'copy_paste': config.copy_paste,
                'close_mosaic': config.close_mosaic,
                'patience': config.patience,
                'small_object_boost': config.small_object_boost,
                'small_object_area_threshold': config.small_object_area_threshold,
                'small_object_weight': config.small_object_weight
            }
        }


def run_training(
    data_yaml: str,
    preset_name: str = 'license_plate_standard',
    model_path: Optional[str] = None,
    output_dir: str = 'runs/train',
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    imgsz: Optional[int] = None
) -> Dict[str, Any]:
    if preset_name not in PRESET_CONFIGS:
        raise ValueError(f"预设配置 '{preset_name}' 不存在。可用配置: {list(PRESET_CONFIGS.keys())}")
    
    config = PRESET_CONFIGS[preset_name]
    
    if epochs:
        config.epochs = epochs
    if batch_size:
        config.batch_size = batch_size
    if imgsz:
        config.imgsz = imgsz
    
    config.project = output_dir
    
    trainer = LicensePlateTrainer(config=config, preset_name=preset_name, data_yaml=data_yaml)
    
    results = trainer.train(model_path=model_path)
    
    return results


def create_data_yaml(
    train_path: str,
    val_path: str,
    class_names: List[str] = ['license_plate'],
    output_path: str = 'data.yaml',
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
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"数据配置文件已创建: {output_path}")
    print(f"训练集: {train_path}")
    print(f"验证集: {val_path}")
    print(f"类别数量: {len(class_names)}")
    print(f"类别: {class_names}")
    
    return output_path


def get_training_help() -> str:
    help_text = """
车牌检测模型训练使用说明
========================

可用预设配置:
---------------
1. nano_640
   - 模型: yolov8n.pt
   - 分辨率: 640x640
   - Batch Size: 16
   - 适用: 快速训练和部署

2. nano_1280
   - 模型: yolov8n.pt
   - 分辨率: 1280x1280
   - Batch Size: 4
   - 适用: 小目标检测增强

3. small_640
   - 模型: yolov8s.pt
   - 分辨率: 640x640
   - Batch Size: 8
   - 适用: 平衡速度和精度

4. small_1280
   - 模型: yolov8s.pt
   - 分辨率: 1280x1280
   - Batch Size: 2
   - 适用: 精度优先

5. license_plate_fast
   - 模型: yolov8n.pt
   - 分辨率: 640x640
   - Epochs: 50
   - 适用: 快速迭代

6. license_plate_standard (推荐)
   - 模型: yolov8n.pt
   - 分辨率: 960x960
   - Epochs: 100
   - 适用: 标准车牌检测

7. license_plate_high_precision
   - 模型: yolov8s.pt
   - 分辨率: 1280x1280
   - Epochs: 150
   - 适用: 高精度生产环境

数据增强策略:
-------------
- Mosaic: 4图拼接，提升小目标检测
- MixUp: 图像混合，增强鲁棒性
- CopyPaste: 目标复制粘贴，增加小目标样本
- 小目标增强: 自动检测小目标并增加权重

使用示例:
---------
from src.training import LicensePlateTrainer, create_data_yaml, run_training

# 1. 创建数据配置
data_yaml = create_data_yaml(
    train_path='datasets/images/train',
    val_path='datasets/images/val',
    class_names=['license_plate'],
    output_path='data.yaml'
)

# 2. 使用预设配置训练
results = run_training(
    data_yaml='data.yaml',
    preset_name='license_plate_high_precision',
    output_dir='runs/train'
)

# 3. 或自定义配置
trainer = LicensePlateTrainer(preset_name='nano_1280')
results = trainer.train(data_yaml='data.yaml')

# 4. 验证模型
metrics = trainer.validate(split='val')

# 5. 导出模型
onnx_path = trainer.export(format='onnx')
"""
    return help_text
