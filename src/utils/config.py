import os
import yaml
import copy
import re
from typing import Dict, Any, Optional, Tuple, List, Union, Callable
from dataclasses import dataclass, field


@dataclass
class ConfigSchema:
    config_type: type
    required: bool = True
    default_value: Any = None
    validator: Optional[Callable[[Any], Tuple[bool, str]]] = None
    allowed_values: Optional[List[Any]] = None
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    description: str = ""


class SafeConfigValidator:
    ALLOWED_CONFIG_KEYS = {
        'yolo', 'ocr', 'image', 'output', 'streamlit'
    }
    
    YOLO_SCHEMA = {
        'model_path': ConfigSchema(
            config_type=str,
            required=False,
            default_value='models/yolov8n.pt',
            description="YOLO模型路径"
        ),
        'confidence_threshold': ConfigSchema(
            config_type=float,
            required=False,
            default_value=0.5,
            min_value=0.0,
            max_value=1.0,
            description="置信度阈值 (0.0-1.0)"
        ),
        'iou_threshold': ConfigSchema(
            config_type=float,
            required=False,
            default_value=0.45,
            min_value=0.0,
            max_value=1.0,
            description="IOU阈值 (0.0-1.0)"
        ),
        'device': ConfigSchema(
            config_type=str,
            required=False,
            default_value='cpu',
            allowed_values=['cpu', 'cuda', 'cuda:0', 'cuda:1', 'mps'],
            description="计算设备"
        )
    }
    
    OCR_SCHEMA = {
        'language': ConfigSchema(
            config_type=str,
            required=False,
            default_value='ch',
            allowed_values=['ch', 'en', 'chinese_cht', 'korean', 'japanese'],
            description="OCR语言"
        ),
        'use_angle_cls': ConfigSchema(
            config_type=bool,
            required=False,
            default_value=True,
            description="是否使用角度分类"
        ),
        'show_log': ConfigSchema(
            config_type=bool,
            required=False,
            default_value=False,
            description="是否显示日志"
        ),
        'det_model_dir': ConfigSchema(
            config_type=(str, type(None)),
            required=False,
            default_value=None,
            description="检测模型目录"
        ),
        'rec_model_dir': ConfigSchema(
            config_type=(str, type(None)),
            required=False,
            default_value=None,
            description="识别模型目录"
        ),
        'cls_model_dir': ConfigSchema(
            config_type=(str, type(None)),
            required=False,
            default_value=None,
            description="分类模型目录"
        )
    }
    
    IMAGE_SCHEMA = {
        'resize_width': ConfigSchema(
            config_type=(int, type(None)),
            required=False,
            default_value=640,
            min_value=1,
            max_value=4096,
            description="调整后的宽度"
        ),
        'resize_height': ConfigSchema(
            config_type=(int, type(None)),
            required=False,
            default_value=None,
            min_value=1,
            max_value=4096,
            description="调整后的高度"
        ),
        'interpolation': ConfigSchema(
            config_type=str,
            required=False,
            default_value='INTER_AREA',
            allowed_values=['INTER_NEAREST', 'INTER_LINEAR', 'INTER_CUBIC', 'INTER_AREA', 'INTER_LANCZOS4'],
            description="插值方法"
        ),
        'enhance': ConfigSchema(
            config_type=bool,
            required=False,
            default_value=True,
            description="是否增强图像"
        )
    }
    
    OUTPUT_SCHEMA = {
        'save_crops': ConfigSchema(
            config_type=bool,
            required=False,
            default_value=True,
            description="是否保存裁剪结果"
        ),
        'save_visualization': ConfigSchema(
            config_type=bool,
            required=False,
            default_value=True,
            description="是否保存可视化结果"
        ),
        'output_dir': ConfigSchema(
            config_type=str,
            required=False,
            default_value='outputs',
            description="输出目录"
        )
    }
    
    STREAMLIT_SCHEMA = {
        'page_title': ConfigSchema(
            config_type=str,
            required=False,
            default_value='车牌识别系统',
            description="页面标题"
        ),
        'page_icon': ConfigSchema(
            config_type=str,
            required=False,
            default_value='🚗',
            description="页面图标"
        ),
        'layout': ConfigSchema(
            config_type=str,
            required=False,
            default_value='wide',
            allowed_values=['wide', 'centered'],
            description="页面布局"
        ),
        'initial_sidebar_state': ConfigSchema(
            config_type=str,
            required=False,
            default_value='expanded',
            allowed_values=['expanded', 'collapsed', 'auto'],
            description="侧边栏初始状态"
        )
    }
    
    SECTION_SCHEMAS = {
        'yolo': YOLO_SCHEMA,
        'ocr': OCR_SCHEMA,
        'image': IMAGE_SCHEMA,
        'output': OUTPUT_SCHEMA,
        'streamlit': STREAMLIT_SCHEMA
    }
    
    MAX_NESTING_DEPTH = 3
    MAX_STRING_LENGTH = 1000
    MAX_LIST_LENGTH = 100
    MAX_DICT_SIZE = 50
    
    @classmethod
    def validate_value(cls, value: Any, schema: ConfigSchema, key_path: str) -> Tuple[bool, str, Any]:
        if isinstance(schema.config_type, tuple):
            types = schema.config_type
        else:
            types = (schema.config_type,)
        
        if isinstance(value, bool):
            if bool not in types:
                if float in types or int in types:
                    return False, f"{key_path}: 期望数值类型，实际是布尔值 '{value}'。注意: bool 不会被自动转换为 int/float", value
                return False, f"{key_path}: 期望类型 {cls._type_name(schema.config_type)}，实际类型 bool", value
        
        if not isinstance(value, tuple(types)):
            if isinstance(None, tuple(types)) and value is None:
                pass
            elif schema.config_type == float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            else:
                return False, f"{key_path}: 期望类型 {cls._type_name(schema.config_type)}，实际类型 {type(value).__name__}", value
        
        if schema.allowed_values is not None:
            if value not in schema.allowed_values:
                return False, f"{key_path}: 值 '{value}' 不在允许列表 {schema.allowed_values} 中", value
        
        if schema.min_value is not None:
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value < schema.min_value:
                return False, f"{key_path}: 值 {value} 小于最小值 {schema.min_value}", value
        
        if schema.max_value is not None:
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > schema.max_value:
                return False, f"{key_path}: 值 {value} 大于最大值 {schema.max_value}", value
        
        if isinstance(value, str) and len(value) > cls.MAX_STRING_LENGTH:
            return False, f"{key_path}: 字符串长度 {len(value)} 超过最大限制 {cls.MAX_STRING_LENGTH}", value
        
        if schema.validator is not None:
            valid, msg = schema.validator(value)
            if not valid:
                return False, f"{key_path}: {msg}", value
        
        return True, "", value
    
    @staticmethod
    def _type_name(config_type: Union[type, Tuple[type, ...]]) -> str:
        if isinstance(config_type, tuple):
            names = []
            for t in config_type:
                if t is type(None):
                    names.append('None')
                else:
                    names.append(t.__name__)
            return ' 或 '.join(names)
        return config_type.__name__
    
    @classmethod
    def validate_section(cls, section_data: Dict, schema: Dict[str, ConfigSchema], section_name: str) -> Tuple[Dict, List[str]]:
        validated = {}
        errors = []
        
        if not isinstance(section_data, dict):
            errors.append(f"{section_name}: 期望字典类型，实际类型 {type(section_data).__name__}")
            return validated, errors
        
        for key, value in section_data.items():
            key_path = f"{section_name}.{key}"
            
            if key not in schema:
                errors.append(f"{key_path}: 未知配置键 '{key}'，已忽略")
                continue
            
            value_schema = schema[key]
            
            is_valid, error_msg, validated_value = cls.validate_value(value, value_schema, key_path)
            
            if is_valid:
                validated[key] = validated_value
            else:
                if value_schema.default_value is not None:
                    detailed_error = (
                        f"{key_path}: 配置验证失败！"
                        f"用户值: {repr(value)} -> 已忽略，使用默认值: {repr(value_schema.default_value)}。"
                        f"错误原因: {error_msg}"
                    )
                else:
                    detailed_error = (
                        f"{key_path}: 配置验证失败！"
                        f"用户值: {repr(value)} -> 已忽略（无默认值可用）。"
                        f"错误原因: {error_msg}"
                    )
                errors.append(detailed_error)
                if value_schema.default_value is not None:
                    validated[key] = value_schema.default_value
        
        for key, value_schema in schema.items():
            if key not in validated and value_schema.required:
                if value_schema.default_value is not None:
                    errors.append(
                        f"{section_name}.{key}: 缺少必需配置项，使用默认值: {repr(value_schema.default_value)}"
                    )
                    validated[key] = value_schema.default_value
                else:
                    errors.append(f"{section_name}.{key}: 缺少必需配置项，且无默认值可用")
        
        return validated, errors
    
    @classmethod
    def validate_config(cls, config_data: Dict, strict: bool = False) -> Tuple[Dict, List[str], List[str]]:
        if not isinstance(config_data, dict):
            return {}, [], [f"配置文件根节点必须是字典，实际类型 {type(config_data).__name__}"]
        
        validated = {}
        warnings = []
        errors = []
        
        for key, value in config_data.items():
            if key not in cls.ALLOWED_CONFIG_KEYS:
                if strict:
                    errors.append(f"未知配置节 '{key}'")
                else:
                    warnings.append(f"未知配置节 '{key}'，已忽略")
                continue
            
            if not isinstance(value, dict):
                errors.append(f"配置节 '{key}' 必须是字典类型")
                continue
            
            section_schema = cls.SECTION_SCHEMAS.get(key, {})
            validated_section, section_errors = cls.validate_section(value, section_schema, key)
            
            validated[key] = validated_section
            errors.extend(section_errors)
        
        return validated, warnings, errors


class SafeYAMLLoader(yaml.SafeLoader):
    MAX_SCALAR_SIZE = 1024 * 1024
    MAX_ALIAS_COUNT = 32
    
    def construct_mapping(self, node, deep=False):
        if len(node.value) > SafeConfigValidator.MAX_DICT_SIZE:
            raise yaml.YAMLError(f"映射节点包含过多键值对（最大 {SafeConfigValidator.MAX_DICT_SIZE}）")
        return super().construct_mapping(node, deep)
    
    def construct_sequence(self, node, deep=False):
        if len(node.value) > SafeConfigValidator.MAX_LIST_LENGTH:
            raise yaml.YAMLError(f"序列节点包含过多元素（最大 {SafeConfigValidator.MAX_LIST_LENGTH}）")
        return super().construct_sequence(node, deep)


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
    
    def __init__(self, config_path: Optional[str] = None, strict_validation: bool = False):
        self.config = copy.deepcopy(self._default_config)
        self._validation_warnings: List[str] = []
        self._validation_errors: List[str] = []
        self._strict_validation = strict_validation
        
        if config_path and os.path.exists(config_path):
            self._load_from_file(config_path)
        
        self._create_output_dirs()
    
    def _safe_load_yaml(self, config_path: str) -> Dict:
        file_size = os.path.getsize(config_path)
        if file_size > 10 * 1024 * 1024:
            raise RuntimeError(f"配置文件过大（{file_size} 字节），最大允许 10MB")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        dangerous_patterns = [
            r'!!python/object',
            r'!!python/name',
            r'!!python/module',
            r'!!python/object/apply',
            r'!!python/object/new',
            r'!unsafe',
            r'eval\(',
            r'exec\(',
            r'__import__\(',
            r'subprocess\.',
            r'os\.system',
            r'os\.popen',
            r'builtins\.'
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, content):
                raise RuntimeError(f"配置文件包含可疑内容，已阻止加载（匹配模式: {pattern}）")
        
        try:
            data = yaml.load(content, Loader=SafeYAMLLoader)
            if data is None:
                return {}
            return data
        except yaml.YAMLError as e:
            raise RuntimeError(f"YAML解析错误: {e}")
    
    def _load_from_file(self, config_path: str) -> None:
        try:
            file_config = self._safe_load_yaml(config_path)
            
            if file_config:
                validated, warnings, errors = SafeConfigValidator.validate_config(
                    file_config, 
                    strict=self._strict_validation
                )
                
                self._validation_warnings = warnings
                self._validation_errors = errors
                
                if self._strict_validation and errors:
                    raise RuntimeError(f"配置验证失败: {'; '.join(errors)}")
                
                if validated:
                    self._safe_deep_update(self.config, validated)
                    
        except RuntimeError as e:
            raise e
        except Exception as e:
            raise RuntimeError(f"加载配置文件失败: {e}")
    
    def _safe_deep_update(self, base: Dict, update: Dict, current_depth: int = 0) -> None:
        if current_depth > SafeConfigValidator.MAX_NESTING_DEPTH:
            self._validation_warnings.append(f"嵌套深度超过限制（{SafeConfigValidator.MAX_NESTING_DEPTH}），已跳过")
            return
        
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._safe_deep_update(base[key], value, current_depth + 1)
            else:
                if key in SafeConfigValidator.ALLOWED_CONFIG_KEYS or \
                   any(key in schema for schema in SafeConfigValidator.SECTION_SCHEMAS.values()):
                    base[key] = value
                else:
                    self._validation_warnings.append(f"未知配置项 '{key}'，已忽略")
    
    def _create_output_dirs(self) -> None:
        output_dir = self.config.get('output', {}).get('output_dir', 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        crops_dir = os.path.join(output_dir, 'crops')
        viz_dir = os.path.join(output_dir, 'visualizations')
        
        os.makedirs(crops_dir, exist_ok=True)
        os.makedirs(viz_dir, exist_ok=True)
    
    def get_validation_warnings(self) -> List[str]:
        return self._validation_warnings.copy()
    
    def get_validation_errors(self) -> List[str]:
        return self._validation_errors.copy()
    
    def has_validation_issues(self) -> bool:
        return len(self._validation_warnings) > 0 or len(self._validation_errors) > 0
    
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
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            raise RuntimeError(f"保存配置失败: {e}")
    
    @property
    def full_config(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config)
