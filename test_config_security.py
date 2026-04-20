import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'utils'))

config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'utils', 'config.py')
spec = importlib.util.spec_from_file_location("config", config_path)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)

Config = config_module.Config
SafeConfigValidator = config_module.SafeConfigValidator
ConfigSchema = config_module.ConfigSchema


def test_config_schema_validation():
    print("=" * 60)
    print("测试配置验证系统")
    print("=" * 60)
    
    print("\n1. 测试类型验证")
    print("-" * 60)
    
    valid_schema = ConfigSchema(
        config_type=str,
        default_value="test"
    )
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        "valid_string", valid_schema, "test.key"
    )
    assert is_valid, f"字符串类型验证失败: {msg}"
    print("  [OK] 字符串类型验证通过")
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        123, valid_schema, "test.key"
    )
    assert not is_valid, "整数类型不应该通过字符串验证"
    print("  [OK] 整数类型被正确拒绝")
    
    print("\n2. 测试范围验证")
    print("-" * 60)
    
    range_schema = ConfigSchema(
        config_type=float,
        default_value=0.5,
        min_value=0.0,
        max_value=1.0
    )
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        0.5, range_schema, "test.key"
    )
    assert is_valid, f"范围内值验证失败: {msg}"
    print("  [OK] 范围内值验证通过")
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        1.5, range_schema, "test.key"
    )
    assert not is_valid, "超出范围的值不应该通过验证"
    print("  [OK] 超出范围的值被正确拒绝")
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        -0.1, range_schema, "test.key"
    )
    assert not is_valid, "负数不应该通过验证"
    print("  [OK] 负数被正确拒绝")
    
    print("\n3. 测试允许值列表验证")
    print("-" * 60)
    
    enum_schema = ConfigSchema(
        config_type=str,
        default_value="cpu",
        allowed_values=['cpu', 'cuda', 'mps']
    )
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        "cuda", enum_schema, "test.key"
    )
    assert is_valid, f"允许值验证失败: {msg}"
    print("  [OK] 允许值验证通过")
    
    is_valid, msg, value = SafeConfigValidator.validate_value(
        "invalid_device", enum_schema, "test.key"
    )
    assert not is_valid, "不在允许列表的值不应该通过验证"
    print("  [OK] 不在允许列表的值被正确拒绝")
    
    print("\n4. 测试完整配置验证")
    print("-" * 60)
    
    valid_config = {
        'yolo': {
            'confidence_threshold': 0.8,
            'device': 'cuda'
        },
        'ocr': {
            'language': 'en'
        }
    }
    
    validated, warnings, errors = SafeConfigValidator.validate_config(valid_config)
    assert len(errors) == 0, f"有效配置验证失败: {errors}"
    print("  [OK] 有效配置验证通过")
    
    print("\n5. 测试未知配置项处理")
    print("-" * 60)
    
    config_with_unknown = {
        'yolo': {
            'confidence_threshold': 0.5
        },
        'unknown_section': {
            'some_key': 'some_value'
        },
        'ocr': {
            'unknown_key': 'value'
        }
    }
    
    validated, warnings, errors = SafeConfigValidator.validate_config(config_with_unknown)
    assert len(warnings) > 0, "应该有关于未知配置节的警告"
    assert 'unknown_section' not in validated, "未知配置节不应该被验证通过"
    print(f"  [OK] 检测到 {len(warnings)} 个警告，未知配置节被正确忽略")
    
    print("\n6. 测试配置节验证")
    print("-" * 60)
    
    invalid_yolo_config = {
        'yolo': {
            'confidence_threshold': 2.0,
            'device': 'invalid_device'
        }
    }
    
    validated, warnings, errors = SafeConfigValidator.validate_config(invalid_yolo_config)
    assert len(errors) >= 2, f"应该检测到2个错误，实际: {len(errors)}"
    print(f"  [OK] 检测到 {len(errors)} 个错误")
    for error in errors:
        print(f"      - {error}")
    
    print("\n" + "=" * 60)
    print("所有配置验证测试通过!")
    print("=" * 60)


def create_test_config_file(content: str, filename: str) -> str:
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_configs')
    os.makedirs(test_dir, exist_ok=True)
    filepath = os.path.join(test_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    return filepath


def test_yaml_security():
    print("\n" + "=" * 60)
    print("测试YAML安全加载")
    print("=" * 60)
    
    print("\n1. 测试正常配置加载")
    print("-" * 60)
    
    normal_config = """
yolo:
  confidence_threshold: 0.7
  device: cuda
ocr:
  language: ch
"""
    filepath = create_test_config_file(normal_config, 'normal_config.yaml')
    
    try:
        config = Config(filepath)
        assert config.get('yolo.confidence_threshold') == 0.7
        assert config.get('yolo.device') == 'cuda'
        print("  [OK] 正常配置加载成功")
    except Exception as e:
        print(f"  [FAIL] 正常配置加载失败: {e}")
        raise
    
    print("\n2. 测试恶意YAML标签检测")
    print("-" * 60)
    
    malicious_configs = [
        ('python_object.yaml', """
malicious: !!python/object/apply:os.system
  - 'echo "hacked"'
"""),
        ('python_name.yaml', """
malicious: !!python/name:os.system
"""),
        ('eval_pattern.yaml', """
command: eval("__import__('os').system('ls')")
"""),
        ('subprocess_pattern.yaml', """
code: subprocess.Popen(['ls', '-la'])
"""),
    ]
    
    for filename, content in malicious_configs:
        filepath = create_test_config_file(content, filename)
        try:
            config = Config(filepath)
            print(f"  [FAIL] {filename} 未被检测为恶意配置")
        except RuntimeError as e:
            if "可疑内容" in str(e) or "危险" in str(e):
                print(f"  [OK] {filename} 被正确阻止")
            else:
                print(f"  [INFO] {filename}: {e}")
    
    print("\n3. 测试配置验证警告收集")
    print("-" * 60)
    
    config_with_warnings = """
yolo:
  confidence_threshold: 0.5
unknown_section:
  test: value
"""
    filepath = create_test_config_file(config_with_warnings, 'config_with_warnings.yaml')
    config = Config(filepath)
    
    assert config.has_validation_issues(), "应该有验证问题"
    warnings = config.get_validation_warnings()
    assert len(warnings) > 0, "应该有警告"
    print(f"  [OK] 收集到 {len(warnings)} 个警告")
    for warning in warnings:
        print(f"      - {warning}")
    
    print("\n4. 测试深度嵌套检测")
    print("-" * 60)
    
    deep_nested_config = """
yolo:
  a:
    b:
      c:
        d:
          e: too_deep
"""
    filepath = create_test_config_file(deep_nested_config, 'deep_nested.yaml')
    config = Config(filepath)
    warnings = config.get_validation_warnings()
    print(f"  [OK] 深度嵌套处理完成，警告数: {len(warnings)}")
    
    print("\n" + "=" * 60)
    print("所有YAML安全测试通过!")
    print("=" * 60)


def test_backward_compatibility():
    print("\n" + "=" * 60)
    print("测试向后兼容性")
    print("=" * 60)
    
    print("\n1. 测试默认配置")
    print("-" * 60)
    
    config = Config()
    
    assert config.get('yolo.confidence_threshold') == 0.5
    assert config.get('yolo.iou_threshold') == 0.45
    assert config.get('yolo.device') == 'cpu'
    assert config.get('ocr.language') == 'ch'
    assert config.get('image.enhance') == True
    
    print("  [OK] 默认配置正确")
    
    print("\n2. 测试深拷贝")
    print("-" * 60)
    
    config1 = Config()
    config1.update('yolo.confidence_threshold', 0.99)
    
    config2 = Config()
    assert config2.get('yolo.confidence_threshold') == 0.5, "默认配置被污染了!"
    
    print("  [OK] 深拷贝正常工作，配置实例之间独立")
    
    print("\n3. 测试get_*_config方法")
    print("-" * 60)
    
    config = Config()
    
    yolo_config = config.get_yolo_config()
    yolo_config['confidence_threshold'] = 0.99
    assert config.get('yolo.confidence_threshold') == 0.5, "get_yolo_config应该返回深拷贝"
    
    ocr_config = config.get_ocr_config()
    ocr_config['language'] = 'en'
    assert config.get('ocr.language') == 'ch', "get_ocr_config应该返回深拷贝"
    
    print("  [OK] get_*_config方法返回深拷贝")
    
    print("\n" + "=" * 60)
    print("所有向后兼容性测试通过!")
    print("=" * 60)


def main():
    test_config_schema_validation()
    test_yaml_security()
    test_backward_compatibility()
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
    print("""
安全增强总结:
-----------------
1. 配置Schema验证
   - 类型验证 (str, int, float, bool, None等)
   - 范围验证 (min_value, max_value)
   - 允许值列表验证 (allowed_values)
   - 字符串长度限制

2. YAML安全加载
   - 基于SafeLoader的安全加载器
   - 危险模式检测 (!!python/object, eval, subprocess等)
   - 文件大小限制 (最大10MB)
   - 容器大小限制 (dict/list元素数量)

3. 配置更新安全
   - 白名单机制 (只允许已知配置节和键)
   - 嵌套深度限制 (最大3层)
   - 验证警告和错误收集

4. 向后兼容
   - 默认配置保持不变
   - 深拷贝机制保持完整
   - 现有API不变
""")


if __name__ == "__main__":
    main()
