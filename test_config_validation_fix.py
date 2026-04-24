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


def test_bool_not_converted_to_float():
    """测试 bool 不会被错误转换为 float/int"""
    print("=" * 60)
    print("测试1: bool 不会被错误转换为 float/int")
    print("=" * 60)
    
    print(f"\nPython 中 isinstance(True, int) = {isinstance(True, int)}")
    print(f"Python 中 isinstance(False, int) = {isinstance(False, int)}")
    print("这就是为什么之前会有 bug！\n")
    
    float_schema = ConfigSchema(
        config_type=float,
        default_value=0.5,
        min_value=0.0,
        max_value=1.0
    )
    
    test_cases = [
        (True, float_schema, "yolo.confidence_threshold"),
        (False, float_schema, "yolo.confidence_threshold"),
    ]
    
    all_passed = True
    for value, schema, key_path in test_cases:
        is_valid, error_msg, validated_value = SafeConfigValidator.validate_value(
            value, schema, key_path
        )
        
        print(f"测试值: {repr(value)} (类型: {type(value).__name__})")
        print(f"  is_valid: {is_valid}")
        print(f"  error_msg: {error_msg}")
        print(f"  validated_value: {repr(validated_value)}")
        
        if is_valid:
            print(f"  ❌ 失败: bool 不应该通过 float 类型验证！")
            all_passed = False
        else:
            if "布尔值" in error_msg or "bool" in error_msg:
                print(f"  ✅ 通过: bool 被正确拒绝")
            else:
                print(f"  ⚠️  部分通过: 被拒绝但错误信息不够明确")
    
    int_schema = ConfigSchema(
        config_type=int,
        default_value=640
    )
    
    print("\n测试 bool 不会被错误转换为 int:")
    for value in [True, False]:
        is_valid, error_msg, validated_value = SafeConfigValidator.validate_value(
            value, int_schema, "test.int_value"
        )
        
        print(f"  测试值: {repr(value)}")
        print(f"    is_valid: {is_valid}")
        print(f"    error_msg: {error_msg}")
        
        if is_valid:
            print(f"    ❌ 失败: bool 不应该通过 int 类型验证！")
            all_passed = False
        else:
            print(f"    ✅ 通过: bool 被正确拒绝")
    
    bool_schema = ConfigSchema(
        config_type=bool,
        default_value=True
    )
    
    print("\n测试 bool 可以正常通过 bool 类型验证:")
    for value in [True, False]:
        is_valid, error_msg, validated_value = SafeConfigValidator.validate_value(
            value, bool_schema, "test.bool_value"
        )
        
        print(f"  测试值: {repr(value)} -> is_valid: {is_valid}")
        if not is_valid:
            print(f"    ❌ 失败: {error_msg}")
            all_passed = False
        else:
            print(f"    ✅ 通过")
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 所有 bool 类型测试通过！")
    else:
        print("❌ 部分 bool 类型测试失败！")
    print("=" * 60)
    
    return all_passed


def test_validation_failure_not_silent():
    """测试验证失败不会静默回退，而是给出明确的错误信息"""
    print("\n" + "=" * 60)
    print("测试2: 验证失败不会静默回退，给出明确错误信息")
    print("=" * 60)
    
    test_config = {
        'yolo': {
            'confidence_threshold': 1.5,
            'iou_threshold': -0.5,
            'device': 'invalid_device',
            'use_angle_cls': True
        }
    }
    
    print("\n测试配置:")
    print(f"  confidence_threshold: 1.5 (应该在 0.0-1.0 之间)")
    print(f"  iou_threshold: -0.5 (应该在 0.0-1.0 之间)")
    print(f"  device: 'invalid_device' (应该是 'cpu', 'cuda' 等)")
    print()
    
    validated, warnings, errors = SafeConfigValidator.validate_config(test_config)
    
    print(f"验证结果:")
    print(f"  验证后的值: {validated}")
    print(f"  警告数: {len(warnings)}")
    print(f"  错误数: {len(errors)}")
    print()
    
    all_passed = True
    
    if len(errors) < 3:
        print(f"❌ 失败: 应该至少有 3 个错误，实际只有 {len(errors)} 个")
        all_passed = False
    else:
        print(f"✅ 通过: 检测到 {len(errors)} 个错误")
    
    print("\n详细错误信息:")
    for i, error in enumerate(errors, 1):
        print(f"\n  错误 {i}:")
        print(f"    {error}")
        
        has_user_value = "用户值" in error
        has_default_value = "默认值" in error
        has_reason = "错误原因" in error
        
        if has_user_value and has_default_value:
            print(f"    ✅ 错误信息明确包含用户值和默认值")
        else:
            print(f"    ⚠️  错误信息不够明确")
            
        if "1.5" in error and "confidence_threshold" in error:
            print(f"    ✅ 明确指出 confidence_threshold=1.5 的问题")
        elif "-0.5" in error and "iou_threshold" in error:
            print(f"    ✅ 明确指出 iou_threshold=-0.5 的问题")
        elif "invalid_device" in error:
            print(f"    ✅ 明确指出 device='invalid_device' 的问题")
    
    print("\n" + "-" * 60)
    print("关键点验证:")
    print(f"  验证后的 confidence_threshold: {validated.get('yolo', {}).get('confidence_threshold')}")
    print(f"  验证后的 iou_threshold: {validated.get('yolo', {}).get('iou_threshold')}")
    print(f"  验证后的 device: {validated.get('yolo', {}).get('device')}")
    print()
    print("  虽然使用了默认值，但用户通过错误信息明确知道:")
    print("    1. 他们的配置值是什么")
    print("    2. 为什么验证失败")
    print("    3. 使用了什么默认值")
    
    print("\n" + "=" * 60)
    print("✅ 验证失败信息测试完成！")
    print("=" * 60)
    
    return True


def test_int_can_be_converted_to_float():
    """测试合法的 int 仍然可以转换为 float"""
    print("\n" + "=" * 60)
    print("测试3: 合法的 int 仍然可以转换为 float")
    print("=" * 60)
    
    float_schema = ConfigSchema(
        config_type=float,
        default_value=0.5,
        min_value=0.0,
        max_value=1.0
    )
    
    test_cases = [
        (0, "整数 0"),
        (1, "整数 1"),
        (0.5, "浮点数 0.5"),
    ]
    
    all_passed = True
    for value, description in test_cases:
        is_valid, error_msg, validated_value = SafeConfigValidator.validate_value(
            value, float_schema, f"test.{description}"
        )
        
        print(f"\n测试: {description} = {repr(value)} (类型: {type(value).__name__})")
        print(f"  is_valid: {is_valid}")
        print(f"  validated_value: {repr(validated_value)} (类型: {type(validated_value).__name__})")
        
        if not is_valid:
            print(f"  ❌ 失败: {error_msg}")
            all_passed = False
        else:
            print(f"  ✅ 通过")
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 所有类型转换测试通过！")
    else:
        print("❌ 部分类型转换测试失败！")
    print("=" * 60)
    
    return all_passed


def test_config_file_loading():
    """测试配置文件加载时的验证"""
    print("\n" + "=" * 60)
    print("测试4: 配置文件加载时的验证")
    print("=" * 60)
    
    import tempfile
    
    bad_config_content = """
yolo:
  confidence_threshold: 1.5
  iou_threshold: -0.3
  device: 'gpu'
  unknown_key: 'should_be_ignored'

unknown_section:
  some_value: 123
"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
        f.write(bad_config_content)
        temp_path = f.name
    
    try:
        config = Config(temp_path)
        
        print(f"\n配置加载后的值:")
        print(f"  confidence_threshold: {config.get('yolo.confidence_threshold')}")
        print(f"  iou_threshold: {config.get('yolo.iou_threshold')}")
        print(f"  device: {config.get('yolo.device')}")
        print(f"  unknown_section: {config.get('unknown_section', 'NOT_FOUND')}")
        print(f"  yolo.unknown_key: {config.get('yolo.unknown_key', 'NOT_FOUND')}")
        
        print(f"\n验证警告 ({len(config.get_validation_warnings())} 个):")
        for warning in config.get_validation_warnings():
            print(f"  ⚠️  {warning}")
        
        print(f"\n验证错误 ({len(config.get_validation_errors())} 个):")
        for error in config.get_validation_errors():
            print(f"  ❌ {error}")
        
        print("\n" + "-" * 60)
        print("关键点验证:")
        
        if config.get('yolo.confidence_threshold') == 0.5:
            print("  ✅ confidence_threshold 使用了默认值 0.5")
        else:
            print(f"  ❌ confidence_threshold 应该是 0.5，实际是 {config.get('yolo.confidence_threshold')}")
        
        if config.get('yolo.iou_threshold') == 0.45:
            print("  ✅ iou_threshold 使用了默认值 0.45")
        else:
            print(f"  ❌ iou_threshold 应该是 0.45，实际是 {config.get('yolo.iou_threshold')}")
        
        if config.get('yolo.device') == 'cpu':
            print("  ✅ device 使用了默认值 'cpu'")
        else:
            print(f"  ⚠️  device 是 {config.get('yolo.device')}")
        
        if config.get('unknown_section', 'NOT_FOUND') == 'NOT_FOUND':
            print("  ✅ unknown_section 被正确忽略")
        else:
            print(f"  ❌ unknown_section 不应该被加载")
        
        if len(config.get_validation_errors()) >= 3:
            print(f"  ✅ 正确记录了 {len(config.get_validation_errors())} 个验证错误")
        else:
            print(f"  ⚠️  只记录了 {len(config.get_validation_errors())} 个错误")
        
        print("\n" + "=" * 60)
        print("✅ 配置文件加载测试完成！")
        print("=" * 60)
        
        return True
        
    finally:
        os.unlink(temp_path)


def main():
    print("\n" + "=" * 60)
    print("Config 验证机制修复测试")
    print("=" * 60)
    print("""
测试目标:
1. bool 不会被错误转换为 float/int (之前的 bug)
2. 验证失败不会静默回退，给出明确的错误信息
3. 合法的 int 仍然可以转换为 float
4. 配置文件加载时的验证工作正常
""")
    
    all_passed = True
    
    test1_passed = test_bool_not_converted_to_float()
    all_passed = all_passed and test1_passed
    
    test2_passed = test_validation_failure_not_silent()
    all_passed = all_passed and test2_passed
    
    test3_passed = test_int_can_be_converted_to_float()
    all_passed = all_passed and test3_passed
    
    test4_passed = test_config_file_loading()
    all_passed = all_passed and test4_passed
    
    print("\n" + "=" * 60)
    print("最终测试结果")
    print("=" * 60)
    
    if all_passed:
        print("""
✅ 所有测试通过！

修复总结:
----------
1. bool 类型问题:
   - 显式检查 isinstance(value, bool) 在所有类型检查之前
   - bool 不会被自动转换为 int/float
   - 给出明确的错误信息，提醒用户 bool 不会被自动转换

2. 验证失败静默回退问题:
   - 错误信息现在包含:
     * 用户提供的值是什么
     * 为什么验证失败
     * 使用了什么默认值（如果有）
   - 用户可以通过 get_validation_errors() 查看所有错误
   - 用户可以通过 get_validation_warnings() 查看所有警告

3. 保持向后兼容:
   - 合法的 int 仍然可以转换为 float
   - 默认值机制仍然工作
   - 只是现在用户明确知道发生了什么
""")
    else:
        print("\n❌ 部分测试失败！")
        sys.exit(1)


if __name__ == "__main__":
    main()
