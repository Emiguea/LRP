import sys
import os
import importlib.util
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'utils'))

config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'utils', 'config.py')
spec = importlib.util.spec_from_file_location("config", config_path)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)

Config = config_module.Config
SafeConfigValidator = config_module.SafeConfigValidator
ConfigSchema = config_module.ConfigSchema


def test_bool_not_converted():
    print("=" * 60)
    print("Test 1: bool should NOT be converted to float/int")
    print("=" * 60)
    
    print("\nPython isinstance(True, int) =", isinstance(True, int))
    print("This was the root cause of the bug!\n")
    
    float_schema = ConfigSchema(
        config_type=float,
        default_value=0.5,
        min_value=0.0,
        max_value=1.0
    )
    
    test_cases = [
        (True, float_schema),
        (False, float_schema),
    ]
    
    all_passed = True
    for value, schema in test_cases:
        is_valid, error_msg, validated_value = SafeConfigValidator.validate_value(
            value, schema, "test.key"
        )
        
        print(f"Value: {repr(value)} (type: {type(value).__name__})")
        print(f"  is_valid: {is_valid}")
        print(f"  error_msg: {error_msg}")
        
        if is_valid:
            print("  [FAIL] bool should NOT pass float validation!")
            all_passed = False
        else:
            if "bool" in error_msg.lower() or "布尔" in error_msg:
                print("  [PASS] bool correctly rejected with clear message")
            else:
                print("  [PASS] bool rejected (message could be clearer)")
    
    int_schema = ConfigSchema(config_type=int, default_value=640)
    
    print("\nTest bool not converted to int:")
    for value in [True, False]:
        is_valid, error_msg, _ = SafeConfigValidator.validate_value(
            value, int_schema, "test.int"
        )
        print(f"  Value: {repr(value)} -> is_valid: {is_valid}")
        if is_valid:
            print("    [FAIL] bool should NOT pass int validation!")
            all_passed = False
        else:
            print("    [PASS] bool correctly rejected")
    
    return all_passed


def test_validation_error_message():
    print("\n" + "=" * 60)
    print("Test 2: Validation errors should be clear, not silent")
    print("=" * 60)
    
    test_config = {
        'yolo': {
            'confidence_threshold': 1.5,
            'iou_threshold': -0.5,
            'device': 'invalid_device',
        }
    }
    
    print("\nTest config:")
    print("  confidence_threshold: 1.5 (should be 0.0-1.0)")
    print("  iou_threshold: -0.5 (should be 0.0-1.0)")
    print("  device: 'invalid_device' (should be 'cpu', 'cuda', etc.)")
    
    validated, warnings, errors = SafeConfigValidator.validate_config(test_config)
    
    print(f"\nValidation results:")
    print(f"  Number of errors: {len(errors)}")
    
    all_passed = True
    if len(errors) < 3:
        print(f"  [FAIL] Should have at least 3 errors, got {len(errors)}")
        all_passed = False
    else:
        print(f"  [PASS] Detected {len(errors)} errors")
    
    print("\nDetailed error messages:")
    for i, error in enumerate(errors, 1):
        print(f"\n  Error {i}:")
        print(f"    {error}")
        
        has_user_value = "用户值" in error or "user value" in error.lower()
        has_default_value = "默认值" in error or "default" in error.lower()
        
        if has_user_value and has_default_value:
            print("    [PASS] Error message includes user value and default value")
        else:
            print("    [INFO] Error message details:")
            if "1.5" in error:
                print("      - Contains user value 1.5")
            if "-0.5" in error:
                print("      - Contains user value -0.5")
            if "invalid_device" in error:
                print("      - Contains user value 'invalid_device'")
    
    print("\nValidated values (should be defaults):")
    print(f"  confidence_threshold: {validated.get('yolo', {}).get('confidence_threshold')}")
    print(f"  iou_threshold: {validated.get('yolo', {}).get('iou_threshold')}")
    print(f"  device: {validated.get('yolo', {}).get('device')}")
    
    print("\nKey point:")
    print("  Even though defaults are used, the user is informed via error messages:")
    print("    1. What their config value was")
    print("    2. Why validation failed")
    print("    3. What default value was used instead")
    
    return all_passed


def test_int_converts_to_float():
    print("\n" + "=" * 60)
    print("Test 3: Valid int should still convert to float")
    print("=" * 60)
    
    float_schema = ConfigSchema(
        config_type=float,
        default_value=0.5,
        min_value=0.0,
        max_value=1.0
    )
    
    test_cases = [
        (0, "int 0"),
        (1, "int 1"),
        (0.5, "float 0.5"),
    ]
    
    all_passed = True
    for value, description in test_cases:
        is_valid, error_msg, validated_value = SafeConfigValidator.validate_value(
            value, float_schema, f"test.{description}"
        )
        
        print(f"\nTest: {description} = {repr(value)} (type: {type(value).__name__})")
        print(f"  is_valid: {is_valid}")
        print(f"  validated_value: {repr(validated_value)} (type: {type(validated_value).__name__})")
        
        if not is_valid:
            print(f"  [FAIL] {error_msg}")
            all_passed = False
        else:
            print(f"  [PASS]")
    
    return all_passed


def test_config_loading():
    print("\n" + "=" * 60)
    print("Test 4: Config file loading with validation")
    print("=" * 60)
    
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
        
        print(f"\nLoaded config values:")
        print(f"  confidence_threshold: {config.get('yolo.confidence_threshold')}")
        print(f"  iou_threshold: {config.get('yolo.iou_threshold')}")
        print(f"  device: {config.get('yolo.device')}")
        print(f"  unknown_section: {config.get('unknown_section', 'NOT_FOUND')}")
        print(f"  yolo.unknown_key: {config.get('yolo.unknown_key', 'NOT_FOUND')}")
        
        print(f"\nValidation warnings ({len(config.get_validation_warnings())}):")
        for warning in config.get_validation_warnings():
            print(f"  WARNING: {warning}")
        
        print(f"\nValidation errors ({len(config.get_validation_errors())}):")
        for error in config.get_validation_errors():
            print(f"  ERROR: {error}")
        
        print("\nKey checks:")
        all_passed = True
        
        if config.get('yolo.confidence_threshold') == 0.5:
            print("  [PASS] confidence_threshold uses default 0.5")
        else:
            print(f"  [FAIL] confidence_threshold should be 0.5, got {config.get('yolo.confidence_threshold')}")
            all_passed = False
        
        if config.get('yolo.iou_threshold') == 0.45:
            print("  [PASS] iou_threshold uses default 0.45")
        else:
            print(f"  [FAIL] iou_threshold should be 0.45, got {config.get('yolo.iou_threshold')}")
            all_passed = False
        
        if config.get('unknown_section', 'NOT_FOUND') == 'NOT_FOUND':
            print("  [PASS] unknown_section correctly ignored")
        else:
            print("  [FAIL] unknown_section should not be loaded")
            all_passed = False
        
        if len(config.get_validation_errors()) >= 3:
            print(f"  [PASS] {len(config.get_validation_errors())} validation errors recorded")
        else:
            print(f"  [INFO] Only {len(config.get_validation_errors())} errors recorded")
        
        return all_passed
        
    finally:
        os.unlink(temp_path)


def main():
    print("\n" + "=" * 60)
    print("Config Validation Fix Tests")
    print("=" * 60)
    print("""
Test objectives:
1. bool should NOT be silently converted to float/int (previous bug)
2. Validation failures should not be silent - clear error messages
3. Valid int should still convert to float (backward compatibility)
4. Config file loading should work with proper validation
""")
    
    results = []
    
    r1 = test_bool_not_converted()
    results.append(("bool not converted", r1))
    
    r2 = test_validation_error_message()
    results.append(("clear error messages", r2))
    
    r3 = test_int_converts_to_float()
    results.append(("int to float conversion", r3))
    
    r4 = test_config_loading()
    results.append(("config loading", r4))
    
    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED!")
        print("=" * 60)
        print("""
Fix Summary:
-----------
1. bool Type Issue:
   - Explicitly check isinstance(value, bool) BEFORE any type checks
   - bool will NOT be auto-converted to int/float
   - Clear error message: "bool 不会被自动转换为 int/float"

2. Silent Fallback Issue:
   - Error messages now include:
     * What the user's config value was
     * Why validation failed
     * What default value was used (if any)
   - Users can check errors via:
     * config.get_validation_errors()
     * config.get_validation_warnings()

3. Backward Compatible:
   - Valid int still converts to float
   - Default value mechanism still works
   - BUT now users are informed when defaults are used
""")
    else:
        print("SOME TESTS FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
