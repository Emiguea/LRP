import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'utils'))

config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'utils', 'config.py')
spec = importlib.util.spec_from_file_location("config", config_path)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)

Config = config_module.Config


def test_deep_copy():
    print("=" * 60)
    print("测试 Config 类的深拷贝机制")
    print("=" * 60)
    
    print("\n1. 测试 __init__ 中的深拷贝")
    print("-" * 60)
    
    print(f"  原始默认 yolo.confidence_threshold: {Config._default_config['yolo']['confidence_threshold']}")
    
    config1 = Config()
    print(f"  config1 初始 yolo.confidence_threshold: {config1.config['yolo']['confidence_threshold']}")
    
    config1.config['yolo']['confidence_threshold'] = 0.99
    print(f"  修改 config1 后: {config1.config['yolo']['confidence_threshold']}")
    
    print(f"  类变量 _default_config 中的值: {Config._default_config['yolo']['confidence_threshold']}")
    
    assert Config._default_config['yolo']['confidence_threshold'] == 0.5, \
        f"深拷贝失败! _default_config 被意外修改为 {Config._default_config['yolo']['confidence_threshold']}"
    print("  [OK] _default_config 未被修改，深拷贝成功!")
    
    print("\n2. 测试多个 Config 实例之间的独立性")
    print("-" * 60)
    
    config2 = Config()
    print(f"  config2 初始 yolo.confidence_threshold: {config2.config['yolo']['confidence_threshold']}")
    
    assert config2.config['yolo']['confidence_threshold'] == 0.5, \
        f"新实例应该使用默认值，而不是被污染的值"
    print("  [OK] 新实例使用默认值，实例之间独立!")
    
    print("\n3. 测试 get_yolo_config() 的深拷贝")
    print("-" * 60)
    
    config3 = Config()
    yolo_config = config3.get_yolo_config()
    print(f"  get_yolo_config() 返回的初始值: {yolo_config['confidence_threshold']}")
    
    yolo_config['confidence_threshold'] = 0.88
    print(f"  修改返回的字典后: {yolo_config['confidence_threshold']}")
    print(f"  config3 中的值: {config3.config['yolo']['confidence_threshold']}")
    
    assert config3.config['yolo']['confidence_threshold'] == 0.5, \
        f"get_yolo_config() 返回的应该是深拷贝，不应该影响原始配置"
    print("  [OK] get_yolo_config() 返回深拷贝，不影响原始配置!")
    
    print("\n4. 测试 full_config 属性的深拷贝")
    print("-" * 60)
    
    config4 = Config()
    full_config = config4.full_config
    print(f"  full_config 初始 yolo.confidence_threshold: {full_config['yolo']['confidence_threshold']}")
    
    full_config['yolo']['confidence_threshold'] = 0.77
    print(f"  修改 full_config 后: {full_config['yolo']['confidence_threshold']}")
    print(f"  config4 中的值: {config4.config['yolo']['confidence_threshold']}")
    
    assert config4.config['yolo']['confidence_threshold'] == 0.5, \
        f"full_config 应该返回深拷贝，不应该影响原始配置"
    print("  [OK] full_config 返回深拷贝，不影响原始配置!")
    
    print("\n5. 测试 get_ocr_config(), get_image_config() 等方法")
    print("-" * 60)
    
    config5 = Config()
    
    ocr_config = config5.get_ocr_config()
    ocr_config['language'] = 'en'
    assert config5.config['ocr']['language'] == 'ch', "get_ocr_config() 应该返回深拷贝"
    print("  [OK] get_ocr_config() 返回深拷贝!")
    
    image_config = config5.get_image_config()
    image_config['enhance'] = False
    assert config5.config['image']['enhance'] == True, "get_image_config() 应该返回深拷贝"
    print("  [OK] get_image_config() 返回深拷贝!")
    
    output_config = config5.get_output_config()
    output_config['output_dir'] = 'test_dir'
    assert config5.config['output']['output_dir'] == 'outputs', "get_output_config() 应该返回深拷贝"
    print("  [OK] get_output_config() 返回深拷贝!")
    
    st_config = config5.get_streamlit_config()
    st_config['page_title'] = 'Test'
    assert config5.config['streamlit']['page_title'] == '车牌识别系统', "get_streamlit_config() 应该返回深拷贝"
    print("  [OK] get_streamlit_config() 返回深拷贝!")
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    print("""
深拷贝修复总结:
-----------------
1. __init__: 使用 copy.deepcopy() 复制 _default_config
2. get_yolo_config(): 返回深拷贝
3. get_ocr_config(): 返回深拷贝
4. get_image_config(): 返回深拷贝
5. get_output_config(): 返回深拷贝
6. get_streamlit_config(): 返回深拷贝
7. full_config 属性: 返回深拷贝

这些修改确保了:
- 修改任何 Config 实例不会影响类变量 _default_config
- 多个 Config 实例之间完全独立
- get_*_config() 方法返回的字典修改不会影响原始配置
- full_config 属性返回的字典修改不会影响原始配置
""")


if __name__ == "__main__":
    test_deep_copy()
