import sys

print("=" * 50)
print("依赖检查")
print("=" * 50)
print(f"Python: {sys.version}")

# 检查已有的依赖
print("\n已安装的依赖:")

try:
    import numpy
    print(f"  numpy: {numpy.__version__}")
except ImportError as e:
    print(f"  numpy: 未安装 - {e}")

try:
    import cv2
    print(f"  opencv-python: {cv2.__version__}")
except ImportError as e:
    print(f"  opencv-python: 未安装 - {e}")

try:
    import PIL
    print(f"  pillow: {PIL.__version__}")
except ImportError as e:
    print(f"  pillow: 未安装 - {e}")

try:
    import torch
    print(f"  torch: {torch.__version__}")
except ImportError as e:
    print(f"  torch: 未安装 - {e}")

try:
    import yaml
    print(f"  pyyaml: 已安装")
except ImportError as e:
    print(f"  pyyaml: 未安装 - {e}")

try:
    import matplotlib
    print(f"  matplotlib: {matplotlib.__version__}")
except ImportError as e:
    print(f"  matplotlib: 未安装 - {e}")

# 检查需要安装的依赖
print("\n需要安装的依赖:")

try:
    import ultralytics
    print(f"  ultralytics (YOLOv8): {ultralytics.__version__}")
except ImportError as e:
    print(f"  ultralytics (YOLOv8): 未安装 - {e}")

try:
    import streamlit
    print(f"  streamlit: {streamlit.__version__}")
except ImportError as e:
    print(f"  streamlit: 未安装 - {e}")

try:
    from paddleocr import PaddleOCR
    print(f"  paddleocr: 已安装")
except ImportError as e:
    print(f"  paddleocr: 未安装 - {e}")

try:
    import paddle
    print(f"  paddlepaddle: {paddle.__version__}")
except ImportError as e:
    print(f"  paddlepaddle: 未安装 - {e}")

print("\n" + "=" * 50)
