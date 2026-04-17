import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("Testing src.utils imports")
print("=" * 60)

try:
    from src.utils.config import Config
    print("[OK] Config imported from src.utils.config")
except Exception as e:
    print(f"[FAIL] Config import failed: {e}")

try:
    from src.utils.helpers import Timer
    print("[OK] Timer imported from src.utils.helpers")
except Exception as e:
    print(f"[FAIL] Timer import failed: {e}")

try:
    from src.utils.helpers import (
        load_image, 
        save_image, 
        draw_bounding_box,
        combine_detection_recognition,
        generate_unique_filename,
        format_processing_time,
        convert_to_rgb,
        convert_to_bgr
    )
    print("[OK] All helper functions imported from src.utils.helpers")
except Exception as e:
    print(f"[FAIL] Helper functions import failed: {e}")

print("\n" + "-" * 60)
print("Testing src.utils/__init__.py exports")
print("-" * 60)

try:
    from src.utils import Config
    print("[OK] Config imported from src.utils")
except Exception as e:
    print(f"[FAIL] Config import from src.utils failed: {e}")

try:
    from src.utils import Timer
    print("[OK] Timer imported from src.utils")
except Exception as e:
    print(f"[FAIL] Timer import from src.utils failed: {e}")

try:
    from src.utils import combine_detection_recognition
    print("[OK] combine_detection_recognition imported from src.utils")
except Exception as e:
    print(f"[FAIL] combine_detection_recognition import failed: {e}")

try:
    from src.utils import generate_unique_filename
    print("[OK] generate_unique_filename imported from src.utils")
except Exception as e:
    print(f"[FAIL] generate_unique_filename import failed: {e}")

try:
    from src.utils import format_processing_time
    print("[OK] format_processing_time imported from src.utils")
except Exception as e:
    print(f"[FAIL] format_processing_time import failed: {e}")

try:
    from src.utils import convert_to_rgb, convert_to_bgr
    print("[OK] convert_to_rgb, convert_to_bgr imported from src.utils")
except Exception as e:
    print(f"[FAIL] convert_to_rgb/convert_to_bgr import failed: {e}")

print("\n" + "=" * 60)
print("Test Summary")
print("=" * 60)

print("\nCurrent src/utils/__init__.py content:")
print("-" * 60)
init_path = os.path.join(os.path.dirname(__file__), 'src', 'utils', '__init__.py')
if os.path.exists(init_path):
    with open(init_path, 'r', encoding='utf-8') as f:
        print(f.read())
else:
    print("File not found")
