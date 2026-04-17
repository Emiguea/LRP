# -*- coding: utf-8 -*-
import cv2
import numpy as np
from PIL import Image
import os
import sys
import time
from datetime import datetime
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


CHINESE_PROVINCES = ['京', '沪', '粤', '浙', '苏', '鲁', '川', '鄂', '湘', '豫', '冀', '云', '辽', '黑', '皖', '闽', '赣', '陕', '吉', '贵', '晋', '蒙', '陕', '青', '藏', '桂', '宁', '新', '琼', '台', '港', '澳']
LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']


def generate_random_license_plate():
    province = random.choice(CHINESE_PROVINCES)
    city = random.choice(LETTERS)
    digits = ''.join(random.choice(DIGITS + LETTERS) for _ in range(5))
    return f"{province}{city}{digits}"


def simulate_detection(image):
    h, w = image.shape[:2]
    
    num_plates = random.randint(0, 2)
    if num_plates == 0 and random.random() > 0.3:
        num_plates = 1
    
    detections = []
    
    for _ in range(num_plates):
        plate_w = int(w * random.uniform(0.15, 0.35))
        plate_h = int(plate_w * random.uniform(0.3, 0.5))
        
        x1 = random.randint(int(w * 0.1), int(w * 0.6))
        y1 = random.randint(int(h * 0.2), int(h * 0.6))
        x2 = min(x1 + plate_w, w)
        y2 = min(y1 + plate_h, h)
        
        confidence = random.uniform(0.75, 0.98)
        
        detections.append({
            'bbox': (x1, y1, x2, y2),
            'confidence': confidence,
            'class_id': 0,
            'class_name': 'license_plate',
            'crop': image[y1:y2, x1:x2].copy() if y2 > y1 and x2 > x1 else None
        })
    
    return detections


def simulate_recognition(detections):
    recognitions = []
    plates = []
    
    for detection in detections:
        plate_text = generate_random_license_plate()
        confidence = random.uniform(0.85, 0.99)
        
        bbox = detection['bbox']
        
        recognition = {
            'text': plate_text,
            'confidence': confidence,
            'bbox_points': [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[2]], [bbox[0], bbox[3]]],
            'bbox': bbox
        }
        
        recognitions.append(recognition)
        
        plates.append({
            'plate_text': plate_text,
            'confidence': {
                'detection': detection['confidence'],
                'recognition': confidence
            },
            'detection_bbox': bbox,
            'recognition_bbox': bbox,
            'plate_crop': detection['crop']
        })
    
    return recognitions, plates


def draw_bounding_box(image, bbox, label=None, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = bbox
    output = image.copy()
    
    cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
    
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        (text_width, text_height), _ = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        
        cv2.rectangle(
            output,
            (x1, y1 - text_height - 10),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        cv2.putText(
            output,
            label,
            (x1, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness
        )
    
    return output


def visualize_result(image, detections, recognitions):
    output = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        confidence = detection['confidence']
        label = f'Detect: {confidence:.2f}'
        output = draw_bounding_box(output, bbox, label=label, color=(0, 255, 0), thickness=2)
    
    for recognition in recognitions:
        bbox = recognition['bbox']
        text = recognition['text']
        confidence = recognition['confidence']
        label = f'{text} ({confidence:.2f})'
        output = draw_bounding_box(output, bbox, label=label, color=(255, 0, 0), thickness=2)
    
    return output


def convert_to_rgb(image):
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def process_image(image_array):
    start_time = time.time()
    
    time.sleep(random.uniform(0.3, 0.8))
    
    detections = simulate_detection(image_array)
    
    detection_time = time.time() - start_time
    
    time.sleep(random.uniform(0.2, 0.5))
    
    recognitions, plates = simulate_recognition(detections)
    
    recognition_time = time.time() - start_time - detection_time
    total_time = detection_time + recognition_time
    
    visualization = visualize_result(image_array, detections, recognitions)
    
    result = {
        'success': True,
        'num_plates_detected': len(detections),
        'num_plates_recognized': len(plates),
        'detections': detections,
        'recognitions': recognitions,
        'plates': plates,
        'visualization': visualization,
        'processing_time': {
            'total': total_time,
            'total_formatted': f'{total_time*1000:.2f} ms',
            'detection': detection_time,
            'detection_formatted': f'{detection_time*1000:.2f} ms',
            'recognition': recognition_time,
            'recognition_formatted': f'{recognition_time*1000:.2f} ms'
        },
        'timestamp': datetime.now().isoformat()
    }
    
    return result


def create_test_image():
    h, w = 400, 600
    image = np.ones((h, w, 3), dtype=np.uint8) * 200
    
    road_color = (80, 80, 80)
    cv2.rectangle(image, (0, h//2 - 50), (w, h//2 + 100), road_color, -1)
    
    car_color = (200, 50, 50)
    cv2.rectangle(image, (200, h//2 - 40), (400, h//2 + 50), car_color, -1)
    cv2.rectangle(image, (220, h//2 - 60), (380, h//2 - 40), car_color, -1)
    
    window_color = (100, 180, 255)
    cv2.rectangle(image, (230, h//2 - 55), (370, h//2 - 45), window_color, -1)
    
    plate_x1, plate_y1 = 270, h//2 + 10
    plate_x2, plate_y2 = 330, h//2 + 35
    plate_color = (255, 255, 255)
    cv2.rectangle(image, (plate_x1, plate_y1), (plate_x2, plate_y2), plate_color, -1)
    cv2.rectangle(image, (plate_x1, plate_y1), (plate_x2, plate_y2), (0, 0, 255), 2)
    
    return image


def main():
    print("=" * 60)
    print("License Plate Recognition System - Test Script")
    print("=" * 60)
    print("\nThis is a demo version using simulated data.")
    print("Full version requires YOLOv8 and PaddleOCR.\n")
    
    print("-" * 60)
    print("Dependency Check")
    print("-" * 60)
    
    dependencies = [
        ('numpy', np.__version__),
        ('opencv-python', cv2.__version__),
        ('PIL', Image.__version__),
    ]
    
    for dep, version in dependencies:
        print(f"  [OK] {dep}: {version}")
    
    print("\n" + "-" * 60)
    print("Test 1: Create Test Image")
    print("-" * 60)
    
    try:
        test_image = create_test_image()
        print(f"  [OK] Created test image, shape: {test_image.shape}")
        
        output_dir = os.path.join(os.path.dirname(__file__), 'test_output')
        os.makedirs(output_dir, exist_ok=True)
        
        test_image_path = os.path.join(output_dir, 'test_car.jpg')
        cv2.imwrite(test_image_path, test_image)
        print(f"  [OK] Test image saved: {test_image_path}")
    except Exception as e:
        print(f"  [FAIL] {e}")
        return
    
    print("\n" + "-" * 60)
    print("Test 2: Simulate License Plate Recognition")
    print("-" * 60)
    
    try:
        random.seed(42)
        
        result = process_image(test_image)
        
        if result['success']:
            print(f"  [OK] Recognition successful!")
            print(f"       Plates detected: {result['num_plates_detected']}")
            print(f"       Plates recognized: {result['num_plates_recognized']}")
            print(f"       Total time: {result['processing_time']['total_formatted']}")
            print(f"       Detection time: {result['processing_time']['detection_formatted']}")
            print(f"       Recognition time: {result['processing_time']['recognition_formatted']}")
            
            if result['plates']:
                print("\n       Recognized plates:")
                for i, plate in enumerate(result['plates'], 1):
                    print(f"\n         Plate {i}:")
                    print(f"           Text: {plate['plate_text']}")
                    print(f"           Detection confidence: {plate['confidence']['detection']:.2%}")
                    print(f"           Recognition confidence: {plate['confidence']['recognition']:.2%}")
                    print(f"           Position: {plate['detection_bbox']}")
            
            viz_path = os.path.join(output_dir, 'test_result.jpg')
            cv2.imwrite(viz_path, result['visualization'])
            print(f"\n  [OK] Visualization saved: {viz_path}")
            
            if result['plates'] and result['plates'][0]['plate_crop'] is not None:
                crop_path = os.path.join(output_dir, 'test_plate_crop.jpg')
                cv2.imwrite(crop_path, result['plates'][0]['plate_crop'])
                print(f"  [OK] Plate crop saved: {crop_path}")
        else:
            print("  [FAIL] Recognition failed")
            
    except Exception as e:
        print(f"  [FAIL] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 60)
    print("Test Completed!")
    print("=" * 60)
    print(f"\nTest output directory: {output_dir}")
    print("\nFiles generated:")
    print("  - test_car.jpg: Generated test image with car and license plate")
    print("  - test_result.jpg: Visualization with detection boxes and text")
    print("  - test_plate_crop.jpg: Cropped license plate region")
    print("\n" + "-" * 60)
    print("Full Version Installation Instructions")
    print("-" * 60)
    print("""
To use the full version (real YOLOv8 detection and PaddleOCR recognition):

# Install using domestic mirror
pip install ultralytics -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
pip install paddlepaddle paddleocr -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
pip install streamlit -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# Run full version web interface
streamlit run app.py

# Run demo version web interface
streamlit run app_demo.py

# Command line usage
python main.py --image path/to/image.jpg
""")


if __name__ == "__main__":
    main()
