import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import os
import sys
import time
from datetime import datetime
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


st.set_page_config(
    page_title="车牌识别系统 - 演示版",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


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


def main():
    st.title("🚗 车牌识别系统 - 演示版")
    st.markdown("""
    这是一个**演示版本**，使用模拟数据来展示系统功能。
    完整版本需要安装YOLOv8和PaddleOCR等深度学习库。
    
    **功能说明：**
    - 模拟YOLOv8进行车牌检测
    - 模拟PaddleOCR进行文字识别
    - 完整的Web界面交互
    """)
    
    st.warning("⚠️ 这是演示版本，识别结果为随机生成的模拟数据")
    
    with st.sidebar:
        st.header("⚙️ 系统设置")
        
        st.subheader("检测参数")
        confidence_threshold = st.slider(
            "置信度阈值",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="检测置信度阈值，低于此值的检测结果将被过滤"
        )
        
        st.subheader("模拟参数")
        num_plates = st.slider(
            "模拟车牌数量",
            min_value=0,
            max_value=3,
            value=1,
            step=1,
            help="模拟检测到的车牌数量"
        )
        
        st.markdown("---")
        
        st.subheader("关于系统")
        st.info("""
        **演示版本**
        - 检测模型: 模拟YOLOv8
        - 识别模型: 模拟PaddleOCR
        - 图像处理: OpenCV
        - Web框架: Streamlit
        
        **完整版本需要：**
        - ultralytics (YOLOv8)
        - paddlepaddle
        - paddleocr
        """)
        
        if st.button("重置默认设置"):
            confidence_threshold = 0.5
            num_plates = 1
            st.success("设置已重置")
    
    tab1, tab2 = st.tabs(["📷 图片识别", "ℹ️ 系统信息"])
    
    with tab1:
        st.header("上传图片进行车牌识别")
        
        uploaded_file = st.file_uploader(
            "选择一张图片",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="支持 JPG, PNG, BMP 格式"
        )
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("原始图片")
            original_placeholder = st.empty()
            original_placeholder.info("请上传图片")
        
        with col2:
            st.subheader("识别结果")
            result_placeholder = st.empty()
            result_placeholder.info("识别结果将显示在这里")
        
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                image_array = np.array(image)
                
                if len(image_array.shape) == 3:
                    image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
                
                with col1:
                    original_placeholder.image(
                        convert_to_rgb(image_array) if len(image_array.shape) == 3 else image_array,
                        caption="上传的图片",
                        use_container_width=True
                    )
                
                if st.button("开始识别", key="recognize_image"):
                    with st.spinner("正在识别中..."):
                        random.seed(int(time.time()))
                        
                        result = process_image(image_array)
                        
                        if result['success']:
                            with col2:
                                if result['visualization'] is not None:
                                    viz_rgb = convert_to_rgb(result['visualization'])
                                    result_placeholder.image(
                                        viz_rgb,
                                        caption="识别结果",
                                        use_container_width=True
                                    )
                            
                            st.subheader("📋 识别详情")
                            
                            col_info1, col_info2, col_info3 = st.columns(3)
                            
                            with col_info1:
                                st.metric(
                                    "检测到的车牌",
                                    result['num_plates_detected'],
                                    help="检测到的车牌区域数量"
                                )
                            
                            with col_info2:
                                st.metric(
                                    "识别成功",
                                    result['num_plates_recognized'],
                                    help="成功识别文字的车牌数量"
                                )
                            
                            with col_info3:
                                st.metric(
                                    "处理时间",
                                    result['processing_time']['total_formatted'],
                                    help="总处理时间"
                                )
                            
                            if result['plates']:
                                st.subheader("🚙 识别到的车牌")
                                
                                for i, plate in enumerate(result['plates'], 1):
                                    with st.expander(f"车牌 {i}: {plate['plate_text']}", expanded=True):
                                        plate_col1, plate_col2 = st.columns([1, 2])
                                        
                                        with plate_col1:
                                            if plate['plate_crop'] is not None:
                                                crop_rgb = convert_to_rgb(plate['plate_crop'])
                                                st.image(
                                                    crop_rgb,
                                                    caption="车牌区域",
                                                    use_container_width=True
                                                )
                                            else:
                                                st.info("无裁剪图像")
                                        
                                        with plate_col2:
                                            st.write(f"**识别结果:** `{plate['plate_text']}`")
                                            st.write(f"**检测置信度:** {plate['confidence']['detection']:.2%}")
                                            st.write(f"**识别置信度:** {plate['confidence']['recognition']:.2%}")
                                            st.write(f"**位置:** {plate['detection_bbox']}")
                            else:
                                st.warning("未能识别到任何车牌文字")
                            
                            with st.expander("🔍 详细处理信息"):
                                st.json({
                                    'processing_time': result['processing_time'],
                                    'num_plates_detected': result['num_plates_detected'],
                                    'num_plates_recognized': result['num_plates_recognized'],
                                    'timestamp': result['timestamp'],
                                    'note': '这是演示版本，数据为模拟生成'
                                })
                        else:
                            st.error("图片处理失败")
                            
            except Exception as e:
                st.error(f"处理图片时出错: {str(e)}")
                st.exception(e)
    
    with tab2:
        st.header("系统信息")
        
        st.subheader("📦 依赖状态")
        
        col_dep1, col_dep2 = st.columns(2)
        
        with col_dep1:
            st.markdown("**已安装的依赖:**")
            dependencies = [
                ('numpy', '1.26.4'),
                ('opencv-python', '4.13.0'),
                ('pillow', '11.3.0'),
                ('torch', '1.12.1+cpu'),
                ('pyyaml', '已安装'),
                ('matplotlib', '3.9.4'),
                ('streamlit', '已安装')
            ]
            
            for dep, version in dependencies:
                st.success(f"✅ {dep}: {version}")
        
        with col_dep2:
            st.markdown("**需要安装的依赖（完整版本）:**")
            full_deps = [
                ('ultralytics', 'YOLOv8目标检测'),
                ('paddlepaddle', 'Paddle深度学习框架'),
                ('paddleocr', '文字识别引擎')
            ]
            
            for dep, desc in full_deps:
                st.error(f"❌ {dep}: {desc}")
        
        st.markdown("---")
        
        st.subheader("📁 项目结构")
        
        project_structure = """
```
LRP/
├── config/
│   └── config.yaml          # 系统配置文件
├── src/
│   ├── detection/
│   │   └── yolo_detector.py # YOLOv8检测模块
│   ├── recognition/
│   │   └── ocr_recognizer.py # PaddleOCR识别模块
│   ├── processing/
│   │   └── image_processor.py # OpenCV处理模块
│   ├── utils/
│   │   ├── config.py
│   │   └── helpers.py
│   └── pipeline.py          # 主流程模块
├── models/                  # 模型存储目录
├── data/                    # 测试数据目录
├── app.py                   # 完整版本Web界面
├── app_demo.py              # 演示版本Web界面
├── main.py                  # 命令行入口
└── requirements.txt         # 依赖文件
```
"""
        st.code(project_structure, language='text')
        
        st.markdown("---")
        
        st.subheader("📖 使用说明")
        
        st.markdown("""
        **演示版本使用方法：**
        1. 在左侧"📷 图片识别"标签页上传图片
        2. 调整模拟参数（可选）
        3. 点击"开始识别"按钮
        4. 查看识别结果
        
        **完整版本安装：**
        ```bash
        # 使用国内镜像源
        pip install ultralytics -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
        pip install paddlepaddle paddleocr -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
        
        # 运行完整版本
        streamlit run app.py
        ```
        """)
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        车牌识别系统 - 演示版本 | YOLOv8 + PaddleOCR + OpenCV + Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
