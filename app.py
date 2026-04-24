import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_dependencies():
    missing = []
    
    try:
        import ultralytics
        st.session_state['ultralytics_available'] = True
    except ImportError:
        st.session_state['ultralytics_available'] = False
        missing.append('ultralytics (YOLOv8)')
    
    try:
        from paddleocr import PaddleOCR
        st.session_state['paddleocr_available'] = True
    except ImportError:
        st.session_state['paddleocr_available'] = False
        missing.append('paddleocr')
    
    try:
        import paddle
        st.session_state['paddle_available'] = True
    except ImportError:
        st.session_state['paddle_available'] = False
        missing.append('paddlepaddle')
    
    return missing


def get_installation_help():
    return """
### 安装依赖

请使用以下命令安装缺失的依赖：

```bash
# 使用国内镜像源安装（推荐）
pip install ultralytics -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
pip install paddlepaddle paddleocr -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

或使用官方源：

```bash
pip install ultralytics paddlepaddle paddleocr
```
"""


st.set_page_config(
    page_title="车牌识别系统",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_pipeline():
    try:
        from src import LicensePlatePipeline
        
        pipeline = LicensePlatePipeline(
            config_path=os.path.join('config', 'config.yaml')
        )
        return pipeline, None
    except ImportError as e:
        error_msg = f"依赖缺失: {str(e)}"
        return None, error_msg
    except TypeError as e:
        if 'show_log' in str(e):
            error_msg = f"PaddleOCR 版本兼容性问题: {str(e)}\n\n提示：已修复 show_log 参数问题，请尝试重新运行。"
        else:
            error_msg = f"参数错误: {str(e)}"
        return None, error_msg
    except Exception as e:
        error_msg = f"初始化失败: {str(e)}\n\n{traceback.format_exc()}"
        return None, error_msg


def main():
    st.title("🚗 车牌识别系统")
    st.markdown("""
    基于深度学习的车牌识别系统，使用YOLOv8进行车牌检测，PaddleOCR进行文字识别。
    """)
    
    missing_deps = check_dependencies()
    
    if missing_deps:
        st.error(f"⚠️ 检测到缺失依赖: {', '.join(missing_deps)}")
        with st.expander("查看安装帮助", expanded=True):
            st.markdown(get_installation_help())
        st.stop()
    
    pipeline, error_msg = load_pipeline()
    
    if pipeline is None:
        st.error(f"❌ 管道初始化失败: {error_msg}")
        with st.expander("查看详细错误信息", expanded=True):
            st.markdown(get_installation_help())
        st.stop()
    
    from src.utils import convert_to_rgb
    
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
        
        iou_threshold = st.slider(
            "IOU阈值",
            min_value=0.1,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="非极大抑制的IOU阈值"
        )
        
        st.subheader("图像处理")
        enhance_image = st.checkbox(
            "图像增强",
            value=True,
            help="对检测到的车牌区域进行增强处理"
        )
        
        enable_deskew = st.checkbox(
            "倾斜矫正",
            value=True,
            help="启用倾斜车牌自动检测和透视变换矫正"
        )
        
        if enable_deskew:
            deskew_method = st.selectbox(
                "矫正方法",
                options=['auto', 'hough', 'contour'],
                index=0,
                help="""
                - auto: 自动选择最佳方法
                - hough: 基于霍夫变换检测角度
                - contour: 基于轮廓检测角度
                """
            )
            
            output_width = st.slider(
                "输出宽度",
                min_value=100,
                max_value=400,
                value=200,
                step=10,
                help="矫正后车牌图像的宽度"
            )
            
            output_height = st.slider(
                "输出高度",
                min_value=30,
                max_value=150,
                value=60,
                step=5,
                help="矫正后车牌图像的高度"
            )
        
        st.markdown("---")
        
        st.subheader("关于系统")
        st.info("""
        - **检测模型**: YOLOv8
        - **识别模型**: PaddleOCR PP-OCRv4
        - **图像处理**: OpenCV
        - **Web框架**: Streamlit
        """)
        
        if st.button("重置默认设置"):
            confidence_threshold = 0.5
            iou_threshold = 0.45
            enhance_image = True
            st.success("设置已重置")
    
    tab1, tab2 = st.tabs(["📷 图片识别", "🎥 实时摄像头"])
    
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
                        pipeline.update_detection_parameters(
                            confidence_threshold=confidence_threshold,
                            iou_threshold=iou_threshold
                        )
                        
                        result = pipeline.process_image(
                            image_array,
                            save_output=False,
                            return_visualization=True,
                            enable_deskew=enable_deskew if 'enable_deskew' in locals() else True,
                            deskew_output_size=(
                                output_width if 'output_width' in locals() else 200,
                                output_height if 'output_height' in locals() else 60
                            )
                        )
                        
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
                                    help="YOLOv8检测到的车牌区域数量"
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
                                        deskew_info = plate.get('deskew_info', {})
                                        has_corrected = plate.get('corrected_plate') is not None
                                        
                                        if has_corrected:
                                            plate_col1, plate_col2, plate_col3 = st.columns([1, 1, 1])
                                            
                                            with plate_col1:
                                                if plate['plate_crop'] is not None:
                                                    crop_rgb = convert_to_rgb(plate['plate_crop'])
                                                    st.image(
                                                        crop_rgb,
                                                        caption="原始车牌区域",
                                                        use_container_width=True
                                                    )
                                            
                                            with plate_col2:
                                                corrected_plate = plate.get('corrected_plate')
                                                if corrected_plate is not None and corrected_plate.size > 0:
                                                    corrected_rgb = convert_to_rgb(corrected_plate)
                                                    st.image(
                                                        corrected_rgb,
                                                        caption="矫正后车牌",
                                                        use_container_width=True
                                                    )
                                            
                                            with plate_col3:
                                                st.write(f"**识别结果:** `{plate['plate_text']}`")
                                                st.write(f"**检测置信度:** {plate['confidence']['detection']:.2%}")
                                                st.write(f"**识别置信度:** {plate['confidence']['recognition']:.2%}")
                                                
                                                detected_angle = deskew_info.get('detected_angle', 0)
                                                if deskew_info.get('rotation_applied', False):
                                                    st.info(f"🔄 检测到倾斜角度: {detected_angle:.2f}°")
                                                if deskew_info.get('perspective_applied', False):
                                                    st.success("✅ 已应用透视变换矫正")
                                        else:
                                            plate_col1, plate_col2 = st.columns([1, 2])
                                            
                                            with plate_col1:
                                                if plate['plate_crop'] is not None:
                                                    crop_rgb = convert_to_rgb(plate['plate_crop'])
                                                    st.image(
                                                        crop_rgb,
                                                        caption="车牌区域",
                                                        use_container_width=True
                                                    )
                                            
                                            with plate_col2:
                                                st.write(f"**识别结果:** `{plate['plate_text']}`")
                                                st.write(f"**检测置信度:** {plate['confidence']['detection']:.2%}")
                                                st.write(f"**识别置信度:** {plate['confidence']['recognition']:.2%}")
                                                st.write(f"**位置:** {plate['detection_bbox']}")
                                        
                                        if deskew_info:
                                            with st.expander("🔧 矫正详细信息", expanded=False):
                                                st.json(deskew_info)
                            else:
                                st.warning("未能识别到任何车牌文字")
                            
                            with st.expander("🔍 详细处理信息"):
                                st.json({
                                    'processing_time': result['processing_time'],
                                    'num_plates_detected': result['num_plates_detected'],
                                    'num_plates_recognized': result['num_plates_recognized'],
                                    'timestamp': result['timestamp']
                                })
                        else:
                            st.error("图片处理失败")
                            
            except Exception as e:
                st.error(f"处理图片时出错: {str(e)}")
                st.exception(e)
    
    with tab2:
        st.header("实时摄像头识别")
        st.warning("摄像头功能需要摄像头设备可用")
        
        camera_col1, camera_col2 = st.columns([1, 1])
        
        with camera_col1:
            st.subheader("摄像头画面")
            camera_placeholder = st.empty()
        
        with camera_col2:
            st.subheader("识别结果")
            camera_result_placeholder = st.empty()
        
        run_camera = st.checkbox("启用摄像头", value=False)
        
        if run_camera:
            try:
                cap = cv2.VideoCapture(0)
                
                if not cap.isOpened():
                    st.error("无法打开摄像头")
                else:
                    frame_skip = st.slider(
                        "跳帧数",
                        min_value=1,
                        max_value=10,
                        value=3,
                        help="每N帧处理一次，提高性能"
                    )
                    
                    frame_count = 0
                    last_result = None
                    
                    stop_button = st.button("停止")
                    
                    while cap.isOpened() and not stop_button:
                        ret, frame = cap.read()
                        
                        if not ret:
                            break
                        
                        frame_count += 1
                        
                        with camera_col1:
                            frame_rgb = convert_to_rgb(frame)
                            camera_placeholder.image(
                                frame_rgb,
                                channels="RGB",
                                use_container_width=True
                            )
                        
                        if frame_count % frame_skip == 0:
                            pipeline.update_detection_parameters(
                                confidence_threshold=confidence_threshold,
                                iou_threshold=iou_threshold
                            )
                            
                            result = pipeline.process_video_frame(
                                frame,
                                resize_width=640,
                                enable_deskew=enable_deskew if 'enable_deskew' in locals() else True
                            )
                            
                            last_result = result
                            
                            with camera_col2:
                                if result['visualization'] is not None:
                                    viz_rgb = convert_to_rgb(result['visualization'])
                                    camera_result_placeholder.image(
                                        viz_rgb,
                                        channels="RGB",
                                        use_container_width=True
                                    )
                                
                                st.write(f"检测到: {result['num_plates_detected']} 个车牌")
                                if result['plates']:
                                    for i, plate in enumerate(result['plates'], 1):
                                        st.info(f"车牌 {i}: {plate['plate_text']}")
                    
                    cap.release()
                    
            except Exception as e:
                st.error(f"摄像头错误: {str(e)}")
        else:
            camera_placeholder.info("请勾选'启用摄像头'开始")
            camera_result_placeholder.info("识别结果将显示在这里")
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        基于深度学习的车牌识别系统 | YOLOv8 + PaddleOCR + OpenCV + Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
