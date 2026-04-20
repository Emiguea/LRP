import argparse
import os
import sys

from src import LicensePlatePipeline
from src.utils import Config


def parse_args():
    parser = argparse.ArgumentParser(
        description='车牌识别系统 - 基于YOLOv8和PaddleOCR',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  python main.py --image path/to/image.jpg
  python main.py --image path/to/image.jpg --save-output
  python main.py --image path/to/image.jpg --confidence 0.6
  python main.py --image path/to/image.jpg --device cuda
        '''
    )
    
    parser.add_argument(
        '--image', '-i',
        type=str,
        required=True,
        help='输入图片路径'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=os.path.join('config', 'config.yaml'),
        help='配置文件路径 (默认: config/config.yaml)'
    )
    
    parser.add_argument(
        '--confidence', '-conf',
        type=float,
        default=0.5,
        help='检测置信度阈值 (默认: 0.5)'
    )
    
    parser.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='IOU阈值 (默认: 0.45)'
    )
    
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'cuda:0', 'cuda:1'],
        help='运行设备 (默认: cpu)'
    )
    
    parser.add_argument(
        '--save-output', '-s',
        action='store_true',
        help='保存输出结果'
    )
    
    parser.add_argument(
        '--no-enhance',
        action='store_true',
        help='不进行图像增强'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='显示详细信息'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    if not os.path.exists(args.image):
        print(f"错误: 图片文件不存在: {args.image}")
        sys.exit(1)
    
    print("=" * 60)
    print("车牌识别系统")
    print("=" * 60)
    print(f"输入图片: {args.image}")
    print(f"置信度阈值: {args.confidence}")
    print(f"IOU阈值: {args.iou}")
    print(f"运行设备: {args.device}")
    print(f"保存输出: {'是' if args.save_output else '否'}")
    print(f"图像增强: {'否' if args.no_enhance else '是'}")
    print("-" * 60)
    
    try:
        print("\n正在初始化识别系统...")
        
        pipeline = LicensePlatePipeline(
            config_path=args.config,
            confidence_threshold=args.confidence,
            device=args.device
        )
        
        pipeline.update_detection_parameters(
            confidence_threshold=args.confidence,
            iou_threshold=args.iou
        )
        
        if args.verbose:
            print("\n系统信息:")
            info = pipeline.get_pipeline_info()
            print(f"  检测器: {info['detector']}")
            print(f"  识别器: {info['recognizer']}")
        
        print("\n正在处理图片...")
        
        result = pipeline.process_image_from_file(
            args.image,
            save_output=args.save_output,
            return_visualization=True
        )
        
        if result['success']:
            print("\n" + "=" * 60)
            print("识别结果")
            print("=" * 60)
            
            print(f"\n检测到的车牌数量: {result['num_plates_detected']}")
            print(f"识别成功的车牌数量: {result['num_plates_recognized']}")
            print(f"总处理时间: {result['processing_time']['total_formatted']}")
            
            if result['plates']:
                print("\n" + "-" * 60)
                print("识别到的车牌:")
                print("-" * 60)
                
                for i, plate in enumerate(result['plates'], 1):
                    print(f"\n车牌 {i}:")
                    print(f"  识别结果: {plate['plate_text']}")
                    print(f"  检测置信度: {plate['confidence']['detection']:.2%}")
                    print(f"  识别置信度: {plate['confidence']['recognition']:.2%}")
                    print(f"  位置: {plate['detection_bbox']}")
            else:
                print("\n警告: 未能识别到任何车牌文字")
            
            if args.save_output:
                output_dir = pipeline.output_config.get('output_dir', 'outputs')
                print(f"\n输出已保存到: {os.path.abspath(output_dir)}")
            
            if args.verbose:
                print("\n" + "-" * 60)
                print("详细处理信息:")
                print(f"  检测时间: {result['processing_time']['detection_formatted']}")
                print(f"  识别时间: {result['processing_time']['recognition_formatted']}")
                print(f"  时间戳: {result['timestamp']}")
            
            print("\n" + "=" * 60)
            print("处理完成!")
            print("=" * 60)
            
        else:
            print("\n错误: 图片处理失败")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n错误: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
