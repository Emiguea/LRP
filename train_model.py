#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
车牌检测模型训练脚本

使用示例:
    # 查看可用预设配置
    python train_model.py --list-presets
    
    # 使用预设配置训练
    python train_model.py --data data.yaml --preset license_plate_high_precision
    
    # 自定义参数训练
    python train_model.py --data data.yaml --preset nano_1280 --epochs 200 --batch-size 8
    
    # 查看训练帮助
    python train_model.py --help
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def list_presets():
    from src.training import LicensePlateTrainer
    
    presets = LicensePlateTrainer.list_presets()
    
    print("=" * 70)
    print("可用预设配置")
    print("=" * 70)
    
    for name, info in presets.items():
        preset_info = LicensePlateTrainer.get_preset_info(name)
        print(f"\n📋 {name}")
        if preset_info and 'description' in preset_info:
            print(f"   描述: {preset_info['description']}")
        print(f"   模型: {info['model']}")
        print(f"   分辨率: {info['imgsz']}x{info['imgsz']}")
        print(f"   Batch Size: {info['batch_size']}")
        print(f"   Epochs: {info['epochs']}")
        print(f"   Mosaic: {info['mosaic']}")
        print(f"   MixUp: {info['mixup']}")
        print(f"   CopyPaste: {info['copy_paste']}")
        print(f"   小目标增强: {'是' if info['small_object_boost'] else '否'}")


def show_help():
    from src.training.trainer import get_training_help
    print(get_training_help())


def main():
    parser = argparse.ArgumentParser(
        description='车牌检测模型训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 列出所有预设配置
  python train_model.py --list-presets
  
  # 使用预设配置训练
  python train_model.py --data data.yaml --preset license_plate_standard
  
  # 自定义参数训练
  python train_model.py --data data.yaml --preset nano_1280 --epochs 200
  
  # 查看详细帮助
  python train_model.py --show-help
        """
    )
    
    parser.add_argument(
        '--list-presets',
        action='store_true',
        help='列出所有可用的预设配置'
    )
    
    parser.add_argument(
        '--show-help',
        action='store_true',
        help='显示详细的训练帮助信息'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        help='数据配置文件路径 (data.yaml)'
    )
    
    parser.add_argument(
        '--preset',
        type=str,
        default='license_plate_standard',
        help='预设配置名称 (默认: license_plate_standard)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        help='预训练模型路径 (可选，默认使用预设配置中的模型)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='runs/train',
        help='输出目录 (默认: runs/train)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        help='训练轮数 (覆盖预设配置)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        help='Batch大小 (覆盖预设配置)'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        help='训练图像尺寸 (覆盖预设配置)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='',
        help='训练设备 (例如: 0, 0,1, cpu)'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=8,
        help='数据加载工作进程数 (默认: 8)'
    )
    
    args = parser.parse_args()
    
    if args.list_presets:
        list_presets()
        return
    
    if args.show_help:
        show_help()
        return
    
    if not args.data:
        print("错误: 必须提供 --data 参数")
        parser.print_help()
        sys.exit(1)
    
    if not os.path.exists(args.data):
        print(f"错误: 数据配置文件不存在: {args.data}")
        sys.exit(1)
    
    try:
        from src.training import run_training, LicensePlateTrainer
        
        preset_info = LicensePlateTrainer.get_preset_info(args.preset)
        if not preset_info:
            from src.training.trainer import PRESET_CONFIGS
            print(f"错误: 预设配置 '{args.preset}' 不存在")
            print(f"可用配置: {list(PRESET_CONFIGS.keys())}")
            sys.exit(1)
        
        print("=" * 70)
        print("车牌检测模型训练")
        print("=" * 70)
        print(f"\n预设配置: {args.preset}")
        if preset_info:
            print(f"描述: {preset_info.get('description', '自定义配置')}")
        print(f"数据配置: {args.data}")
        print(f"输出目录: {args.output_dir}")
        
        if args.epochs:
            print(f"Epochs: {args.epochs} (覆盖预设)")
        if args.batch_size:
            print(f"Batch Size: {args.batch_size} (覆盖预设)")
        if args.imgsz:
            print(f"图像尺寸: {args.imgsz}x{args.imgsz} (覆盖预设)")
        
        print("\n" + "=" * 70)
        print("开始训练...")
        print("=" * 70)
        
        results = run_training(
            data_yaml=args.data,
            preset_name=args.preset,
            model_path=args.model,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz
        )
        
        if results.get('success'):
            print("\n" + "=" * 70)
            print("训练完成!")
            print("=" * 70)
            print(f"训练时长: {results.get('duration_seconds', 0) / 60:.2f} 分钟")
            print(f"配置文件已保存到: {args.output_dir}")
        else:
            print("\n" + "=" * 70)
            print("训练失败!")
            print("=" * 70)
            print(f"错误: {results.get('error', '未知错误')}")
            sys.exit(1)
            
    except ImportError as e:
        print(f"错误: 缺少依赖 - {e}")
        print("\n请安装必要的依赖:")
        print("  pip install ultralytics")
        sys.exit(1)
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
