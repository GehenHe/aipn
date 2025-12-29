"""
基础使用示例
展示如何使用AIPN框架进行基本的PN单元分析
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torchvision.models as models
from core.framework import get_dir_response_select_layer
from core.analysis import two_way_anova, find_pn, normalize_all
from training import create_model
from utils.path_manager import get_path_manager
from config import get_config


def example_1_create_model():
    """示例1: 创建模型"""
    print("=" * 60)
    print("示例1: 创建模型")
    print("=" * 60)
    
    # 方式1: 使用create_model函数
    model = create_model('alexnet', pretrained=False, num_classes=10)
    print(f"✅ 创建模型: {type(model).__name__}")
    
    # 方式2: 使用预训练模型
    model_pretrained = create_model('vgg16', pretrained=True, num_classes=10)
    print(f"✅ 创建预训练模型: {type(model_pretrained).__name__}")
    
    return model


def example_2_extract_responses(model):
    """示例2: 提取神经网络响应"""
    print("\n" + "=" * 60)
    print("示例2: 提取神经网络响应")
    print("=" * 60)
    
    # 获取路径管理器
    path_mgr = get_path_manager()
    
    # 获取数据路径（需要根据实际情况配置）
    data_path = path_mgr.get_data_path('base', create=False)
    
    print(f"数据路径: {data_path}")
    print("⚠️  注意: 需要确保数据路径已正确配置")
    
    # 提取响应的示例代码（需要实际数据）
    # responses = get_dir_response_select_layer(
    #     model=model,
    #     data_path=data_path,
    #     set_layer_want=12,
    #     groups=['cd0', 'cd1', 'cd2']
    # )
    # print(f"✅ 提取响应完成，形状: {responses.shape}")
    
    print("💡 提示: 取消注释上面的代码并提供实际数据路径即可运行")


def example_3_find_pn_units():
    """示例3: 查找PN单元"""
    print("\n" + "=" * 60)
    print("示例3: 查找PN单元")
    print("=" * 60)
    
    # 假设我们已经有了响应数据
    # 这里使用模拟数据演示
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    np.random.seed(42)
    data = np.random.randn(100, 50)  # 100个样本，50个单元
    index = [f'cd{i%3}{j:02d}' for i in range(3) for j in range(1, 35)]
    columns = [f'units{i:06d}' for i in range(50)]
    df = pd.DataFrame(data, index=index[:100], columns=columns)
    
    print(f"数据形状: {df.shape}")
    
    # ANOVA分析
    print("\n执行ANOVA分析...")
    selected_units = two_way_anova(df, p_value_for_anova=0.05)
    print(f"✅ 通过ANOVA的单元数: {len(selected_units)}")
    
    # 查找PN单元
    print("\n查找PN单元...")
    pn_dict = find_pn(df)
    print(f"✅ 找到PN单元: {len(pn_dict)} 个不同的PN值")
    for pn, units in list(pn_dict.items())[:5]:
        print(f"  PN={pn}: {len(units)} 个单元")
    
    return df


def example_4_normalize_data(df):
    """示例4: 数据归一化"""
    print("\n" + "=" * 60)
    print("示例4: 数据归一化")
    print("=" * 60)
    
    # 归一化数据
    normalized_df = normalize_all(df, dim=0, drop_neg=False)
    print(f"✅ 归一化完成，形状: {normalized_df.shape}")
    print(f"数据范围: [{normalized_df.min().min():.3f}, {normalized_df.max().max():.3f}]")


def example_5_use_config():
    """示例5: 使用配置系统"""
    print("\n" + "=" * 60)
    print("示例5: 使用配置系统")
    print("=" * 60)
    
    # 获取配置
    config = get_config()
    
    # 读取模型配置
    num_classes = config.get('model', {}).get('num_classes', 10)
    default_layer = config.get('model', {}).get('default_layer', 12)
    print(f"模型配置:")
    print(f"  num_classes: {num_classes}")
    print(f"  default_layer: {default_layer}")
    
    # 读取训练配置
    batch_size = config.get('training', {}).get('batch_size', 40)
    learning_rate = config.get('training', {}).get('learning_rate', 0.01)
    print(f"\n训练配置:")
    print(f"  batch_size: {batch_size}")
    print(f"  learning_rate: {learning_rate}")
    
    # 使用路径管理器
    path_mgr = get_path_manager()
    data_path = path_mgr.get_data_path('base')
    print(f"\n路径配置:")
    print(f"  data_path: {data_path}")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("AIPN 基础使用示例")
    print("=" * 60)
    
    # 示例1: 创建模型
    model = example_1_create_model()
    
    # 示例2: 提取响应（需要实际数据）
    example_2_extract_responses(model)
    
    # 示例3: 查找PN单元
    df = example_3_find_pn_units()
    
    # 示例4: 数据归一化
    example_4_normalize_data(df)
    
    # 示例5: 使用配置系统
    example_5_use_config()
    
    print("\n" + "=" * 60)
    print("✅ 所有示例运行完成！")
    print("=" * 60)
    print("\n💡 提示:")
    print("  - 查看 examples/advanced_usage.py 了解高级用法")
    print("  - 查看 core/API文档.md 了解完整API")
    print("  - 查看 README.md 了解更多信息")


if __name__ == '__main__':
    main()

