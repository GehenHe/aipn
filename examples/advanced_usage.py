"""
高级使用示例
展示AIPN框架的高级功能和使用技巧
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

from training import (
    StandardTrainer,
    create_model,
    init_model_from_config,
    ModelRegistry
)
from core.framework import (
    get_dir_response_select_layer,
    plot_s_curve_final_edition
)
from core.analysis import (
    two_way_anova,
    find_pn,
    normalize_all,
    mean_df
)
from utils.path_manager import get_path_manager
from config import get_config


def example_1_custom_model_training():
    """示例1: 自定义模型训练"""
    print("=" * 60)
    print("示例1: 自定义模型训练")
    print("=" * 60)
    
    # 创建模型
    model = create_model('alexnet', pretrained=False, num_classes=10)
    
    # 创建简单的数据集
    class DummyDataset(Dataset):
        def __init__(self, size=100, num_classes=10):
            self.data = torch.randn(size, 3, 224, 224)
            self.labels = torch.randint(0, num_classes, (size,))
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx], self.labels[idx]
    
    train_dataset = DummyDataset(100, 10)
    val_dataset = DummyDataset(20, 10)
    train_loader = DataLoader(train_dataset, batch_size=10)
    val_loader = DataLoader(val_dataset, batch_size=10)
    
    # 创建训练器
    trainer = StandardTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config={
            'learning_rate': 0.01,
            'epochs': 2,
            'use_cuda': torch.cuda.is_available()
        }
    )
    
    print("✅ 训练器创建成功")
    print(f"设备: {trainer.device}")
    
    # 训练一个epoch（示例）
    print("\n训练一个epoch...")
    metrics = trainer.train_epoch(1)
    print(f"训练指标: {metrics}")
    
    # 验证
    print("\n验证模型...")
    val_metrics = trainer.validate(val_loader)
    print(f"验证指标: {val_metrics}")
    
    return trainer


def example_2_config_based_initialization():
    """示例2: 基于配置的模型初始化"""
    print("\n" + "=" * 60)
    print("示例2: 基于配置的模型初始化")
    print("=" * 60)
    
    # 从配置文件读取参数
    config = get_config()
    
    # 创建配置字典
    model_config = {
        'model_name': 'alexnet',
        'pretrained': False,
        'num_classes': config.get('model', {}).get('num_classes', 10),
        'init_weights': {'mean': 0.0, 'std': 0.01}
    }
    
    # 从配置初始化模型
    model = init_model_from_config(model_config)
    print(f"✅ 从配置创建模型: {type(model).__name__}")
    print(f"配置: {model_config}")


def example_3_model_registry():
    """示例3: 使用模型注册表"""
    print("\n" + "=" * 60)
    print("示例3: 使用模型注册表")
    print("=" * 60)
    
    # 列出所有可用模型
    available_models = ModelRegistry.list_models()
    print(f"可用模型: {available_models}")
    
    # 获取模型
    model = ModelRegistry.get('vgg16', pretrained=False, num_classes=10)
    print(f"✅ 获取模型: {type(model).__name__}")
    
    # 注册新模型（示例）
    def create_custom_model(**kwargs):
        """自定义模型创建函数"""
        return nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, kwargs.get('num_classes', 10))
        )
    
    # 注册模型
    ModelRegistry.register('custom', create_custom_model)
    print("✅ 注册自定义模型")
    
    # 使用注册的模型
    custom_model = ModelRegistry.get('custom', num_classes=10)
    print(f"✅ 创建自定义模型: {type(custom_model).__name__}")


def example_4_advanced_analysis():
    """示例4: 高级分析功能"""
    print("\n" + "=" * 60)
    print("示例4: 高级分析功能")
    print("=" * 60)
    
    # 创建模拟数据
    np.random.seed(42)
    data = np.random.randn(200, 100)
    index = [f'cd{i%3}{j:02d}' for i in range(3) for j in range(1, 68)]
    columns = [f'units{i:06d}' for i in range(100)]
    df = pd.DataFrame(data, index=index[:200], columns=columns)
    
    print(f"数据形状: {df.shape}")
    
    # 1. ANOVA分析
    print("\n1. ANOVA分析...")
    selected_units = two_way_anova(df, p_value_for_anova=0.05)
    print(f"   通过ANOVA的单元: {len(selected_units)} 个")
    
    # 2. 查找PN单元
    print("\n2. 查找PN单元...")
    pn_dict = find_pn(df)
    print(f"   找到PN单元: {len(pn_dict)} 个不同的PN值")
    
    # 3. 数据归一化
    print("\n3. 数据归一化...")
    normalized_df = normalize_all(df, dim=0, drop_neg=False)
    print(f"   归一化完成")
    
    # 4. 计算均值
    print("\n4. 计算均值...")
    mean_data = mean_df(df, dim=1, return_std=1)
    if isinstance(mean_data, tuple):
        mean_df_result, std_df = mean_data
        print(f"   均值DataFrame形状: {mean_df_result.shape}")
        print(f"   标准差DataFrame形状: {std_df.shape}")
    else:
        print(f"   均值DataFrame形状: {mean_data.shape}")


def example_5_path_management():
    """示例5: 路径管理"""
    print("\n" + "=" * 60)
    print("示例5: 路径管理")
    print("=" * 60)
    
    path_mgr = get_path_manager()
    
    # 获取各种路径
    data_base = path_mgr.get_data_path('base', create=True)
    model_base = path_mgr.get_model_path('base', create=True)
    output_base = path_mgr.get_output_path('base', create=True)
    
    print(f"数据路径: {data_base}")
    print(f"模型路径: {model_base}")
    print(f"输出路径: {output_base}")
    
    # 获取嵌套路径
    try:
        exp_path = path_mgr.get_data_path('exp_f50_rep10', create=True)
        print(f"实验路径: {exp_path}")
    except KeyError:
        print("⚠️  实验路径未在配置中定义")


def example_6_full_pipeline():
    """示例6: 完整流程示例"""
    print("\n" + "=" * 60)
    print("示例6: 完整流程示例")
    print("=" * 60)
    
    print("完整流程包括:")
    print("1. 模型初始化")
    print("2. 提取神经网络响应")
    print("3. ANOVA分析和PN单元发现")
    print("4. 训练比较器")
    print("5. 心理物理学实验")
    print("6. 生成S曲线")
    
    print("\n💡 提示:")
    print("  - 查看 scripts/run_pipeline.py 了解完整流程")
    print("  - 查看 pipelines/sequential/ 目录了解各步骤实现")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("AIPN 高级使用示例")
    print("=" * 60)
    
    # 示例1: 自定义模型训练
    trainer = example_1_custom_model_training()
    
    # 示例2: 基于配置的模型初始化
    example_2_config_based_initialization()
    
    # 示例3: 使用模型注册表
    example_3_model_registry()
    
    # 示例4: 高级分析功能
    example_4_advanced_analysis()
    
    # 示例5: 路径管理
    example_5_path_management()
    
    # 示例6: 完整流程
    example_6_full_pipeline()
    
    print("\n" + "=" * 60)
    print("✅ 所有高级示例运行完成！")
    print("=" * 60)
    print("\n💡 提示:")
    print("  - 查看 examples/basic_usage.py 了解基础用法")
    print("  - 查看 core/API文档.md 了解完整API")
    print("  - 查看 README.md 了解更多信息")


if __name__ == '__main__':
    main()

