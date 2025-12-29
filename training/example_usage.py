"""
训练模块使用示例
展示如何使用新的统一训练接口
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader
from training import (
    create_model,
    StandardTrainer,
    ModelRegistry,
    init_model_from_config
)

# 示例1: 创建模型
print("=" * 60)
print("示例1: 创建模型")
print("=" * 60)

# 方式1: 使用 create_model 函数
model1 = create_model('alexnet', pretrained=False, num_classes=10)
print(f"✅ 创建模型: {type(model1).__name__}")

# 方式2: 使用模型注册表
model2 = ModelRegistry.get('vgg16', pretrained=False, num_classes=10)
print(f"✅ 创建模型: {type(model2).__name__}")

# 方式3: 使用配置字典
config = {
    'model_name': 'alexnet',
    'pretrained': False,
    'num_classes': 10,
    'init_weights': {'mean': 0.0, 'std': 0.01}
}
model3 = init_model_from_config(config)
print(f"✅ 从配置创建模型: {type(model3).__name__}")

# 示例2: 使用训练器（需要数据加载器）
print("\n" + "=" * 60)
print("示例2: 使用训练器")
print("=" * 60)

# 注意：这里只是示例，实际使用时需要提供真实的数据加载器
# train_loader = DataLoader(...)
# val_loader = DataLoader(...)
# 
# trainer = StandardTrainer(
#     model=model1,
#     train_loader=train_loader,
#     val_loader=val_loader,
#     config={'learning_rate': 0.01, 'epochs': 10}
# )
# 
# history = trainer.train(save_path='./checkpoints')
# print("✅ 训练完成")

print("⚠️  需要提供数据加载器才能实际训练")

# 示例3: 列出所有可用模型
print("\n" + "=" * 60)
print("示例3: 列出所有可用模型")
print("=" * 60)
print(f"可用模型: {ModelRegistry.list_models()}")

print("\n" + "=" * 60)
print("✅ 所有示例运行成功！")
print("=" * 60)

