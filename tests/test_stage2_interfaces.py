"""
阶段二新接口测试脚本
全面测试统一训练接口和模型注册机制
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 70)
print("阶段二新接口测试")
print("=" * 70)

test_results = {
    'passed': [],
    'failed': [],
    'warnings': []
}

def test_result(name, passed, message=""):
    """记录测试结果"""
    if passed:
        print(f"✅ {name}: {message}")
        test_results['passed'].append(name)
    else:
        print(f"❌ {name}: {message}")
        test_results['failed'].append(f"{name}: {message}")

def test_warning(name, message):
    """记录警告"""
    print(f"⚠️  {name}: {message}")
    test_results['warnings'].append(f"{name}: {message}")

# 测试1: 模型注册机制
print("\n" + "=" * 70)
print("测试1: 模型注册机制")
print("=" * 70)

try:
    from training import ModelRegistry
    
    # 测试列出模型
    models = ModelRegistry.list_models()
    test_result("列出模型", len(models) > 0, f"找到 {len(models)} 个模型: {models}")
    
    # 测试获取模型
    try:
        model = ModelRegistry.get('alexnet', pretrained=False, num_classes=10)
        test_result("获取AlexNet模型", isinstance(model, nn.Module), f"模型类型: {type(model).__name__}")
    except Exception as e:
        test_result("获取AlexNet模型", False, str(e))
    
    # 测试获取不存在的模型
    try:
        ModelRegistry.get('nonexistent_model')
        test_result("获取不存在模型", False, "应该抛出异常但没有")
    except ValueError:
        test_result("获取不存在模型", True, "正确抛出异常")
    except Exception as e:
        test_result("获取不存在模型", False, f"抛出错误异常: {e}")
        
except Exception as e:
    test_result("模型注册机制导入", False, str(e))

# 测试2: 模型创建函数
print("\n" + "=" * 70)
print("测试2: 模型创建函数")
print("=" * 70)

try:
    from training import create_model, init_model_from_config
    
    # 测试 create_model
    try:
        model1 = create_model('alexnet', pretrained=False, num_classes=10)
        test_result("create_model - AlexNet", isinstance(model1, nn.Module), 
                   f"成功创建 {type(model1).__name__}")
    except Exception as e:
        test_result("create_model - AlexNet", False, str(e))
    
    # 测试 create_model with init_weights
    try:
        model2 = create_model('vgg16', pretrained=False, num_classes=10,
                             init_weights={'mean': 0.0, 'std': 0.01})
        test_result("create_model - 自定义初始化", isinstance(model2, nn.Module),
                   f"成功创建 {type(model2).__name__}")
    except Exception as e:
        test_result("create_model - 自定义初始化", False, str(e))
    
    # 测试 init_model_from_config
    try:
        config = {
            'model_name': 'alexnet',
            'pretrained': False,
            'num_classes': 10,
            'init_weights': {'mean': 0.0, 'std': 0.01}
        }
        model3 = init_model_from_config(config)
        test_result("init_model_from_config", isinstance(model3, nn.Module),
                   f"成功从配置创建 {type(model3).__name__}")
    except Exception as e:
        test_result("init_model_from_config", False, str(e))
        
except Exception as e:
    test_result("模型创建函数导入", False, str(e))

# 测试3: 兼容旧接口
print("\n" + "=" * 70)
print("测试3: 兼容旧接口")
print("=" * 70)

try:
    from training import init_flow_models
    
    # 测试旧格式（列表）
    try:
        task_old = ['vgg16', 'pre', '0.01', 'ly12']
        model_old = init_flow_models(task_old)
        test_result("init_flow_models - 旧格式", isinstance(model_old, nn.Module),
                   f"成功创建 {type(model_old).__name__}")
    except Exception as e:
        test_result("init_flow_models - 旧格式", False, str(e))
    
    # 测试新格式（字典）
    try:
        task_new = {
            'model_name': 'alexnet',
            'pretrained': False,
            'num_classes': 10
        }
        model_new = init_flow_models(task_new)
        test_result("init_flow_models - 新格式", isinstance(model_new, nn.Module),
                   f"成功创建 {type(model_new).__name__}")
    except Exception as e:
        test_result("init_flow_models - 新格式", False, str(e))
        
except Exception as e:
    test_result("兼容旧接口导入", False, str(e))

# 测试4: 训练器接口
print("\n" + "=" * 70)
print("测试4: 训练器接口")
print("=" * 70)

try:
    from training import BaseTrainer, StandardTrainer, TrainerRegistry
    
    # 测试训练器注册表
    try:
        trainers = TrainerRegistry.list_trainers()
        test_result("列出训练器", len(trainers) > 0, f"找到 {len(trainers)} 个训练器: {trainers}")
    except Exception as e:
        test_result("列出训练器", False, str(e))
    
    # 测试获取训练器
    try:
        trainer_class = TrainerRegistry.get('standard')
        test_result("获取训练器类", trainer_class == StandardTrainer,
                   f"成功获取 {trainer_class.__name__}")
    except Exception as e:
        test_result("获取训练器类", False, str(e))
    
    # 创建简单的测试数据集
    class DummyDataset(Dataset):
        def __init__(self, size=100, num_classes=10):
            self.data = torch.randn(size, 3, 224, 224)
            self.labels = torch.randint(0, num_classes, (size,))
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx], self.labels[idx]
    
    # 测试训练器初始化
    try:
        model = create_model('alexnet', pretrained=False, num_classes=10)
        train_dataset = DummyDataset(100, 10)
        val_dataset = DummyDataset(20, 10)
        train_loader = DataLoader(train_dataset, batch_size=10)
        val_loader = DataLoader(val_dataset, batch_size=10)
        
        trainer = StandardTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config={'learning_rate': 0.01, 'epochs': 2}
        )
        test_result("训练器初始化", isinstance(trainer, BaseTrainer),
                   f"成功创建 {type(trainer).__name__}")
    except Exception as e:
        test_result("训练器初始化", False, str(e))
        test_warning("训练器初始化", f"可能需要CUDA或其他依赖: {e}")
    
    # 测试训练一个epoch（如果初始化成功）
    if '训练器初始化' in test_results['passed']:
        try:
            metrics = trainer.train_epoch(1)
            test_result("训练一个epoch", 'loss' in metrics and 'acc' in metrics,
                       f"返回指标: {list(metrics.keys())}")
        except Exception as e:
            test_result("训练一个epoch", False, str(e))
        
        # 测试验证
        try:
            val_metrics = trainer.validate(val_loader)
            test_result("验证模型", 'loss' in val_metrics and 'acc' in val_metrics,
                       f"返回指标: {list(val_metrics.keys())}")
        except Exception as e:
            test_result("验证模型", False, str(e))
    
except Exception as e:
    test_result("训练器接口导入", False, str(e))

# 测试5: 模型加载
print("\n" + "=" * 70)
print("测试5: 模型加载功能")
print("=" * 70)

try:
    from training import load_model_from_checkpoint
    
    # 测试保存和加载（如果可能）
    try:
        model = create_model('alexnet', pretrained=False, num_classes=10)
        # 创建一个临时检查点
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
            temp_path = f.name
            torch.save(model.state_dict(), temp_path)
        
        # 测试加载
        loaded_model = load_model_from_checkpoint('alexnet', temp_path, num_classes=10)
        test_result("从检查点加载模型", isinstance(loaded_model, nn.Module),
                   f"成功加载 {type(loaded_model).__name__}")
        
        # 清理
        os.unlink(temp_path)
    except Exception as e:
        test_result("从检查点加载模型", False, str(e))
        test_warning("从检查点加载模型", f"可能需要特定环境: {e}")
        
except Exception as e:
    test_result("模型加载功能导入", False, str(e))

# 测试6: 配置系统集成
print("\n" + "=" * 70)
print("测试6: 配置系统集成")
print("=" * 70)

try:
    from config import get_config
    
    # 测试从配置获取训练参数
    try:
        config = get_config('training')
        test_result("从配置获取训练参数", isinstance(config, dict),
                   f"获取配置: {list(config.keys())[:5]}...")
    except Exception as e:
        test_result("从配置获取训练参数", False, str(e))
        test_warning("从配置获取训练参数", "配置系统可能未正确设置")
    
    # 测试训练器使用配置
    try:
        model = create_model('alexnet', pretrained=False, num_classes=10)
        train_dataset = DummyDataset(50, 10)
        train_loader = DataLoader(train_dataset, batch_size=10)
        
        # 尝试从配置创建训练器
        trainer = StandardTrainer(
            model=model,
            train_loader=train_loader,
            config=None  # 应该从配置文件读取
        )
        test_result("训练器使用配置", hasattr(trainer, 'config'),
                   f"配置已加载: {trainer.config.get('learning_rate', 'N/A')}")
    except Exception as e:
        test_result("训练器使用配置", False, str(e))
        test_warning("训练器使用配置", f"可能需要特定环境: {e}")
        
except Exception as e:
    test_result("配置系统集成", False, str(e))

# 测试7: 设备管理
print("\n" + "=" * 70)
print("测试7: 设备管理")
print("=" * 70)

try:
    model = create_model('alexnet', pretrained=False, num_classes=10)
    train_dataset = DummyDataset(50, 10)
    train_loader = DataLoader(train_dataset, batch_size=10)
    
    # 测试CPU模式
    try:
        trainer_cpu = StandardTrainer(
            model=model,
            train_loader=train_loader,
            config={'use_cuda': False}
        )
        test_result("CPU模式", trainer_cpu.device.type == 'cpu',
                   f"设备: {trainer_cpu.device}")
    except Exception as e:
        test_result("CPU模式", False, str(e))
    
    # 测试CUDA模式（如果可用）
    if torch.cuda.is_available():
        try:
            trainer_cuda = StandardTrainer(
                model=model,
                train_loader=train_loader,
                config={'use_cuda': True}
            )
            test_result("CUDA模式", trainer_cuda.device.type == 'cuda',
                       f"设备: {trainer_cuda.device}")
        except Exception as e:
            test_result("CUDA模式", False, str(e))
    else:
        test_warning("CUDA模式", "CUDA不可用，跳过测试")
        
except Exception as e:
    test_result("设备管理", False, str(e))

# 总结
print("\n" + "=" * 70)
print("测试总结")
print("=" * 70)

print(f"\n✅ 通过: {len(test_results['passed'])} 项")
print(f"⚠️  警告: {len(test_results['warnings'])} 项")
print(f"❌ 失败: {len(test_results['failed'])} 项")

if test_results['passed']:
    print("\n通过的测试:")
    for item in test_results['passed'][:10]:
        print(f"  ✅ {item}")

if test_results['warnings']:
    print("\n警告（通常不影响功能）:")
    for item in test_results['warnings'][:10]:
        print(f"  ⚠️  {item}")

if test_results['failed']:
    print("\n失败的测试:")
    for item in test_results['failed']:
        print(f"  ❌ {item}")

print("\n" + "=" * 70)
if len(test_results['failed']) == 0:
    print("✅ 所有关键测试通过！新接口工作正常。")
elif len(test_results['failed']) <= 2:
    print("⚠️  大部分测试通过，少数失败可能是环境问题。")
else:
    print("❌ 部分测试失败，请检查上述错误。")
print("=" * 70)

