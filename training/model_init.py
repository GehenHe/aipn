"""
统一模型初始化模块
提供统一的模型初始化接口，整合所有模型初始化逻辑
"""
import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Union
from .model_registry import ModelRegistry, init_model_weights


def create_model(model_name: str,
                 pretrained: bool = False,
                 num_classes: int = 1000,
                 init_weights: Optional[Dict[str, float]] = None,
                 freeze_features: bool = False,
                 **kwargs) -> nn.Module:
    """
    创建并初始化模型
    
    Args:
        model_name: 模型名称（如 'alexnet', 'vgg16', 'hcnn'）
        pretrained: 是否使用预训练权重
        num_classes: 输出类别数
        init_weights: 权重初始化参数 {'mean': 0.0, 'std': 0.01}
        freeze_features: 是否冻结特征提取层
        **kwargs: 其他模型参数
        
    Returns:
        初始化后的模型
        
    Examples:
        >>> # 创建预训练的AlexNet
        >>> model = create_model('alexnet', pretrained=True, num_classes=10)
        
        >>> # 创建自定义初始化的VGG16
        >>> model = create_model('vgg16', pretrained=False, num_classes=100,
        ...                      init_weights={'mean': 0.0, 'std': 0.01})
    """
    # 从注册表获取模型
    model = ModelRegistry.get(model_name, pretrained=pretrained, num_classes=num_classes, **kwargs)
    
    # 如果指定了自定义权重初始化
    if init_weights and not pretrained:
        mean = init_weights.get('mean', 0.0)
        std = init_weights.get('std', 0.01)
        model = init_model_weights(model, mean=mean, std=std, freeze=freeze_features)
    
    # 如果冻结特征层
    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False
    
    return model


def load_model_from_checkpoint(model_name: str,
                               checkpoint_path: str,
                               num_classes: Optional[int] = None,
                               **kwargs) -> nn.Module:
    """
    从检查点加载模型
    
    Args:
        model_name: 模型名称
        checkpoint_path: 检查点文件路径
        num_classes: 输出类别数（如果与检查点不同）
        **kwargs: 其他模型参数
        
    Returns:
        加载后的模型
    """
    # 创建模型
    model = ModelRegistry.get(model_name, num_classes=num_classes or 1000, **kwargs)
    
    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 处理不同的检查点格式
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # 加载状态字典
    try:
        model.load_state_dict(state_dict, strict=False)
    except Exception as e:
        print(f"警告: 加载模型权重时出现问题: {e}")
        print("尝试部分加载...")
        model.load_state_dict(state_dict, strict=False)
    
    return model


def init_model_from_config(config: Dict[str, Any]) -> nn.Module:
    """
    从配置字典初始化模型
    
    Args:
        config: 配置字典，包含模型参数
        
    Returns:
        初始化后的模型
        
    Example:
        >>> config = {
        ...     'model_name': 'alexnet',
        ...     'pretrained': True,
        ...     'num_classes': 10,
        ...     'init_weights': {'mean': 0.0, 'std': 0.01}
        ... }
        >>> model = init_model_from_config(config)
    """
    model_name = config.get('model_name', 'alexnet')
    pretrained = config.get('pretrained', False)
    num_classes = config.get('num_classes', 1000)
    init_weights = config.get('init_weights')
    freeze_features = config.get('freeze_features', False)
    
    return create_model(
        model_name=model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        init_weights=init_weights,
        freeze_features=freeze_features,
        **{k: v for k, v in config.items() 
           if k not in ['model_name', 'pretrained', 'num_classes', 'init_weights', 'freeze_features']}
    )


# 兼容旧接口的函数
def init_flow_models(task: Union[list, Dict[str, Any]]) -> nn.Module:
    """
    兼容旧的 init_flow 函数接口
    
    Args:
        task: 任务配置，可以是列表或字典
            - 列表格式: ['vgg16', 'pre', '0.01', 'ly12']
            - 字典格式: {'model': 'vgg16', 'pretrained': True, ...}
            
    Returns:
        初始化后的模型
    """
    if isinstance(task, list):
        # 旧格式: ['vgg16', 'pre', '0.01', 'ly12']
        model_type = task[0]
        pretrain_flag = task[1] == 'pre'
        std_value = float(task[2]) if len(task) > 2 else 0.01
        layer_info = task[3] if len(task) > 3 else 'ly12'
        
        # 映射模型类型
        model_name_map = {
            'vgg': 'vgg16',  # 默认vgg16
            'vgg11': 'vgg11',
            'vgg13': 'vgg13',
            'vgg16': 'vgg16',
            'vgg19': 'vgg19',
            'alex': 'alexnet',
            'hcnn': 'hcnn',
        }
        
        model_name = model_name_map.get(model_type, model_type)
        
        if pretrain_flag:
            model = create_model(model_name, pretrained=True)
        else:
            model = create_model(
                model_name,
                pretrained=False,
                init_weights={'mean': 0.0, 'std': std_value}
            )
    else:
        # 新格式: 字典
        model = init_model_from_config(task)
    
    return model

