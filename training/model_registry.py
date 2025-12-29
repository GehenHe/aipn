"""
模型注册机制
统一管理所有模型类型的初始化和加载
"""
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Callable, Optional, Any
from pathlib import Path

# 导入项目模型
try:
    from core.models import HCNN
except ImportError:
    try:
        from model import HCNN
    except ImportError:
        HCNN = None


class ModelRegistry:
    """模型注册表，管理所有可用的模型类型"""
    
    _models: Dict[str, Callable] = {}
    _model_configs: Dict[str, Dict[str, Any]] = {}
    
    @classmethod
    def register(cls, name: str, model_factory: Callable, config: Optional[Dict[str, Any]] = None):
        """
        注册模型
        
        Args:
            name: 模型名称（如 'alexnet', 'vgg16', 'hcnn'）
            model_factory: 模型工厂函数，接受配置参数并返回模型
            config: 模型默认配置
        """
        cls._models[name] = model_factory
        if config:
            cls._model_configs[name] = config
    
    @classmethod
    def get(cls, name: str, **kwargs) -> nn.Module:
        """
        获取模型实例
        
        Args:
            name: 模型名称
            **kwargs: 传递给模型工厂函数的参数
            
        Returns:
            模型实例
        """
        if name not in cls._models:
            raise ValueError(f"模型 '{name}' 未注册。可用模型: {list(cls._models.keys())}")
        
        return cls._models[name](**kwargs)
    
    @classmethod
    def list_models(cls) -> list:
        """列出所有已注册的模型"""
        return list(cls._models.keys())
    
    @classmethod
    def get_config(cls, name: str) -> Optional[Dict[str, Any]]:
        """获取模型的默认配置"""
        return cls._model_configs.get(name)


# 模型工厂函数
def create_alexnet(pretrained: bool = False, num_classes: int = 1000, **kwargs) -> nn.Module:
    """创建AlexNet模型"""
    model = models.alexnet(pretrained=pretrained, num_classes=num_classes)
    return model


def create_vgg(version: str = '16', pretrained: bool = False, num_classes: int = 1000, **kwargs) -> nn.Module:
    """创建VGG模型"""
    vgg_models = {
        '11': models.vgg11,
        '13': models.vgg13,
        '16': models.vgg16,
        '19': models.vgg19,
    }
    if version not in vgg_models:
        raise ValueError(f"不支持的VGG版本: {version}。支持: {list(vgg_models.keys())}")
    
    model = vgg_models[version](pretrained=pretrained, num_classes=num_classes)
    return model


def create_hcnn(**kwargs) -> nn.Module:
    """创建HCNN模型"""
    if HCNN is None:
        raise ImportError("无法导入HCNN模型")
    return HCNN()


def create_densenet(version: str = '121', pretrained: bool = True, **kwargs) -> nn.Module:
    """创建DenseNet模型"""
    densenet_models = {
        '121': models.densenet121,
        '169': models.densenet169,
        '201': models.densenet201,
    }
    if version not in densenet_models:
        raise ValueError(f"不支持的DenseNet版本: {version}")
    
    model = densenet_models[version](pretrained=pretrained)
    return model


def init_model_weights(model: nn.Module, mean: float = 0.0, std: float = 0.01, 
                       freeze: bool = False) -> nn.Module:
    """
    初始化模型权重
    
    Args:
        model: 模型实例
        mean: 权重均值
        std: 权重标准差
        freeze: 是否冻结权重（不更新）
        
    Returns:
        初始化后的模型
    """
    for layer in model.features:
        if isinstance(layer, nn.Conv2d):
            layer.weight.data.normal_(mean, std)
            layer.weight.requires_grad_(requires_grad=not freeze)
            if layer.bias is not None:
                layer.bias.data.normal_(mean, std)
                layer.bias.requires_grad_(requires_grad=not freeze)
    return model


# 注册默认模型
ModelRegistry.register('alexnet', create_alexnet, {'pretrained': False, 'num_classes': 1000})
ModelRegistry.register('vgg11', lambda **kwargs: create_vgg(version='11', **kwargs))
ModelRegistry.register('vgg13', lambda **kwargs: create_vgg(version='13', **kwargs))
ModelRegistry.register('vgg16', lambda **kwargs: create_vgg(version='16', **kwargs))
ModelRegistry.register('vgg19', lambda **kwargs: create_vgg(version='19', **kwargs))
ModelRegistry.register('hcnn', create_hcnn)
ModelRegistry.register('densenet121', lambda **kwargs: create_densenet(version='121', **kwargs))


# 便捷函数
def get_model(name: str, **kwargs) -> nn.Module:
    """
    获取模型实例的便捷函数
    
    Args:
        name: 模型名称
        **kwargs: 模型参数
        
    Returns:
        模型实例
    """
    return ModelRegistry.get(name, **kwargs)


def register_model(name: str, model_factory: Callable, config: Optional[Dict[str, Any]] = None):
    """
    注册模型的便捷函数
    
    Args:
        name: 模型名称
        model_factory: 模型工厂函数
        config: 模型默认配置
    """
    ModelRegistry.register(name, model_factory, config)

