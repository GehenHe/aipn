"""
配置模块
"""
import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_name: str = 'config.yaml') -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_name: 配置文件名
        
    Returns:
        配置字典
    """
    config_dir = Path(__file__).parent
    config_file = config_dir / config_name
    
    if not config_file.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_file}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def get_config(key: str = None, config_name: str = 'config.yaml') -> Any:
    """
    获取配置值
    
    Args:
        key: 配置键，支持点号分隔（如 'model.num_classes'），如果为None则返回整个配置
        config_name: 配置文件名
        
    Returns:
        配置值
    """
    config = load_config(config_name)
    
    if key is None:
        return config
    
    keys = key.split('.')
    value = config
    for k in keys:
        if isinstance(value, dict) and k in value:
            value = value[k]
        else:
            raise KeyError(f"配置键 '{key}' 不存在")
    
    return value

