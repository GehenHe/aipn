"""
路径管理模块
用于统一管理项目中的所有路径，支持环境变量替换和配置化
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Optional
import re


class PathManager:
    """路径管理器，负责加载和解析路径配置"""
    
    def __init__(self, config_dir: Optional[str] = None):
        """
        初始化路径管理器
        
        Args:
            config_dir: 配置文件目录，默认为当前文件所在目录的父目录下的config
        """
        if config_dir is None:
            # 默认使用 aipn/config/ 目录
            current_file = Path(__file__).resolve()
            config_dir = current_file.parent.parent / 'config'
        
        self.config_dir = Path(config_dir)
        self.paths_config = self._load_paths_config()
        self._resolved_paths: Dict[str, str] = {}
    
    def _load_paths_config(self) -> Dict:
        """加载路径配置文件"""
        paths_file = self.config_dir / 'paths.yaml'
        if not paths_file.exists():
            raise FileNotFoundError(
                f"路径配置文件不存在: {paths_file}\n"
                f"请创建配置文件或检查配置目录: {self.config_dir}"
            )
        
        with open(paths_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def _resolve_env_vars(self, path_str: str) -> str:
        """
        解析环境变量，支持 ${VAR} 和 ${VAR:-default} 格式
        
        Args:
            path_str: 包含环境变量的路径字符串
            
        Returns:
            解析后的路径字符串
        """
        def replace_env(match):
            var_expr = match.group(1)
            if ':-' in var_expr:
                var_name, default = var_expr.split(':-', 1)
                return os.environ.get(var_name, default)
            else:
                return os.environ.get(var_expr, match.group(0))
        
        # 匹配 ${VAR} 或 ${VAR:-default} 格式
        pattern = r'\$\{([^}]+)\}'
        return re.sub(pattern, replace_env, path_str)
    
    def _resolve_path(self, path_config: Dict, key_path: str = '') -> Dict[str, str]:
        """
        递归解析路径配置
        
        Args:
            path_config: 路径配置字典
            key_path: 当前键的路径（用于嵌套访问）
            
        Returns:
            解析后的路径字典
        """
        resolved = {}
        for key, value in path_config.items():
            current_key = f"{key_path}.{key}" if key_path else key
            
            if isinstance(value, dict):
                # 递归处理嵌套字典
                resolved.update(self._resolve_path(value, current_key))
            elif isinstance(value, str):
                # 解析环境变量并转换为绝对路径
                resolved_path = self._resolve_env_vars(value)
                # 如果是相对路径，转换为基于项目根目录的绝对路径
                if not os.path.isabs(resolved_path):
                    project_root = Path(__file__).parent.parent.parent
                    resolved_path = str(project_root / resolved_path)
                resolved[current_key] = resolved_path
            else:
                resolved[current_key] = value
        
        return resolved
    
    def get(self, key: str, create: bool = False) -> str:
        """
        获取路径
        
        Args:
            key: 路径键，支持点号分隔的嵌套键（如 'data.base'）
            create: 如果路径不存在是否创建目录
            
        Returns:
            解析后的路径字符串
        """
        # 检查缓存
        if key in self._resolved_paths:
            path = self._resolved_paths[key]
        else:
            # 解析所有路径
            all_paths = self._resolve_path(self.paths_config)
            if key not in all_paths:
                raise KeyError(
                    f"路径键 '{key}' 不存在。\n"
                    f"可用的键: {list(all_paths.keys())}"
                )
            path = all_paths[key]
            self._resolved_paths[key] = path
        
        # 如果需要创建目录
        if create:
            Path(path).mkdir(parents=True, exist_ok=True)
        
        return path
    
    def get_data_path(self, subkey: str = 'base', create: bool = False) -> str:
        """获取数据路径的便捷方法"""
        return self.get(f'data.{subkey}', create=create)
    
    def get_model_path(self, subkey: str = 'base', create: bool = False) -> str:
        """获取模型路径的便捷方法"""
        return self.get(f'models.{subkey}', create=create)
    
    def get_output_path(self, subkey: str = 'base', create: bool = False) -> str:
        """获取输出路径的便捷方法"""
        return self.get(f'output.{subkey}', create=create)
    
    def format_experiment_path(self, template_key: str, **kwargs) -> str:
        """
        格式化实验路径模板
        
        Args:
            template_key: 模板键（如 'experiments.default_init'）
            **kwargs: 模板参数（如 version=6）
            
        Returns:
            格式化后的路径
        """
        path_template = self.get(template_key)
        return path_template.format(**kwargs)


# 全局路径管理器实例
_path_manager: Optional[PathManager] = None


def get_path_manager(config_dir: Optional[str] = None) -> PathManager:
    """
    获取全局路径管理器实例（单例模式）
    
    Args:
        config_dir: 配置文件目录
        
    Returns:
        PathManager实例
    """
    global _path_manager
    if _path_manager is None:
        _path_manager = PathManager(config_dir)
    return _path_manager


def get_path(key: str, create: bool = False) -> str:
    """
    获取路径的便捷函数
    
    Args:
        key: 路径键
        create: 是否创建目录
        
    Returns:
        路径字符串
    """
    return get_path_manager().get(key, create=create)

