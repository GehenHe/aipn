"""
兼容性导入模块（向后兼容包装）

此文件保留在根目录以支持旧的导入方式：import compat_imports

实际实现已移动到 utils/compat_imports.py
此文件导入utils.compat_imports以执行兼容性注册逻辑
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
_current_file = Path(__file__)
_project_root = _current_file.parent
sys.path.insert(0, str(_project_root))

# 导入实际的实现模块，这会执行其中的兼容性注册逻辑
# 通过导入utils.compat_imports，会触发其中的sys.modules注册
import utils.compat_imports
