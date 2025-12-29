"""
兼容性导入模块
为了保持向后兼容，提供旧模块名的导入支持

此模块可以放在任何位置，但建议放在 utils/ 目录中。
如果放在根目录，可以直接 import compat_imports
如果放在 utils/，需要 from utils import compat_imports 或 import utils.compat_imports
"""
import sys
from pathlib import Path

# 添加项目根目录到sys.path（无论此文件在哪里）
_current_file = Path(__file__)
_project_root = _current_file.parent.parent  # 从 utils/ 回到项目根目录
sys.path.insert(0, str(_project_root))

# 创建兼容性导入
# 旧: import model -> 新: from core.models import *
try:
    from core.models import *
    sys.modules['model'] = sys.modules['core.models']
except ImportError as e:
    # 如果导入失败，仍然注册占位符
    import types
    placeholder = types.ModuleType('model')
    sys.modules['model'] = placeholder
    placeholder._import_error = e

# 旧: import help_api -> 新: from utils.file_utils import *
try:
    from utils import file_utils
    sys.modules['help_api'] = file_utils
except ImportError:
    pass

# 旧: import help_analysis_api -> 新: from core.analysis import *
try:
    from core import analysis
    sys.modules['help_analysis_api'] = analysis
except ImportError as e:
    # 如果导入失败（可能是依赖缺失），仍然注册一个占位符
    import types
    placeholder = types.ModuleType('help_analysis_api')
    sys.modules['help_analysis_api'] = placeholder
    placeholder._import_error = e

# 旧: import framework_api -> 新: from core.framework import *
try:
    from core import framework
    sys.modules['framework_api'] = framework
except ImportError as e:
    # 如果导入失败（可能是依赖缺失），仍然注册一个占位符以避免后续导入错误
    import types
    placeholder = types.ModuleType('framework_api')
    sys.modules['framework_api'] = placeholder
    # 保存错误信息以便调试
    placeholder._import_error = e

# 旧: import plotting_api -> 新: from utils.plotting import *
try:
    from utils import plotting
    sys.modules['plotting_api'] = plotting
except ImportError:
    pass

