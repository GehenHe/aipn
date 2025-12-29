# Legacy Files Archive

本目录包含已迁移到新结构的旧文件。

## 📋 文件说明

### 已迁移的核心模块文件

这些文件已经迁移到新的目录结构中，保留在此处仅用于向后兼容参考。

#### `framework_api.py` → `core/framework.py`
- **新位置**: `core/framework.py`
- **状态**: 已完全迁移
- **建议**: 使用 `from core import framework` 或 `from core.framework import *`

#### `help_analysis_api.py` → `core/analysis.py`
- **新位置**: `core/analysis.py`
- **状态**: 已完全迁移
- **建议**: 使用 `from core import analysis` 或 `from core.analysis import *`

#### `help_api.py` → `utils/file_utils.py`
- **新位置**: `utils/file_utils.py`
- **状态**: 已完全迁移
- **建议**: 使用 `from utils import file_utils` 或 `from utils.file_utils import *`

#### `model.py` → `core/models.py`
- **新位置**: `core/models.py`
- **状态**: 已完全迁移
- **建议**: 使用 `from core.models import *` 或 `from core import models`

#### `plotting_api.py` → `utils/plotting.py`
- **新位置**: `utils/plotting.py`
- **状态**: 已完全迁移
- **建议**: 使用 `from utils import plotting` 或 `from utils.plotting import *`

#### `model_init_old.py` (原 `model_init.py`)
- **说明**: 旧的模型初始化文件
- **新位置**: `pipelines/sequential/model_init.py` 和 `training/model_init.py`
- **状态**: 已重构
- **建议**: 使用 `from training import create_model` 或 `from pipelines.sequential.model_init import *`

---

## 🔄 迁移指南

### 导入语句迁移

**旧方式**:
```python
import framework_api
import help_analysis_api
import help_api
from model import *
import plotting_api
```

**新方式**:
```python
from core import framework
from core import analysis
from utils import file_utils
from core.models import *
from utils import plotting
```

### 使用兼容性导入

如果不想立即修改所有导入语句，可以在脚本开头添加：

```python
import compat_imports
# 然后可以使用旧的导入方式
import framework_api  # 仍然可以工作
```

---

## ⚠️ 注意事项

1. **不建议在新代码中使用**: 这些文件保留仅用于向后兼容
2. **逐步迁移**: 建议逐步将代码迁移到新的导入方式
3. **功能相同**: 新模块功能与旧模块完全相同，只是位置和命名不同

---

**最后更新**: 2024年12月29日

