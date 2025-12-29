# 兼容性导入模块说明

## 📍 位置

`compat_imports.py` 已移动到 `utils/` 目录。

## 🔄 使用方式

### 方式1: 从 utils 导入（推荐）

```python
from utils import compat_imports
# 然后可以使用旧的导入方式
import framework_api  # 仍然可以工作
```

### 方式2: 直接导入（向后兼容）

如果文件在项目根目录运行，也可以：

```python
import sys
sys.path.insert(0, '.')
from utils import compat_imports
```

## ⚠️ 注意

此模块已从根目录移动到 `utils/` 目录，以保持项目结构整洁。

如果您的代码使用 `import compat_imports`，请更新为 `from utils import compat_imports`。

---

**最后更新**: 2024年12月29日

