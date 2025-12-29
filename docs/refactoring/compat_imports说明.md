# compat_imports.py 位置说明

## 📍 当前状态

`compat_imports.py` 有两个版本：

1. **`utils/compat_imports.py`** - 实际实现
2. **`compat_imports.py`** (根目录) - 向后兼容包装

## 🎯 为什么保留在根目录？

### 原因
- 支持旧的导入方式：`import compat_imports`
- 许多旧代码直接使用 `import compat_imports`，如果移动到子目录会破坏兼容性
- 根目录的 `compat_imports.py` 是一个轻量级包装，实际逻辑在 `utils/compat_imports.py`

### 使用方式

**方式1: 从根目录导入（旧代码）**
```python
import compat_imports  # 仍然可以工作
import framework_api
```

**方式2: 从utils导入（新代码）**
```python
from utils import compat_imports
import framework_api
```

## 🔄 未来计划

如果所有代码都已迁移到新结构，可以考虑：
1. 移除根目录的 `compat_imports.py`
2. 更新所有引用为 `from utils import compat_imports`

---

**当前状态**: 保留在根目录以保持向后兼容

