# 遗留脚本说明

## 📋 遗留脚本

所有 `a*.py` 文件已移动到对应目录，并重命名为 `*_legacy.py` 以保持向后兼容。

### `run_pipeline_legacy.py` (原 `a0_run_in_seq.py`)

**位置**: `scripts/run_pipeline_legacy.py`

**说明**: 这是原始的主执行脚本，已重构为 `scripts/run_pipeline.py`。

**状态**: 
- ✅ 保留用于向后兼容
- ⚠️ 建议使用新的 `scripts/run_pipeline.py`

**使用方式**:
```bash
# 旧方式（仍然可用）
python scripts/run_pipeline_legacy.py

# 新方式（推荐）
python scripts/run_pipeline.py
```

---

### `find_pn_legacy.py` (原 `a10_find_pn.py`)

**位置**: `scripts/find_pn_legacy.py`

**说明**: 这是原始的PN单元查找脚本，已重构为 `pipelines/sequential/find_pn.py`。

**状态**: 
- ✅ 保留用于向后兼容
- ⚠️ 建议使用新的 `pipelines/sequential/find_pn.py`

---

### `train_comparator_legacy.py` (原 `a20_comparer.py`)

**位置**: `scripts/train_comparator_legacy.py`

**说明**: 这是原始的比较器训练脚本，已重构为 `pipelines/sequential/train_comparator.py`。

**状态**: 
- ✅ 保留用于向后兼容
- ⚠️ 建议使用新的 `pipelines/sequential/train_comparator.py`

---

### `psychophysics_legacy.py` (原 `a40_PO_exps.py`)

**位置**: `scripts/psychophysics_legacy.py`

**说明**: 这是原始的心理物理学实验脚本，已重构为 `pipelines/sequential/psychophysics.py`。

**状态**: 
- ✅ 保留用于向后兼容
- ⚠️ 建议使用新的 `pipelines/sequential/psychophysics.py`

---

### `pipelines/sequential/model_init_legacy.py` (原 `a0_model_init.py`)

**位置**: `pipelines/sequential/model_init_legacy.py`

**说明**: 这是原始的模型初始化脚本，已重构为 `pipelines/sequential/model_init.py`。

**状态**: 
- ✅ 保留用于向后兼容
- ⚠️ 建议使用新的 `pipelines/sequential/model_init.py` 或 `training/model_init.py`

**使用方式**:
```python
# 旧方式（仍然可用）
from pipelines.sequential.model_init_legacy import plot_model_para

# 新方式（推荐）
from training import create_model
model = create_model('alexnet', pretrained=False, num_classes=10)
```

---

## 🔄 迁移建议

### 从 `a0_run_in_seq.py` 迁移到 `scripts/run_pipeline.py`

两个脚本功能相同，但新版本：
- ✅ 使用配置系统
- ✅ 使用路径管理器
- ✅ 更好的错误处理
- ✅ 更清晰的代码结构

### 从 `a0_model_init.py` 迁移到新接口

**旧方式**:
```python
import a0_model_init
# 直接执行脚本
```

**新方式**:
```python
from training import create_model
from utils.path_manager import get_path_manager

# 创建模型
model = create_model('alexnet', pretrained=False, num_classes=10)

# 保存模型
path_mgr = get_path_manager()
model_path = path_mgr.get_model_path('feature_models', create=True)
torch.save(model.state_dict(), os.path.join(model_path, 'acc_00.pkl'))
```

---

**最后更新**: 2024年12月29日

