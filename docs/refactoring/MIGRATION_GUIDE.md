# 代码结构迁移指南

## 📋 已完成的工作

### 1. 配置系统 ✅
- ✅ 创建了 `config/` 目录
- ✅ 创建了 `config/paths.yaml` - 路径配置文件
- ✅ 创建了 `config/config.yaml` - 主配置文件
- ✅ 创建了 `utils/path_manager.py` - 路径管理模块

### 2. 新目录结构 ✅
- ✅ 创建了新的目录结构：
  - `core/` - 核心框架模块
  - `utils/` - 工具函数
  - `pipelines/sequential/` - 序列化工作流
  - `pipelines/manual/` - 手动框架
  - `scripts/` - 可执行脚本
  - `config/` - 配置文件

### 3. 文件迁移 ✅
- ✅ `model.py` → `core/models.py`
- ✅ `framework_api.py` → `core/framework.py`
- ✅ `help_analysis_api.py` → `core/analysis.py`
- ✅ `help_api.py` → `utils/file_utils.py`
- ✅ `plotting_api.py` → `utils/plotting.py`
- ✅ `a0_model_init.py` → `pipelines/sequential/model_init.py`
- ✅ `a10_find_pn.py` → `pipelines/sequential/find_pn.py`
- ✅ `a20_comparer.py` → `pipelines/sequential/train_comparator.py`
- ✅ `a40_PO_exps.py` → `pipelines/sequential/psychophysics.py`
- ✅ `framework_main.py` → `pipelines/manual/fullflow.py`

### 4. 兼容性支持 ✅
- ✅ 创建了 `compat_imports.py` - 兼容性导入模块
- ✅ 更新了核心模块的导入语句

---

## 🔄 如何使用新结构

### 方式1: 使用新的脚本（推荐）

```python
# 使用新的主脚本
python scripts/run_pipeline.py
```

### 方式2: 使用新的导入

```python
# 新的导入方式
from pipelines.sequential import find_pn, train_num_comparator
from utils.path_manager import get_path_manager
from config import get_config

# 使用路径管理器
path_mgr = get_path_manager()
data_path = path_mgr.get_data_path('base')

# 使用配置
config = get_config('model.num_classes')
```

### 方式3: 使用兼容性导入（向后兼容）

```python
# 在脚本开头导入兼容性模块
import compat_imports

# 然后可以使用旧的导入方式
from a10_find_pn import find_pn  # 仍然可以工作
import help_api
import framework_api
```

---

## ⚙️ 配置系统使用

### 1. 设置环境变量（可选）

```bash
# 设置数据目录
export AIPN_DATA_DIR=/path/to/your/data

# 设置模型目录
export AIPN_MODEL_DIR=/path/to/your/models

# 设置输出目录
export AIPN_OUTPUT_DIR=/path/to/your/output
```

### 2. 修改配置文件

编辑 `config/paths.yaml` 和 `config/config.yaml` 来适应你的环境。

### 3. 在代码中使用

```python
from utils.path_manager import get_path_manager

path_mgr = get_path_manager()

# 获取路径
data_path = path_mgr.get_data_path('base')
model_path = path_mgr.get_model_path('feature_models')
output_path = path_mgr.get_output_path('resp_output', create=True)  # create=True 会自动创建目录
```

---

## 📝 待完成的工作

### 高优先级
- [ ] 更新所有pipelines中的导入语句
- [ ] 修复所有硬编码路径（30个文件）
- [ ] 更新 `a0_run_in_seq.py` 使用新配置系统
- [ ] 测试主要工作流是否正常

### 中优先级
- [ ] 统一训练接口
- [ ] 清理重复代码
- [ ] 更新所有文件的导入语句

### 低优先级
- [ ] 完善文档
- [ ] 添加使用示例
- [ ] 代码质量提升

---

## ⚠️ 注意事项

1. **向后兼容**: 旧的导入方式仍然可以工作（通过 `compat_imports.py`）
2. **逐步迁移**: 不需要一次性更新所有文件，可以逐步迁移
3. **测试验证**: 每次迁移后都要测试功能是否正常
4. **路径配置**: 首次使用前需要配置 `config/paths.yaml`

---

## 🐛 常见问题

### Q: 导入错误怎么办？
A: 确保在脚本开头导入了 `compat_imports`，或者使用新的导入方式。

### Q: 路径找不到怎么办？
A: 检查 `config/paths.yaml` 配置，或设置相应的环境变量。

### Q: 如何迁移现有脚本？
A: 
1. 在脚本开头添加 `import compat_imports`
2. 逐步替换硬编码路径为路径管理器
3. 更新导入语句使用新模块

---

**最后更新**: 2024年

