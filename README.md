# AIPN: AI Preferred Number Analysis Framework

AI Preferred Number (AIPN) 是一个用于分析深度卷积神经网络（DCNNs）中数字选择性单元（PN-units）的框架，探索人工智能中数量感知的涌现。

## 📋 目录

- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [配置说明](#配置说明)
- [使用指南](#使用指南)
- [API文档](#api文档)
- [常见问题](#常见问题)
- [项目架构](#项目架构)
- [迁移指南](#迁移指南)
- [贡献指南](#贡献指南)

---

## 🚀 快速开始

### 1. 环境要求

#### 系统要求
- **操作系统**: Linux / macOS / Windows
- **Python版本**: Python 3.7 或更高版本（推荐 Python 3.8+）
- **CUDA**: 可选，用于GPU加速（推荐 CUDA 10.2+ 或 11.0+）

#### 检查环境

```bash
# 检查Python版本
python3 --version  # 应该 >= 3.7

# 检查CUDA（如果使用GPU）
nvidia-smi  # 查看GPU信息

# 检查PyTorch是否支持CUDA
python3 -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
```

### 2. 安装依赖

#### 使用conda创建环境

```bash
# 克隆仓库
git clone <repository-url>
cd AI4SCI/aipn

# 创建conda环境
conda create -n aipn python=3.8
conda activate aipn
```

#### 安装PyTorch（根据CUDA版本选择）

```bash
# CUDA 11.8（推荐）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# CUDA 11.0
conda install pytorch torchvision torchaudio cudatoolkit=11.0 -c pytorch

# CUDA 10.2
conda install pytorch torchvision torchaudio cudatoolkit=10.2 -c pytorch

# CPU版本（无GPU）
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

#### 安装其他依赖

```bash
# 使用conda安装主要依赖
conda install pandas numpy scipy matplotlib opencv seaborn pyyaml -c conda-forge

# 安装pingouin（优先使用conda-forge，如果不可用则使用pip）
conda install -c conda-forge pingouin || pip install pingouin
```

#### 验证安装

```bash
# 测试关键模块导入
python -c "
import torch
import torchvision
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import pingouin as pg
import yaml
print('✅ 所有依赖安装成功！')
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
"
```

### 3. 配置环境

**所有配置通过YAML文件完成**。项目使用两个YAML配置文件来管理所有设置：

#### 配置文件位置

- `config/config.yaml` - 主配置文件（模型参数、训练参数、分析参数等）
- `config/paths.yaml` - 路径配置文件（数据路径、模型路径、输出路径等）

#### 配置路径（config/paths.yaml）

编辑 `config/paths.yaml` 文件，修改路径配置：

```yaml
# 路径配置文件
# 支持环境变量替换，使用 ${ENV_VAR:-default} 格式

# 数据路径
data:
  base: "/path/to/your/data"
  conditions: "/path/to/your/data/conds_version_0"
  topo_pairs: "/path/to/your/data/topo_pairs"
  exp_f50_rep10: "/path/to/your/data/exp_f50_rep10"

# 模型路径
models:
  base: "/path/to/your/models"
  feature_models: "/path/to/your/models/feature_models"
  pretrained: "/path/to/your/models/pretrained"

# 输出路径
output:
  base: "/path/to/output"
  resp_output: "/path/to/output/resp_output"
  run_cifar: "/path/to/output/run_cifar"
  figures: "/path/to/output/figures"
  results: "/path/to/output/results"
```

**注意**: 路径配置支持环境变量替换。如果设置了环境变量（如 `AIPN_DATA_DIR`），可以使用 `${AIPN_DATA_DIR:-./data}` 格式，系统会自动替换。

#### 配置参数（config/config.yaml）

编辑 `config/config.yaml` 文件，修改模型和训练参数：

```yaml
# 模型配置
model:
  num_classes: 10
  default_layer: 12

# 训练配置
training:
  batch_size: 40
  epochs: 40
  learning_rate: 0.01
  lr_update_step: 5
  lr_decay: 0.2

# 分析配置
analysis:
  p_value_for_anova: 0.01
  repeat_seed: 3
  ratio: 1.0

# 实验配置
experiment:
  re_run: false
  auto_continue: true
  auto_pre_trained: true
  use_cuda: true
```

#### 使用配置

配置完成后，在代码中通过以下方式使用：

```python
from config import get_config
from utils.path_manager import get_path_manager

# 获取配置参数
config = get_config()
batch_size = config.get('training', {}).get('batch_size', 40)

# 获取路径
path_mgr = get_path_manager()
data_path = path_mgr.get_data_path('base', create=True)
model_path = path_mgr.get_model_path('feature_models', create=True)
output_path = path_mgr.get_output_path('run_cifar', create=True)
```

### 4. 代码运行

#### 运行完整流程

```bash
# 进入项目目录
cd /path/to/AI4SCI/aipn

# 方式1: 使用新的统一脚本（推荐）
python3 scripts/run_pipeline.py

# 方式2: 使用旧脚本（向后兼容）
python3 scripts/run_pipeline_legacy.py

# 方式3: 使用其他入口脚本
python3 scripts/main.py
python3 scripts/framework_main.py
```

#### 运行单个步骤

**方式1: 使用Python脚本**

```python
# 步骤1: 查找PN单元
from pipelines.sequential import find_pn
find_pn(
    exp_name='default_init_V06', 
    use_acc_models=['EP000', 'EP005', 'EP010', ...],
    re_run=False,
    model_path_pre='./models/feature_models/',
    save_dir_pre='./output/run_cifar/'
)

# 步骤2: 训练比较器
from pipelines.sequential import train_num_comparator
train_num_comparator(
    exp_name='default_init_V06', 
    use_acc_models=None, 
    auto_continue=False,
    auto_pre_trained=True, 
    dir_pre='./output/run_cifar/'
)

# 步骤3: 心理物理学实验
from pipelines.sequential import exp_PO_NS_all
exp_PO_NS_all(
    exp_name='default_init_V06', 
    pre_dir='./output/run_cifar/'
)
```

**方式2: 使用命令行**

```bash
# 运行特定步骤的脚本
python3 pipelines/sequential/find_pn.py
python3 pipelines/sequential/train_comparator.py
python3 pipelines/sequential/psychophysics.py
```

#### 运行示例代码

```bash
# 运行基础使用示例
python3 examples/basic_usage.py

# 运行高级用法示例
python3 examples/advanced_usage.py
```

#### 使用Jupyter Notebook

```bash
# 启动Jupyter
jupyter notebook

# 或使用JupyterLab
jupyter lab
```

然后在notebook中：

```python
# 导入模块
import sys
sys.path.insert(0, '/path/to/AI4SCI/aipn')

from utils import compat_imports
from core import framework, analysis
from config import get_config
from utils.path_manager import get_path_manager

# 使用框架
config = get_config()
path_mgr = get_path_manager()
```

### 5. 验证安装和配置

运行测试脚本验证系统是否正常工作：

```bash
# 测试配置系统
python3 tests/test_config_system.py

# 测试模块导入
python3 -c "
import sys
sys.path.insert(0, '.')
import compat_imports
from core import framework, analysis, models
from utils import file_utils, path_manager
from config import get_config
print('✅ 所有模块导入成功！')
"

# 测试配置加载
python3 -c "
from config import get_config
from utils.path_manager import get_path_manager
config = get_config()
pm = get_path_manager()
print('✅ 配置系统工作正常！')
print(f'数据路径: {pm.get_data_path(\"base\")}')
print(f'模型路径: {pm.get_model_path(\"base\")}')
"
```

---

## 📂 项目结构

```
aipn/
├── compat_imports.py      # 兼容性导入模块（向后兼容）
├── README.md              # 本文件
├── requirements.txt       # 依赖列表
│
├── config/                # 配置文件
│   ├── config.yaml        # 主配置文件（模型、训练参数等）
│   ├── paths.yaml         # 路径配置文件（支持环境变量）
│   └── __init__.py
│
├── core/                   # 核心框架模块
│   ├── models.py          # 神经网络架构（AlexNet, VGG, HCNN, DenseNet）
│   ├── framework.py       # 高级API（数据加载、响应提取、曲线拟合）
│   ├── analysis.py        # 分析工具（ANOVA、PN发现、归一化）
│   ├── ai_bebavior_api.py # AI行为API
│   ├── api_jupyter.py     # Jupyter API
│   ├── ps_api.py          # PS API
│   └── __init__.py
│
├── utils/                  # 工具函数
│   ├── file_utils.py      # 文件操作和目录管理
│   ├── path_manager.py    # 路径管理器
│   ├── plotting.py        # 绘图工具
│   └── __init__.py
│
├── training/              # 训练相关
│   ├── trainers.py        # 统一训练接口
│   ├── model_registry.py  # 模型注册机制
│   ├── model_init.py      # 模型初始化
│   ├── example_usage.py   # 使用示例
│   └── __init__.py
│
├── pipelines/             # 执行流程
│   ├── sequential/        # 序列化工作流
│   │   ├── model_init.py  # 模型初始化
│   │   ├── find_pn.py     # 步骤1: 查找PN单元
│   │   ├── train_comparator.py  # 步骤2: 训练比较器
│   │   ├── psychophysics.py    # 步骤3: 心理物理学实验
│   │   └── model_init_legacy.py # 遗留模型初始化
│   └── manual/            # 手动框架
│       └── fullflow.py     # 端到端流程
│
├── scripts/                # 可执行脚本
│   ├── run_pipeline.py    # 主执行脚本（推荐）
│   ├── main.py            # 主入口脚本
│   ├── framework_main.py  # 框架主入口脚本
│   ├── run_pipeline_legacy.py    # 遗留主执行脚本
│   ├── find_pn_legacy.py          # 遗留PN查找脚本
│   ├── train_comparator_legacy.py # 遗留比较器训练脚本
│   ├── psychophysics_legacy.py   # 遗留心理物理学脚本
│   ├── LEGACY_SCRIPTS.md          # 遗留脚本说明
│   └── tools/             # 工具脚本
│       ├── classify.py
│       ├── count_para.py
│       ├── log.py
│       ├── sta_drawing.py
│       └── ...
│
├── data/                   # 数据处理
│   └── scripts/            # 数据处理脚本
│       ├── data_for_human_exp.py
│       ├── data_load.py
│       ├── produce_*.py
│       └── ...
│
├── experiments/            # 实验脚本
│   └── scripts/            # 实验相关脚本
│       ├── a00_*.py
│       ├── ARND.py
│       ├── compare_*.py
│       └── ...
│
├── tests/                  # 测试文件
│   ├── test_config_system.py
│   ├── test_stage2_interfaces.py
│   └── test_step2_fixed_files.py
│
├── docs/                   # 文档
│   ├── API_REFERENCE.md    # API参考文档
│   ├── ARCHITECTURE.md     # 架构文档
│   └── refactoring/        # 重构相关文档
│
├── examples/               # 使用示例
│   ├── basic_usage.py      # 基础使用示例
│   └── advanced_usage.py   # 高级用法示例
│
└── archive/                # 归档文件
    └── legacy/              # 已迁移的旧文件
        ├── framework_api.py
        ├── help_analysis_api.py
        ├── help_api.py
        ├── model.py
        ├── plotting_api.py
        └── README_LEGACY.md
```

---

## ⚙️ 配置说明

### 配置文件结构

#### `config/config.yaml` - 主配置

```yaml
# 模型配置
model:
  num_classes: 10
  default_layer: 12  # 默认提取特征的层

# 训练配置
training:
  batch_size: 40
  epochs: 40
  learning_rate: 0.01
  lr_update_step: 5
  lr_decay: 0.2

# 数据配置
data:
  exp_f50_rep10_prefix: "f50_rp_"
  exp_aug_rep10_prefix: "exp_rep10/"

# 分析配置
analysis:
  p_value_for_anova: 0.01  # ANOVA的p值要求

# 实验配置
experiment:
  version_start: 6
  version_end: 10
```

#### `config/paths.yaml` - 路径配置

```yaml
# 支持环境变量替换，使用 ${ENV_VAR:-default} 格式
data:
  base: "${AIPN_DATA_DIR:-./data}"
  exp_f50_rep10: "${AIPN_DATA_DIR:-./data}/exp_f50_rep10"
  
models:
  base: "${AIPN_MODEL_DIR:-./models}"
  feature_models: "${AIPN_MODEL_DIR:-./models}/feature_models"
  
output:
  base: "${AIPN_OUTPUT_DIR:-./output}"
  resp_output: "${AIPN_OUTPUT_DIR:-./output}/resp_output"
```

### 使用配置

```python
from config import get_config
from utils.path_manager import get_path_manager

# 获取配置
config = get_config()
num_classes = config.get('model', {}).get('num_classes', 10)

# 获取路径
path_mgr = get_path_manager()
data_path = path_mgr.get_data_path('base', create=True)
```

---

## 📖 使用指南

### 基础使用

#### 1. 创建模型

```python
from training import create_model

# 创建AlexNet模型
model = create_model('alexnet', pretrained=False, num_classes=10)

# 创建VGG模型（预训练）
model = create_model('vgg16', pretrained=True, num_classes=10)
```

#### 2. 提取神经网络响应

```python
from core.framework import get_dir_response_select_layer

# 提取指定层的响应
responses = get_dir_response_select_layer(
    model=model,
    data_path='./data/conditions',
    set_layer_want=12,  # 第12层
    groups=['cd0', 'cd1', 'cd2']
)
```

#### 3. 查找PN单元

```python
from core.analysis import two_way_anova, find_pn

# ANOVA分析
selected_units = two_way_anova(responses, p_value_for_anova=0.01)

# 查找PN单元
pn_dict = find_pn(responses)
```

#### 4. 训练模型

```python
from training import StandardTrainer
from torch.utils.data import DataLoader

# 创建训练器
trainer = StandardTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config={'learning_rate': 0.01, 'epochs': 10}
)

# 开始训练
history = trainer.train(save_path='./checkpoints')
```

### 高级用法

#### 使用统一训练接口

```python
from training import StandardTrainer, create_model
from config import get_config

# 从配置创建模型
config = get_config()
model = create_model(
    'alexnet',
    pretrained=False,
    num_classes=config.get('model', {}).get('num_classes', 10)
)

# 使用配置的训练参数
trainer = StandardTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=None  # 自动从配置文件读取
)
```

#### 使用路径管理器

```python
from utils.path_manager import get_path_manager

path_mgr = get_path_manager()

# 获取数据路径（自动创建目录）
data_path = path_mgr.get_data_path('exp_f50_rep10', create=True)

# 获取模型路径
model_path = path_mgr.get_model_path('feature_models', create=True)

# 获取输出路径
output_path = path_mgr.get_output_path('resp_output', create=True)
```

更多示例请查看 `examples/` 目录。

---

## 📚 API文档

### 核心模块

#### `core/models.py`
神经网络架构定义：
- `AlexNet`
- `VGG11/13/16/19`
- `HCNN`
- `DenseNet121`

#### `core/framework.py`
高级工作流API：
- `get_dir_response_select_layer()` - 提取指定层响应
- `get_dir_response_select_layer_select_units()` - 提取指定单元响应
- `plot_s_curve_final_edition()` - 绘制S曲线

#### `core/analysis.py`
统计分析工具：
- `two_way_anova()` - 双因素ANOVA分析
- `find_pn()` - 查找PN单元
- `normalize_all()` - 数据归一化
- `mean_df()` - 计算均值

详细API文档请查看：
- `docs/API_REFERENCE.md` - 完整API参考
- `core/API文档.md` - 核心API文档
- `core/模块职责说明.md` - 模块职责说明

---

## ❓ 常见问题

### Q1: 如何配置数据路径？

**A**: 所有配置通过YAML文件完成。编辑 `config/paths.yaml` 文件：

```yaml
data:
  base: "/path/to/your/data"
  conditions: "/path/to/your/data/conds_version_0"
  topo_pairs: "/path/to/your/data/topo_pairs"
  # ... 其他数据路径
```

**可选**: 如果使用环境变量，可以在YAML中使用 `${ENV_VAR:-default}` 格式：

```yaml
data:
  base: "${AIPN_DATA_DIR:-./data}"  # 如果设置了AIPN_DATA_DIR则使用，否则使用./data
```

然后设置环境变量：
```bash
export AIPN_DATA_DIR=/path/to/your/data
```

### Q2: 如何添加新的模型类型？

**A**: 使用模型注册机制：

```python
from training import register_model

def create_custom_model(**kwargs):
    # 自定义模型创建逻辑
    return CustomModel(**kwargs)

register_model('custom', create_custom_model)
```

### Q3: 如何从旧代码迁移到新结构？

**A**: 查看 `docs/refactoring/MIGRATION_GUIDE.md` 获取详细迁移指南。主要步骤：

1. 使用新的导入方式：
```python
# 旧方式
import help_api
import framework_api

# 新方式
from utils import file_utils
from core import framework
```

2. 使用配置系统替代硬编码路径
3. 使用路径管理器获取路径

### Q4: 支持哪些模型？

**A**: 当前支持：
- AlexNet
- VGG11/13/16/19
- HCNN
- DenseNet121

可以通过模型注册机制添加新模型。

### Q5: 如何运行完整的分析流程？

**A**: 使用统一脚本：

```bash
# 推荐方式
python3 scripts/run_pipeline.py

# 或使用其他入口脚本
python3 scripts/main.py
python3 scripts/framework_main.py

# 遗留脚本（向后兼容）
python3 scripts/run_pipeline_legacy.py
```

**注意**: 
- 确保已配置路径（编辑 `config/paths.yaml` 文件）
- 确保已配置参数（编辑 `config/config.yaml` 文件）
- 确保模型文件已准备好（如果使用预训练模型）
- 首次运行可能需要较长时间（数据加载和模型初始化）

### Q6: 根目录为什么只有3个文件？

**A**: 为了保持项目结构清晰，所有功能文件已分类整理到对应目录：
- `compat_imports.py` - 兼容性导入（必须保留在根目录）
- `README.md` - 项目文档
- `requirements.txt` - 依赖列表

所有脚本、模块和工具都已移动到相应的目录中。

### Q7: 如何检查环境是否正确配置？

**A**: 运行以下检查命令：

```bash
# 1. 检查Python版本
python3 --version  # 应该 >= 3.7

# 2. 检查依赖安装
python3 -c "import torch, pandas, numpy, matplotlib, cv2, pingouin, yaml; print('✅ 所有依赖已安装')"

# 3. 检查CUDA（如果使用GPU）
python3 -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"

# 4. 检查配置系统
python3 -c "from config import get_config; from utils.path_manager import get_path_manager; print('✅ 配置系统正常')"

# 5. 检查模块导入
python3 -c "import compat_imports; from core import framework; print('✅ 模块导入正常')"
```

### Q8: 运行时出现 "ModuleNotFoundError" 怎么办？

**A**: 按以下步骤排查：

1. **检查依赖是否安装**:
```bash
# 确保conda环境已激活
conda activate aipn

# 检查关键依赖
conda list | grep -E "pytorch|pandas|numpy|matplotlib|pingouin"

# 如果缺少依赖，使用conda安装
conda install pandas numpy scipy matplotlib opencv seaborn pyyaml -c conda-forge
conda install -c conda-forge pingouin || pip install pingouin
```

2. **检查Python路径**:
```python
import sys
print(sys.path)  # 确保项目根目录在路径中
```

3. **使用兼容性导入**:
```python
import compat_imports  # 在脚本开头添加
```

4. **检查环境变量**:
```bash
echo $AIPN_DATA_DIR
echo $AIPN_MODEL_DIR
echo $AIPN_OUTPUT_DIR
```

### Q9: 如何使用GPU加速？

**A**: 

1. **安装支持CUDA的PyTorch**:
```bash
# 确保conda环境已激活
conda activate aipn

# 根据CUDA版本选择（推荐CUDA 11.8）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# 或CUDA 11.0
conda install pytorch torchvision torchaudio cudatoolkit=11.0 -c pytorch
```

2. **在代码中指定设备**:
```python
import torch

# 自动选择设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

# 将模型移到GPU
model = model.to(device)
```

3. **在配置文件中启用GPU**:
```yaml
# config/config.yaml
experiment:
  use_cuda: true
```

---

## 🏗️ 项目架构

### 模块依赖关系

```
utils/file_utils (基础工具)
    ↑
    └── core/analysis (统计分析)
            ↑
            └── core/framework (高级工作流)
```

**依赖方向**: 单向，无循环依赖 ✅

### 工作流程

```
1. 模型初始化
   └── training/model_init.py 或 pipelines/sequential/model_init.py
   
2. 提取响应
   └── core/framework.py::get_dir_response_select_layer()
   
3. 查找PN单元
   └── core/analysis.py::find_pn()
   
4. 训练比较器
   └── pipelines/sequential/train_comparator.py
   
5. 心理物理学实验
   └── pipelines/sequential/psychophysics.py
```

详细架构说明请查看 `docs/ARCHITECTURE.md`。

---

## 🔄 迁移指南

### 从旧代码迁移

如果您的代码使用了旧的导入方式，可以通过以下方式迁移：

#### 方式1: 使用兼容性导入（快速）

在脚本开头添加：

```python
import compat_imports
# 然后可以使用旧的导入方式
import framework_api  # 仍然可以工作
import help_api
```

#### 方式2: 更新导入语句（推荐）

```python
# 旧方式
import help_api
import help_analysis_api
import framework_api
from model import *

# 新方式
from utils import file_utils
from core import analysis, framework
from core.models import *
```

#### 方式3: 使用新脚本

```bash
# 旧方式
python a0_run_in_seq.py

# 新方式
python scripts/run_pipeline.py
```

详细迁移指南请查看 `docs/refactoring/MIGRATION_GUIDE.md`。

---

## 🤝 贡献指南

### 代码规范

1. **类型提示**: 为公共API函数添加类型注解
2. **文档字符串**: 使用docstring规范
3. **模块职责**: 保持模块职责清晰，避免循环依赖

### 提交代码

1. Fork 仓库
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

---

## 📝 依赖

主要依赖包：

- **PyTorch** (`torch`, `torchvision`): 深度学习后端
- **Pandas**: 数据操作
- **NumPy & SciPy**: 数值计算和曲线拟合
- **Matplotlib**: 可视化
- **Pingouin**: 统计分析（ANOVA）
- **OpenCV** (`cv2`): 图像处理
- **PyYAML**: 配置文件解析

完整列表请查看 `requirements.txt`。

---

## ⚠️ 注意事项

### 环境配置
1. **路径配置**: 首次使用前必须配置路径（编辑 `config/paths.yaml` 文件）
2. **参数配置**: 根据需求修改 `config/config.yaml` 中的模型和训练参数
3. **Python版本**: 需要 Python 3.7 或更高版本
4. **依赖安装**: 确保所有依赖都已正确安装（使用conda安装，详见安装依赖部分）
5. **GPU支持**: 如需使用GPU，请安装支持CUDA的PyTorch版本，并在 `config/config.yaml` 中设置 `experiment.use_cuda: true`

### 代码运行
1. **工作目录**: 运行脚本时，确保在项目根目录（`aipn/`）下执行
2. **路径问题**: 如果遇到路径错误，检查 `config/paths.yaml` 文件中的路径设置
3. **参数问题**: 如果遇到参数错误，检查 `config/config.yaml` 文件中的配置
4. **导入错误**: 如果出现模块导入错误，确保已运行 `import compat_imports` 或使用新的导入方式

### 兼容性
1. **向后兼容**: 旧代码仍然可以使用（通过 `compat_imports.py`），但建议迁移到新结构
2. **研究代码**: 这是研究代码，部分功能可能仍在开发中
3. **文件组织**: 所有功能文件已分类整理，根目录仅保留必要文件

### 性能优化
1. **GPU加速**: 使用GPU可以显著加速模型训练和推理
2. **数据加载**: 使用多进程数据加载（`workers`参数）可以提高数据加载速度
3. **批处理**: 适当调整批处理大小（`batch_size`）以平衡内存和速度

---

## 📄 许可证

[添加许可证信息]

---

## 📧 联系方式

[添加联系方式]

---

## 📚 相关文档

- `docs/API_REFERENCE.md` - 完整API参考
- `docs/ARCHITECTURE.md` - 项目架构文档
- `docs/refactoring/MIGRATION_GUIDE.md` - 迁移指南
- `scripts/LEGACY_SCRIPTS.md` - 遗留脚本说明
- `archive/legacy/README_LEGACY.md` - 遗留文件说明
- `examples/` - 使用示例

---

**最后更新**: 2024年12月29日
