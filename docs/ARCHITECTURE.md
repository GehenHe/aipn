# 项目架构文档

本文档详细说明AIPN框架的架构设计。

## 📐 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                      AIPN Framework                          │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│   Config     │      │    Core      │      │   Training   │
│   System     │      │   Modules    │      │   System     │
└──────────────┘      └──────────────┘      └──────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  Execution       │
                    │  Pipelines       │
                    └──────────────────┘
```

## 🏗️ 模块层次结构

### 第1层: 配置系统

```
config/
├── config.yaml      # 主配置文件
├── paths.yaml       # 路径配置文件
└── __init__.py      # 配置加载模块
```

**职责**:
- 集中管理所有配置参数
- 支持环境变量替换
- 提供配置访问接口

**依赖**: 无（基础层）

---

### 第2层: 工具模块

```
utils/
├── file_utils.py    # 文件操作工具
├── path_manager.py  # 路径管理器
└── plotting.py      # 绘图工具
```

**职责**:
- 提供通用工具函数
- 路径管理
- 文件操作

**依赖**: 仅基础库

---

### 第3层: 核心模块

```
core/
├── models.py        # 模型定义
├── framework.py     # 高级工作流API
└── analysis.py      # 统计分析工具
```

**职责**:
- 模型架构定义
- 数据加载和响应提取
- 统计分析（ANOVA, PN发现等）

**依赖**: `utils/`

---

### 第4层: 训练系统

```
training/
├── trainers.py      # 统一训练接口
├── model_registry.py # 模型注册机制
└── model_init.py    # 模型初始化
```

**职责**:
- 统一训练接口
- 模型管理
- 模型初始化

**依赖**: `core/models.py`, `config/`

---

### 第5层: 执行流程

```
pipelines/
├── sequential/      # 序列化工作流
│   ├── model_init.py
│   ├── find_pn.py
│   ├── train_comparator.py
│   └── psychophysics.py
└── manual/          # 手动框架
    └── fullflow.py
```

**职责**:
- 执行完整分析流程
- 协调各模块工作

**依赖**: `core/`, `training/`, `config/`, `utils/`

---

## 🔗 依赖关系图

```
┌─────────────────┐
│   Config System  │ (无依赖)
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Utils Modules  │ (仅基础库)
└─────────────────┘
         │
         ▼
┌─────────────────┐
│  Core Modules   │ (依赖 Utils)
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Training System │ (依赖 Core, Config)
└─────────────────┘
         │
         ▼
┌─────────────────┐
│   Pipelines     │ (依赖所有上层)
└─────────────────┘
```

**关键特性**:
- ✅ 单向依赖，无循环依赖
- ✅ 清晰的层次结构
- ✅ 模块职责明确

---

## 📊 数据流

### 完整分析流程

```
1. 模型初始化
   ┌─────────────────────┐
   │ training/model_init  │
   └─────────────────────┘
            │
            ▼
2. 提取响应
   ┌─────────────────────┐
   │ core/framework       │
   │ get_dir_response_*   │
   └─────────────────────┘
            │
            ▼
3. 统计分析
   ┌─────────────────────┐
   │ core/analysis        │
   │ two_way_anova        │
   │ find_pn              │
   └─────────────────────┘
            │
            ▼
4. 训练比较器
   ┌─────────────────────┐
   │ pipelines/sequential │
   │ train_comparator     │
   └─────────────────────┘
            │
            ▼
5. 心理物理学实验
   ┌─────────────────────┐
   │ pipelines/sequential │
   │ psychophysics        │
   └─────────────────────┘
            │
            ▼
6. 生成结果
   ┌─────────────────────┐
   │ core/framework       │
   │ plot_s_curve         │
   └─────────────────────┘
```

---

## 🎯 设计原则

### 1. 单一职责原则
每个模块只负责一个明确的功能领域。

### 2. 依赖倒置原则
高层模块不依赖低层模块，都依赖抽象。

### 3. 开闭原则
对扩展开放，对修改关闭（通过注册机制实现）。

### 4. 配置与代码分离
所有配置参数集中在配置文件中。

---

## 🔄 扩展点

### 1. 添加新模型

```python
from training import register_model

def create_custom_model(**kwargs):
    return CustomModel(**kwargs)

register_model('custom', create_custom_model)
```

### 2. 添加新训练器

```python
from training import TrainerRegistry, BaseTrainer

class CustomTrainer(BaseTrainer):
    # 实现自定义训练逻辑
    pass

TrainerRegistry.register('custom', CustomTrainer)
```

### 3. 添加新分析工具

在 `core/analysis.py` 中添加新函数，遵循现有接口规范。

---

## 📝 模块职责总结

| 模块 | 职责 | 依赖 |
|------|------|------|
| `config/` | 配置管理 | 无 |
| `utils/` | 工具函数 | 基础库 |
| `core/models.py` | 模型定义 | 无 |
| `core/analysis.py` | 统计分析 | `utils/` |
| `core/framework.py` | 高级工作流 | `core/analysis`, `utils/` |
| `training/` | 训练系统 | `core/models`, `config/` |
| `pipelines/` | 执行流程 | 所有上层 |

---

## 🎨 架构优势

1. **模块化**: 清晰的模块划分，易于维护
2. **可扩展**: 通过注册机制轻松添加新功能
3. **可配置**: 所有参数集中管理
4. **无循环依赖**: 依赖方向单一，易于理解
5. **向后兼容**: 保持旧接口可用

---

**最后更新**: 2024年12月29日

