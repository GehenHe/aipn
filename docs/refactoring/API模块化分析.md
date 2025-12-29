# API模块化分析报告

## 📊 当前模块依赖关系

### 核心模块
1. **help_api.py** (utils/file_utils.py)
   - 功能: 文件操作、目录管理、绘图辅助
   - 被依赖: 被广泛使用
   - 依赖: 基础库（os, numpy, matplotlib等）

2. **help_analysis_api.py** (core/analysis.py)
   - 功能: 分析工具（ANOVA、调谐曲线、统计归一化）
   - 被依赖: framework_api, 多个分析脚本
   - 依赖: help_api, pandas, numpy, scipy, pingouin

3. **framework_api.py** (core/framework.py)
   - 功能: 高级API（数据加载、响应提取、曲线拟合）
   - 被依赖: 多个执行脚本
   - 依赖: help_analysis_api, help_api, torch, cv2

### 依赖关系图
```
help_api (file_utils)
    ↑
    ├── help_analysis_api (analysis)
    │       ↑
    │       └── framework_api (framework)
    │
    └── (其他模块直接使用)
```

### 潜在问题
1. **循环依赖风险**: framework_api → help_analysis_api → help_api
2. **职责不清**: 某些功能可能分散在多个模块
3. **缺少类型提示**: 大部分函数没有类型注解

---

## 🎯 模块化目标

### 1. 明确职责边界
- **file_utils**: 纯工具函数，无业务逻辑
- **analysis**: 统计分析功能
- **framework**: 高级工作流和数据处理

### 2. 减少循环依赖
- 确保依赖方向单一：framework → analysis → file_utils
- 避免反向依赖

### 3. 添加类型提示
- 为核心API函数添加类型注解
- 提高代码可读性和IDE支持

---

## 📋 实施计划

### 步骤1: 分析当前依赖
- [ ] 绘制完整的依赖图
- [ ] 识别循环依赖
- [ ] 识别职责不清的模块

### 步骤2: 重构模块结构
- [ ] 明确每个模块的职责
- [ ] 重构职责不清的代码
- [ ] 消除循环依赖

### 步骤3: 添加类型提示
- [ ] 为核心函数添加类型注解
- [ ] 使用类型检查工具验证

---

**创建时间**: 2024年12月29日

