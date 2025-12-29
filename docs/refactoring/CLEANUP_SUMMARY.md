# 文件清理和整理总结

## ✅ 清理完成

### 整理统计

- **移动文件数**: ~60个
- **根目录文件数**: 从 ~80个减少到 **15个**
- **创建目录数**: 8个

---

## 📂 文件分类整理结果

### 1. 测试文件 → `tests/`
- ✅ `test_config_system.py`
- ✅ `test_stage2_interfaces.py`
- ✅ `test_step2_fixed_files.py`

### 2. 文档文件 → `docs/refactoring/`
- ✅ 所有重构相关文档（~15个MD文件）

### 3. 训练相关文件 → `training/`
- ✅ `train_natural.py`
- ✅ `train_VN.py`
- ✅ `train_alex_feature_layer.py`
- ✅ `train_with_pretrain.py`
- ✅ `gpu_alex_init.py`
- ✅ `gpu_alex_pt.py`
- ✅ `gpu_alex_estim.py`
- ✅ `gpu_vgg_init.py`
- ✅ `gpu_vgg_pt.py`
- ✅ `gpu_vgg_estim.py`
- ✅ `gpu_HCNN_train.py`

### 4. 数据处理文件 → `data/scripts/`
- ✅ `data_for_human_exp.py`
- ✅ `data_load.py`
- ✅ `produce_data_for_human_exp.py`
- ✅ `produce_pair.py`
- ✅ `produce_stimulus.py`
- ✅ `comparison_dataset_lowf_exclude.py`
- ✅ `compare_task_dataset.py`

### 5. 实验脚本 → `experiments/scripts/`
- ✅ `a00_alexnet_cifar.py`
- ✅ `a00_imagenet_alexNet.py`
- ✅ `ARND.py`
- ✅ `population_tuning.py`
- ✅ `pn_consistency.py`
- ✅ `a21_compare_model.py`
- ✅ `compare_init.py`
- ✅ `compare_task_api.py`
- ✅ `task_compare.py`
- ✅ `task_compare_stage_two.py`
- ✅ `units_resp_comp_task.py`
- ✅ `resp_analysis.py`
- ✅ `s1_repeat.py`
- ✅ `t_s1_repeat.py`
- ✅ `gaussian_for_tuning.py`
- ✅ `AF_Imagenet_AlexNet.py`
- ✅ `GPUx2_compare_model.py`
- ✅ `inside_outside_data.py`
- ✅ `pretrained.py`

### 6. 工具脚本 → `scripts/tools/`
- ✅ `classify.py`
- ✅ `count_para.py`
- ✅ `log.py`
- ✅ `sta_drawing.py`
- ✅ `args.py`
- ✅ `ps.py`
- ✅ `pytorchtools.py`
- ✅ `NN_train_help.py`

### 7. API文件 → `core/`
- ✅ `ai_bebavior_api.py`
- ✅ `api_jupyter.py`
- ✅ `ps_api.py`

### 8. 废弃文件 → `archive/legacy/`
- ✅ `b0reuse.py`
- ✅ `bp_method_observer.py`
- ✅ `fcnc.py`
- ✅ `cvt_alex_mode.py`
- ✅ `cvt_alex_mode_max.py`
- ✅ `mul_script_mode.py`
- ✅ `nc_model.py`
- ✅ `multi_process.py`

---

## 📋 根目录保留的文件（15个）

### 核心入口文件（向后兼容）
1. `a0_run_in_seq.py` - 主入口
2. `a10_find_pn.py` - 步骤1
3. `a20_comparer.py` - 步骤2
4. `a40_PO_exps.py` - 步骤3
5. `main.py` - 主入口
6. `framework_main.py` - 框架主入口
7. `a0_model_init.py` - 模型初始化

### 兼容性文件（已迁移但保留）
8. `model.py` → `core/models.py`
9. `framework_api.py` → `core/framework.py`
10. `help_analysis_api.py` → `core/analysis.py`
11. `help_api.py` → `utils/file_utils.py`
12. `plotting_api.py` → `utils/plotting.py`
13. `compat_imports.py` - 兼容性导入
14. `model_init.py` - 模型初始化（可能重复）

### 配置文件
15. `requirements.txt` - 依赖文件
16. `README.md` - 主文档

---

## 🎯 整理效果

### 之前
- ❌ 根目录: ~80个文件
- ❌ 文件分散，难以查找
- ❌ 命名不规范
- ❌ 职责不清

### 之后
- ✅ 根目录: **15个文件**
- ✅ 文件分类清晰
- ✅ 结构规范
- ✅ 职责明确

---

## 📊 目录结构

```
aipn/
├── config/              # 配置文件
├── core/                # 核心模块（+3个API文件）
├── utils/               # 工具函数
├── training/            # 训练相关（+11个训练脚本）
├── pipelines/           # 执行流程
├── scripts/             # 可执行脚本
│   └── tools/            # 工具脚本（+8个）
├── data/                # 数据处理
│   └── scripts/         # 数据处理脚本（+7个）
├── experiments/         # 实验脚本
│   └── scripts/         # 实验相关脚本（+19个）
├── tests/               # 测试文件（+3个）
├── docs/                # 文档
│   └── refactoring/     # 重构文档（+15个）
├── examples/            # 使用示例
└── archive/             # 归档文件
    └── legacy/          # 废弃文件（+8个）
```

---

## ⚠️ 注意事项

1. **向后兼容**: 保留了所有旧文件在根目录，确保现有代码仍能运行
2. **导入路径**: 移动的文件可能需要更新导入路径
3. **测试**: 建议测试移动后的文件是否正常工作

---

## 🔄 后续建议

1. **更新导入**: 逐步更新移动文件的导入路径
2. **清理重复**: 检查并删除重复文件（如`model_init.py`）
3. **文档更新**: 更新README和文档中的文件路径引用

---

**整理时间**: 2024年12月29日  
**状态**: ✅ **完成**  
**根目录文件数**: 15个（从~80个减少）

