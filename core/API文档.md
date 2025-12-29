# 核心API文档

## 📚 模块概览

### utils/file_utils.py
**职责**: 文件操作和工具函数

#### 主要函数

##### `make_dir(pa: str, d: str) -> str`
创建目录（如果不存在）

**参数**:
- `pa`: 父目录路径
- `d`: 目录名称

**返回**: 完整目录路径

##### `save_pkl(path: str, save_object: Any) -> None`
保存对象到pickle文件（追加模式）

**参数**:
- `path`: 文件路径
- `save_object`: 要保存的对象

##### `draw_multiple_line(y_list: List[List[float]], name: Optional[List[str]] = None, stroe_path: Optional[str] = None) -> None`
绘制多条线图

**参数**:
- `y_list`: Y值列表（多条线）
- `name`: 图例名称列表
- `stroe_path`: 保存路径（如果为None则显示）

---

### core/analysis.py
**职责**: 统计分析功能

#### 主要函数

##### `two_way_anova(df: pd.DataFrame, factors: Optional[List[str]] = None, units: Optional[List[str]] = None, p_value_for_anova: float = 0.05) -> List[str]`
双因素ANOVA分析

**参数**:
- `df`: 数据DataFrame
- `factors`: 因素列表（默认: ['bt_group', 'inter_group']）
- `units`: 单元列表（默认: 所有列）
- `p_value_for_anova`: p值阈值（默认: 0.05）

**返回**: 通过ANOVA的单元列表

##### `find_pn(df: pd.DataFrame) -> Dict[str, List[str]]`
查找Preferred Number (PN)单元

**参数**:
- `df`: 数据DataFrame

**返回**: PN字典，键为PN值，值为单元列表

##### `mean_df(df: pd.DataFrame, dim: int = 1, ind_start: int = 1, return_se: int = 0, return_std: int = 0, ind_end: Optional[int] = None, pn_dict: Optional[Dict[str, List[str]]] = None) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]`
计算DataFrame的均值

**参数**:
- `df`: 数据DataFrame
- `dim`: 维度（0=列，1=行）
- `ind_start`: 索引起始位置
- `return_se`: 是否返回标准误差
- `return_std`: 是否返回标准差
- `ind_end`: 索引结束位置
- `pn_dict`: PN字典（用于按PN分组）

**返回**: 均值DataFrame或(均值, 误差)元组

##### `normalize_all(df: pd.DataFrame, dim: int = 0, drop_neg: bool = False) -> pd.DataFrame`
归一化DataFrame

**参数**:
- `df`: 数据DataFrame
- `dim`: 归一化维度（0=列，1=行）
- `drop_neg`: 是否丢弃负值

**返回**: 归一化后的DataFrame

---

### core/framework.py
**职责**: 高级工作流和数据处理

#### 主要函数

##### `get_dir_response_select_layer(model: nn.Module, data_path: str, set_layer_want: int, groups: Optional[List[str]] = None, factors: Optional[List[int]] = None) -> pd.DataFrame`
从目录加载数据并提取指定层的响应

**参数**:
- `model`: PyTorch模型
- `data_path`: 数据目录路径
- `set_layer_want`: 要提取的层编号
- `groups`: 组列表（默认: 所有组）
- `factors`: 因素列表（默认: 所有因素）

**返回**: 响应DataFrame（行为图像，列为单元）

##### `get_dir_response_select_layer_select_units(model: nn.Module, data_path: str, set_layer_want: int, select_units: List[str], ratio: float = 1, img_id_list: Optional[List[str]] = None, groups: Optional[List[str]] = None, factors: Optional[List[int]] = None) -> pd.DataFrame`
从目录加载数据并提取指定层和指定单元的响应

**参数**:
- `model`: PyTorch模型
- `data_path`: 数据目录路径
- `set_layer_want`: 要提取的层编号
- `select_units`: 要提取的单元列表
- `ratio`: 采样比例（默认: 1.0）
- `img_id_list`: 图像ID列表（可选）
- `groups`: 组列表（可选）
- `factors`: 因素列表（可选）

**返回**: 响应DataFrame

##### `plot_s_curve_final_edition(compare_model: nn.Module, task_change: pd.DataFrame, task_reference: pd.DataFrame, bound: List[int], factors: Optional[List[int]] = None, reference_head: str = 'tp0', reference_num: Optional[int] = None, ...) -> Optional[List[Tuple[str, float]]]`
绘制S曲线（心理物理学曲线）

**参数**:
- `compare_model`: 比较模型
- `task_change`: 变化任务数据
- `task_reference`: 参考任务数据
- `bound`: 边界值列表
- `factors`: 因素列表（可选）
- `reference_head`: 参考组头（默认: 'tp0'）
- `reference_num`: 参考数量（可选）

**返回**: PSE列表（可选）

---

## 🔗 依赖关系

```
utils/file_utils (基础工具)
    ↑
    └── core/analysis (统计分析)
            ↑
            └── core/framework (高级工作流)
```

**依赖方向**: 单向，无循环依赖 ✅

---

## 📝 使用示例

### 示例1: 使用分析工具
```python
from core.analysis import two_way_anova, find_pn, normalize_all
import pandas as pd

# ANOVA分析
selected_units = two_way_anova(df, p_value_for_anova=0.01)

# 查找PN单元
pn_dict = find_pn(df)

# 归一化数据
normalized_df = normalize_all(df, dim=0)
```

### 示例2: 使用框架API
```python
from core.framework import get_dir_response_select_layer
import torchvision.models as models

# 加载模型
model = models.alexnet(pretrained=True)
model.eval()

# 提取响应
responses = get_dir_response_select_layer(
    model=model,
    data_path='./data/conditions',
    set_layer_want=12,
    groups=['cd0', 'cd1', 'cd2']
)
```

---

**最后更新**: 2024年12月29日

