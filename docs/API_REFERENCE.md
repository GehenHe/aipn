# API参考文档

本文档提供AIPN框架的完整API参考。

## 📚 目录

- [核心模块](#核心模块)
  - [core/models.py](#coremodelspy)
  - [core/framework.py](#coreframeworkpy)
  - [core/analysis.py](#coreanalysispy)
- [工具模块](#工具模块)
  - [utils/file_utils.py](#utilsfile_utilspy)
  - [utils/path_manager.py](#utilspath_managerpy)
- [训练模块](#训练模块)
  - [training/trainers.py](#trainingtrainerspy)
  - [training/model_registry.py](#trainingmodel_registrypy)
  - [training/model_init.py](#trainingmodel_initpy)

---

## 核心模块

### core/models.py

神经网络架构定义模块。

#### AlexNet

```python
class AlexNet(nn.Module):
    """
    AlexNet架构实现
    
    Args:
        num_classes (int): 分类数量，默认10
        init_weights (dict, optional): 权重初始化参数
            - mean (float): 均值，默认0.0
            - std (float): 标准差，默认0.01
    """
```

**使用示例**:
```python
from core.models import AlexNet

model = AlexNet(num_classes=10)
model = AlexNet(num_classes=10, init_weights={'mean': 0.0, 'std': 0.01})
```

#### VGG

```python
class VGG(nn.Module):
    """
    VGG架构实现
    
    Args:
        features (nn.Module): 特征提取层
        num_classes (int): 分类数量
        init_weights (bool): 是否初始化权重
    """
```

**支持的变体**: VGG11, VGG13, VGG16, VGG19

---

### core/framework.py

高级工作流API模块。

#### get_dir_response_select_layer

```python
def get_dir_response_select_layer(
    model: nn.Module,
    data_path: str,
    set_layer_want: int,
    groups: Optional[List[str]] = None,
    factors: Optional[List[int]] = None
) -> pd.DataFrame:
    """
    从目录加载数据并提取指定层的响应
    
    Args:
        model: PyTorch模型（已设置为eval模式）
        data_path: 数据目录路径
        set_layer_want: 要提取的层编号
        groups: 组列表（默认: 所有组）
        factors: 因素列表（默认: 所有因素）
    
    Returns:
        pd.DataFrame: 响应DataFrame（行为图像，列为单元）
    
    Example:
        >>> model = create_model('alexnet', pretrained=False, num_classes=10)
        >>> model.eval()
        >>> responses = get_dir_response_select_layer(
        ...     model=model,
        ...     data_path='./data/conditions',
        ...     set_layer_want=12,
        ...     groups=['cd0', 'cd1', 'cd2']
        ... )
    """
```

#### get_dir_response_select_layer_select_units

```python
def get_dir_response_select_layer_select_units(
    model: nn.Module,
    data_path: str,
    set_layer_want: int,
    select_units: List[str],
    ratio: float = 1,
    img_id_list: Optional[List[str]] = None,
    groups: Optional[List[str]] = None,
    factors: Optional[List[int]] = None
) -> pd.DataFrame:
    """
    从目录加载数据并提取指定层和指定单元的响应
    
    Args:
        model: PyTorch模型
        data_path: 数据目录路径
        set_layer_want: 要提取的层编号
        select_units: 要提取的单元列表
        ratio: 采样比例（默认: 1.0）
        img_id_list: 图像ID列表（可选）
        groups: 组列表（可选）
        factors: 因素列表（可选）
    
    Returns:
        pd.DataFrame: 响应DataFrame
    """
```

#### plot_s_curve_final_edition

```python
def plot_s_curve_final_edition(
    compare_model: nn.Module,
    task_change: pd.DataFrame,
    task_reference: pd.DataFrame,
    bound: List[int],
    factors: Optional[List[int]] = None,
    reference_head: str = 'tp0',
    reference_num: Optional[int] = None,
    groups_head: Optional[List[int]] = None,
    paired_method: int = 1,
    save_path: Optional[str] = None
) -> List[Tuple[str, float]]:
    """
    绘制S曲线（心理物理学曲线）
    
    Args:
        compare_model: 比较模型
        task_change: 变化任务数据
        task_reference: 参考任务数据
        bound: 边界值列表 [min, max]
        factors: 因素列表（可选）
        reference_head: 参考组头（默认: 'tp0'）
        reference_num: 参考数量（可选）
        groups_head: 组头列表（可选）
        paired_method: 配对方法（默认: 1）
        save_path: 保存路径（可选）
    
    Returns:
        List[Tuple[str, float]]: PSE列表 [(组名, PSE值), ...]
    """
```

---

### core/analysis.py

统计分析工具模块。

#### two_way_anova

```python
def two_way_anova(
    df: pd.DataFrame,
    factors: Optional[List[str]] = None,
    units: Optional[List[str]] = None,
    p_value_for_anova: float = 0.05
) -> List[str]:
    """
    双因素ANOVA分析
    
    Args:
        df: 数据DataFrame
        factors: 因素列表（默认: ['bt_group', 'inter_group']）
        units: 单元列表（默认: 所有列）
        p_value_for_anova: p值阈值（默认: 0.05）
    
    Returns:
        List[str]: 通过ANOVA的单元列表
    
    Example:
        >>> selected_units = two_way_anova(df, p_value_for_anova=0.01)
        >>> print(f"通过ANOVA的单元数: {len(selected_units)}")
    """
```

#### find_pn

```python
def find_pn(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    查找Preferred Number (PN)单元
    
    Args:
        df: 数据DataFrame（行为样本，列为单元）
    
    Returns:
        Dict[str, List[str]]: PN字典，键为PN值，值为单元列表
    
    Example:
        >>> pn_dict = find_pn(responses)
        >>> for pn, units in pn_dict.items():
        ...     print(f"PN={pn}: {len(units)} 个单元")
    """
```

#### normalize_all

```python
def normalize_all(
    df: pd.DataFrame,
    dim: int = 0,
    drop_neg: bool = False
) -> pd.DataFrame:
    """
    归一化DataFrame
    
    Args:
        df: 数据DataFrame
        dim: 归一化维度（0=列，1=行）
        drop_neg: 是否丢弃负值
    
    Returns:
        pd.DataFrame: 归一化后的DataFrame
    
    Example:
        >>> normalized_df = normalize_all(df, dim=0, drop_neg=False)
    """
```

#### mean_df

```python
def mean_df(
    df: pd.DataFrame,
    dim: int = 1,
    ind_start: int = 1,
    return_se: int = 0,
    return_std: int = 0,
    ind_end: Optional[int] = None,
    pn_dict: Optional[Dict[str, List[str]]] = None
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    计算DataFrame的均值
    
    Args:
        df: 数据DataFrame
        dim: 维度（0=列，1=行）
        ind_start: 索引起始位置
        return_se: 是否返回标准误差
        return_std: 是否返回标准差
        ind_end: 索引结束位置
        pn_dict: PN字典（用于按PN分组）
    
    Returns:
        pd.DataFrame 或 (pd.DataFrame, pd.DataFrame) 元组
    """
```

---

## 工具模块

### utils/file_utils.py

文件操作和工具函数。

#### make_dir

```python
def make_dir(pa: str, d: str) -> str:
    """
    创建目录（如果不存在）
    
    Args:
        pa: 父目录路径
        d: 目录名称
    
    Returns:
        str: 完整目录路径
    """
```

#### save_pkl

```python
def save_pkl(path: str, save_object: Any) -> None:
    """
    保存对象到pickle文件（追加模式）
    
    Args:
        path: 文件路径
        save_object: 要保存的对象
    """
```

---

### utils/path_manager.py

路径管理模块。

#### get_path_manager

```python
def get_path_manager() -> PathManager:
    """
    获取路径管理器实例（单例模式）
    
    Returns:
        PathManager: 路径管理器实例
    
    Example:
        >>> path_mgr = get_path_manager()
        >>> data_path = path_mgr.get_data_path('base', create=True)
    """
```

#### PathManager.get_data_path

```python
def get_data_path(self, key: str, create: bool = False) -> str:
    """
    获取数据路径
    
    Args:
        key: 路径键（如 'base', 'exp_f50_rep10'）
        create: 是否自动创建目录
    
    Returns:
        str: 路径字符串
    """
```

---

## 训练模块

### training/trainers.py

统一训练接口。

#### StandardTrainer

```python
class StandardTrainer(BaseTrainer):
    """
    标准训练器实现
    
    Args:
        model: PyTorch模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器（可选）
        config: 训练配置字典
            - learning_rate (float): 学习率
            - epochs (int): 训练轮数
            - use_cuda (bool): 是否使用CUDA
    
    Example:
        >>> trainer = StandardTrainer(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     config={'learning_rate': 0.01, 'epochs': 10}
        ... )
        >>> history = trainer.train(save_path='./checkpoints')
    """
```

#### BaseTrainer.train

```python
def train(self, save_path: Optional[str] = None) -> Dict[str, List[float]]:
    """
    训练模型
    
    Args:
        save_path: 模型保存路径（可选）
    
    Returns:
        Dict[str, List[float]]: 训练历史 {'loss': [...], 'acc': [...]}
    """
```

---

### training/model_registry.py

模型注册机制。

#### ModelRegistry

```python
class ModelRegistry:
    """
    模型注册表
    
    支持注册和获取模型工厂函数
    """
    
    @classmethod
    def register(cls, name: str, factory: Callable) -> None:
        """
        注册模型工厂函数
        
        Args:
            name: 模型名称
            factory: 模型工厂函数
        """
    
    @classmethod
    def get(cls, name: str, **kwargs) -> nn.Module:
        """
        获取模型实例
        
        Args:
            name: 模型名称
            **kwargs: 模型参数
        
        Returns:
            nn.Module: 模型实例
        """
    
    @classmethod
    def list_models(cls) -> List[str]:
        """
        列出所有已注册的模型
        
        Returns:
            List[str]: 模型名称列表
        """
```

---

### training/model_init.py

模型初始化。

#### create_model

```python
def create_model(
    model_name: str,
    pretrained: bool = False,
    num_classes: int = 10,
    init_weights: Optional[Dict[str, float]] = None,
    freeze_features: bool = False
) -> nn.Module:
    """
    创建模型
    
    Args:
        model_name: 模型名称（'alexnet', 'vgg16', 'hcnn', 'densenet121'）
        pretrained: 是否使用预训练权重
        num_classes: 分类数量
        init_weights: 权重初始化参数 {'mean': 0.0, 'std': 0.01}
        freeze_features: 是否冻结特征层
    
    Returns:
        nn.Module: 模型实例
    
    Example:
        >>> model = create_model('alexnet', pretrained=False, num_classes=10)
        >>> model = create_model('vgg16', pretrained=True, num_classes=100)
    """
```

#### init_model_from_config

```python
def init_model_from_config(config: Dict[str, Any]) -> nn.Module:
    """
    从配置字典初始化模型
    
    Args:
        config: 配置字典
            - model_name (str): 模型名称
            - pretrained (bool): 是否预训练
            - num_classes (int): 分类数量
            - init_weights (dict): 权重初始化参数
    
    Returns:
        nn.Module: 模型实例
    """
```

---

## 📝 更多信息

- 查看 `core/模块职责说明.md` 了解模块职责
- 查看 `examples/` 目录了解使用示例
- 查看 `README.md` 了解项目概览

---

**最后更新**: 2024年12月29日

