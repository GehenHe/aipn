"""
统一训练接口
提供训练基类和注册机制，支持不同模型类型的插件式训练
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Callable
from abc import ABC, abstractmethod
import os
from datetime import datetime

# 导入项目工具
try:
    from utils.file_utils import make_dir
    from config import get_config
except ImportError:
    # 向后兼容
    try:
        import help_api as file_utils
        make_dir = file_utils.make_dir
    except ImportError:
        def make_dir(path, name):
            full_path = os.path.join(path, name)
            if not os.path.exists(full_path):
                os.makedirs(full_path, exist_ok=True)
            return full_path


class BaseTrainer(ABC):
    """
    训练器基类
    所有训练器都应该继承这个基类
    """
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 test_loader: Optional[DataLoader] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        初始化训练器
        
        Args:
            model: 要训练的模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            test_loader: 测试数据加载器（可选）
            config: 训练配置字典
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # 从配置或默认值获取参数
        if config is None:
            try:
                config = get_config('training')
            except:
                config = {}
        
        self.config = {
            'learning_rate': config.get('learning_rate', 0.01),
            'epochs': config.get('epochs', 40),
            'lr_update_step': config.get('lr_update_step', 5),
            'lr_decay': config.get('lr_decay', 0.2),
            'batch_size': config.get('batch_size', 40),
            'use_cuda': config.get('use_cuda', torch.cuda.is_available()),
            **config
        }
        
        # 设置设备
        self.device = torch.device('cuda' if self.config['use_cuda'] and torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        
        # 初始化优化器和损失函数
        self._setup_optimizer()
        self._setup_criterion()
        self._setup_scheduler()
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'test_acc': []
        }
    
    def _setup_optimizer(self):
        """设置优化器"""
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config['learning_rate']
        )
    
    def _setup_criterion(self):
        """设置损失函数"""
        self.criterion = nn.CrossEntropyLoss()
        if self.device.type == 'cuda':
            self.criterion = self.criterion.cuda()
    
    def _setup_scheduler(self):
        """设置学习率调度器"""
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.config['lr_update_step'],
            gamma=self.config['lr_decay']
        )
    
    @abstractmethod
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            epoch: 当前epoch编号
            
        Returns:
            包含训练指标的字典（如 {'loss': ..., 'acc': ...}）
        """
        pass
    
    @abstractmethod
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        """
        验证模型
        
        Args:
            loader: 数据加载器
            
        Returns:
            包含验证指标的字典（如 {'loss': ..., 'acc': ...}）
        """
        pass
    
    def train(self, save_path: Optional[str] = None, 
              save_best: bool = True,
              early_stopping: Optional[Callable] = None) -> Dict[str, list]:
        """
        执行完整训练流程
        
        Args:
            save_path: 模型保存路径
            save_best: 是否保存最佳模型
            early_stopping: 早停回调函数（可选）
            
        Returns:
            训练历史字典
        """
        self.model.train()
        best_val_acc = 0.0
        
        if save_path:
            os.makedirs(save_path, exist_ok=True)
        
        print(f"开始训练，共 {self.config['epochs']} 个epoch")
        print(f"使用设备: {self.device}")
        
        for epoch in range(1, self.config['epochs'] + 1):
            print(f"\nEpoch {epoch}/{self.config['epochs']} {'-' * 50}")
            
            # 训练
            train_metrics = self.train_epoch(epoch)
            self.history['train_loss'].append(train_metrics.get('loss', 0))
            self.history['train_acc'].append(train_metrics.get('acc', 0))
            
            # 验证
            if self.val_loader:
                val_metrics = self.validate(self.val_loader)
                self.history['val_loss'].append(val_metrics.get('loss', 0))
                self.history['val_acc'].append(val_metrics.get('acc', 0))
                
                val_acc = val_metrics.get('acc', 0)
                if save_best and val_acc > best_val_acc:
                    best_val_acc = val_acc
                    if save_path:
                        torch.save(self.model.state_dict(), 
                                 os.path.join(save_path, 'best_model.pkl'))
                        print(f"保存最佳模型 (val_acc: {val_acc:.4f})")
            
            # 测试
            if self.test_loader:
                test_metrics = self.validate(self.test_loader)
                self.history['test_acc'].append(test_metrics.get('acc', 0))
            
            # 更新学习率
            self.scheduler.step()
            
            # 早停检查
            if early_stopping and early_stopping(self, epoch):
                print(f"早停触发，在第 {epoch} 个epoch停止训练")
                break
        
        # 保存最终模型
        if save_path:
            torch.save(self.model.state_dict(), 
                     os.path.join(save_path, 'final_model.pkl'))
        
        return self.history


class StandardTrainer(BaseTrainer):
    """
    标准训练器实现
    适用于大多数分类任务
    """
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data = data.to(self.device)
            target = target.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            # 打印进度
            if (batch_idx + 1) % 100 == 0:
                print(f'  Batch {batch_idx + 1}/{len(self.train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Acc: {100 * correct / total:.2f}%')
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        print(f'Train - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}')
        
        return {'loss': avg_loss, 'acc': accuracy}
    
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in loader:
                data = data.to(self.device)
                target = target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        avg_loss = total_loss / len(loader)
        accuracy = correct / total
        
        print(f'Val - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}')
        
        return {'loss': avg_loss, 'acc': accuracy}


class TrainerRegistry:
    """训练器注册表"""
    
    _trainers: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, trainer_class: type):
        """注册训练器类"""
        cls._trainers[name] = trainer_class
    
    @classmethod
    def get(cls, name: str) -> type:
        """获取训练器类"""
        if name not in cls._trainers:
            raise ValueError(f"训练器 '{name}' 未注册。可用训练器: {list(cls._trainers.keys())}")
        return cls._trainers[name]
    
    @classmethod
    def list_trainers(cls) -> list:
        """列出所有已注册的训练器"""
        return list(cls._trainers.keys())


# 注册默认训练器
TrainerRegistry.register('standard', StandardTrainer)

