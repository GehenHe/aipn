"""
主执行脚本 - 使用新的配置系统和模块结构
这是 a0_run_in_seq.py 的重构版本
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入兼容性模块（确保旧导入仍然工作）
from utils import compat_imports

# 导入新的模块
from pipelines.sequential import find_pn, train_num_comparator, exp_PO_NS_all
from utils.path_manager import get_path_manager
from config import get_config
import os


def main():
    """主执行函数"""
    # 初始化路径管理器
    path_mgr = get_path_manager()
    
    # 获取配置
    config = get_config()
    
    # 从配置获取参数
    run_cifar_dir = path_mgr.get_output_path('run_cifar', create=True)
    model_base = path_mgr.get_model_path('feature_models', create=True)
    
    # 实验版本范围（可以从配置或命令行参数获取）
    version_start = 6
    version_end = 10
    
    for i in range(version_start, version_end):
        exp_name = 'default_init_V' + str(i).zfill(2)
        
        # 构建模型路径
        exp_model_dir = os.path.join(model_base, exp_name)
        
        if not os.path.exists(exp_model_dir):
            print(f"警告: 模型目录不存在: {exp_model_dir}")
            continue
        
        # 获取所有模型
        all_models = os.listdir(exp_model_dir)
        
        # 生成epoch列表
        eps = []
        eps.extend([i for i in range(0, 121, 5)])
        eps = ['EP' + str(x).zfill(3) for x in eps]
        
        # 筛选模型
        use_acc_models = [x for x in all_models if x[:5] in eps]
        use_acc_models = [x[:-4] for x in use_acc_models if x.endswith('.pkl')]
        
        print(f"实验: {exp_name}")
        print(f"使用的模型: {use_acc_models[:5]}... (共{len(use_acc_models)}个)")
        
        # 步骤1: 查找PN单元
        find_pn(
            exp_name, 
            use_acc_models=use_acc_models, 
            re_run=False,
            model_path_pre=model_base + '/',
            save_dir_pre=run_cifar_dir + '/'
        )
        
        # 步骤2: 训练比较器
        exp_names = [exp_name]
        for exp_name in exp_names:
            _ = train_num_comparator(
                exp_name, 
                use_acc_models=None, 
                auto_continue=False,
                auto_pre_trained=True, 
                dir_pre=run_cifar_dir + '/'
            )
        
        # 步骤3: 心理物理学实验
        for exp_name in exp_names:
            exp_PO_NS_all(exp_name, pre_dir=run_cifar_dir + '/')


if __name__ == '__main__':
    main()

