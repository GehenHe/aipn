"""
主执行脚本 - 使用配置系统（重构版本）
这是原始 a0_run_in_seq.py 的配置系统集成版本
保持向后兼容，同时支持新的配置系统
"""
# 导入兼容性模块（确保旧导入仍然工作）
import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from utils import compat_imports
except ImportError:
    # 向后兼容：尝试从根目录导入
    try:
        import compat_imports
    except ImportError:
        pass

# 尝试使用新的导入方式，如果失败则使用旧的
try:
    from pipelines.sequential import find_pn, train_num_comparator, exp_PO_NS_all
    from utils.path_manager import get_path_manager
    from config import get_config
    USE_NEW_IMPORTS = True
except ImportError:
    # 向后兼容：使用旧的导入方式
    from a10_find_pn import find_pn
    from a20_comparer import train_num_comparator
    from a40_PO_exps import exp_PO_NS_all
    USE_NEW_IMPORTS = False

import os


# 使用配置系统获取路径（如果可用）
if USE_NEW_IMPORTS:
    try:
        path_mgr = get_path_manager()
        run_cifar_dir = path_mgr.get_output_path('run_cifar', create=True)
        model_base = path_mgr.get_model_path('feature_models', create=True)
        model_path_pre = model_base + '/'
        save_dir_pre = run_cifar_dir + '/'
        dir_pre = run_cifar_dir
        pre_dir = run_cifar_dir + '/'
        print(f"使用配置系统:")
        print(f"  模型路径: {model_path_pre}")
        print(f"  输出路径: {save_dir_pre}")
    except Exception as e:
        print(f"警告: 配置系统初始化失败，使用默认路径。错误: {e}")
        model_path_pre = './run_cifar/'
        save_dir_pre = './run_cifar/'
        dir_pre = './run_cifar'
        pre_dir = './run_cifar/'
else:
    # 向后兼容：使用默认路径
    model_path_pre = './run_cifar/'
    save_dir_pre = './run_cifar/'
    dir_pre = './run_cifar'
    pre_dir = './run_cifar/'

for i in range(6,10):
    exp_name = 'default_init_V' + str(i).zfill(2)
    
    # 构建模型目录路径
    if USE_NEW_IMPORTS and 'model_base' in locals():
        exp_model_dir = os.path.join(model_base, exp_name)
    else:
        exp_model_dir = os.path.join('./run_cifar/feature_models', exp_name)
    
    if not os.path.exists(exp_model_dir):
        print(f"警告: 模型目录不存在: {exp_model_dir}")
        continue
    
    all_models = os.listdir(exp_model_dir)
    # eps = [1,2,3,4,5,6,7,8,9,10]
    eps = []
    eps.extend([i for i in range(0, 121, 5)])
    eps = ['EP' + str(x).zfill(3) for x in eps]
    use_acc_models = [x for x in all_models if x[:5] in eps]
    use_acc_models = [x[:-4] for x in use_acc_models if x.endswith('.pkl')]
    # use_acc_models = ['acc_00', 'acc_02', 'acc_10', 'acc_13', 'acc_19', 'acc_23', 'acc_30', 'acc_35', 'acc_40',]
    print(f"实验: {exp_name}")
    print(f"使用的模型: {use_acc_models[:5]}... (共{len(use_acc_models)}个)")
    
    find_pn(exp_name, use_acc_models=use_acc_models, re_run=False,
            model_path_pre=model_path_pre, save_dir_pre=save_dir_pre)

    # 0,1,2
    exp_names = ['default_init_V' + str(i).zfill(2)]
    for exp_name in exp_names:
        # use_acc_models = os.listdir('/data3/AI/projects/ming/resp_output'+'/'+exp_name)
        _ = train_num_comparator(exp_name, use_acc_models=None, auto_continue=False,
                                 auto_pre_trained=True, dir_pre=dir_pre)
        # _ = train_sampled_num_comparator(exp_name, use_acc_models=None, auto_continue=False,
        #                                  auto_pre_trained=True,)

    # exp_names = ['default_init_V' + str(i).zfill(2) for i in range(1)]
    for exp_name in exp_names:
        # use_acc_models = os.listdir('/data3/AI/projects/ming/resp_output'+'/'+exp_name)
        # _ = exp_PO_NS_sampled_units(exp_name, feature_model_names=None)
        # exp_name = 'exp_init_para_V4'
        exp_PO_NS_all(exp_name, pre_dir=pre_dir)
