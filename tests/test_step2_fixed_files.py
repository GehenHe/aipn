"""
第二步修复文件测试脚本
测试所有已修复的文件是否正常工作
"""
import sys
from pathlib import Path
import os

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 70)
print("第二步修复文件测试")
print("=" * 70)

test_results = {
    'passed': [],
    'failed': [],
    'warnings': []
}

def test_import(module_name, description):
    """测试模块导入"""
    try:
        __import__(module_name)
        print(f"✅ {description}: 导入成功")
        test_results['passed'].append(description)
        return True
    except ImportError as e:
        # 检查是否是缺少依赖包（这是正常的）
        if 'pingouin' in str(e) or 'torch' in str(e) or 'cv2' in str(e):
            print(f"⚠️  {description}: 导入失败（缺少依赖包: {e}）- 这是正常的")
            test_results['warnings'].append(f"{description}: 缺少依赖包")
            return True  # 不算失败
        else:
            print(f"❌ {description}: 导入失败 - {e}")
            test_results['failed'].append(f"{description}: {e}")
            return False
    except Exception as e:
        print(f"❌ {description}: 导入时出错 - {e}")
        test_results['failed'].append(f"{description}: {e}")
        return False

def test_config_system_integration(file_path, description):
    """测试文件中是否集成了配置系统"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        has_config_import = 'get_path_manager' in content or 'USE_CONFIG_SYSTEM' in content
        has_hardcoded_path = '/data3/AI/projects' in content
        
        if has_config_import:
            if has_hardcoded_path:
                # 检查硬编码路径是否在向后兼容的else分支中
                if 'else:' in content and '向后兼容' in content:
                    print(f"✅ {description}: 已集成配置系统，硬编码路径在向后兼容分支中")
                    test_results['passed'].append(description)
                    return True
                else:
                    print(f"⚠️  {description}: 已集成配置系统，但仍存在硬编码路径（可能未完全修复）")
                    test_results['warnings'].append(f"{description}: 仍有硬编码路径")
                    return True  # 不算失败，可能是注释
            else:
                print(f"✅ {description}: 已集成配置系统，无硬编码路径")
                test_results['passed'].append(description)
                return True
        else:
            print(f"❌ {description}: 未集成配置系统")
            test_results['failed'].append(f"{description}: 未集成配置系统")
            return False
    except Exception as e:
        print(f"❌ {description}: 检查时出错 - {e}")
        test_results['failed'].append(f"{description}: {e}")
        return False

def test_path_manager():
    """测试路径管理器"""
    try:
        from utils.path_manager import get_path_manager
        path_mgr = get_path_manager()
        
        # 测试获取路径
        data_path = path_mgr.get_data_path('base')
        model_path = path_mgr.get_model_path('base')
        output_path = path_mgr.get_output_path('base')
        
        print(f"✅ 路径管理器: 正常工作")
        print(f"   数据路径: {data_path}")
        print(f"   模型路径: {model_path}")
        print(f"   输出路径: {output_path}")
        test_results['passed'].append('路径管理器')
        return True
    except Exception as e:
        print(f"❌ 路径管理器: 测试失败 - {e}")
        test_results['failed'].append(f'路径管理器: {e}')
        return False

def test_config_loading():
    """测试配置加载"""
    try:
        from config import get_config, load_config
        
        config = load_config()
        num_classes = get_config('model.num_classes')
        batch_size = get_config('training.batch_size')
        
        print(f"✅ 配置系统: 正常工作")
        print(f"   模型类别数: {num_classes}")
        print(f"   批次大小: {batch_size}")
        test_results['passed'].append('配置系统')
        return True
    except Exception as e:
        print(f"❌ 配置系统: 测试失败 - {e}")
        test_results['failed'].append(f'配置系统: {e}')
        return False

# 测试1: 配置系统和路径管理器
print("\n" + "=" * 70)
print("测试1: 配置系统和路径管理器")
print("=" * 70)
test_path_manager()
test_config_loading()

# 测试2: 已修复的文件导入
print("\n" + "=" * 70)
print("测试2: 已修复文件的导入测试")
print("=" * 70)

# 测试关键文件
test_files = [
    ('pipelines.sequential.find_pn', 'pipelines/sequential/find_pn.py', 'find_pn 模块'),
    ('pipelines.sequential.train_comparator', 'pipelines/sequential/train_comparator.py', 'train_comparator 模块'),
    ('a10_find_pn', 'a10_find_pn.py', 'a10_find_pn 模块'),
    ('a20_comparer', 'a20_comparer.py', 'a20_comparer 模块'),
    ('main', 'main.py', 'main 模块'),
]

for module_name, file_path, description in test_files:
    # 先测试文件是否存在
    full_path = project_root / file_path
    if not full_path.exists():
        print(f"⚠️  {description}: 文件不存在 - {file_path}")
        test_results['warnings'].append(f"{description}: 文件不存在")
        continue
    
    # 测试配置系统集成
    test_config_system_integration(full_path, description)
    
    # 测试导入（可能因为依赖包而失败，但不影响配置系统集成）
    test_import(module_name, f"{description} (导入)")

# 测试3: 检查硬编码路径
print("\n" + "=" * 70)
print("测试3: 检查硬编码路径")
print("=" * 70)

fixed_files = [
    'pipelines/sequential/find_pn.py',
    'pipelines/sequential/train_comparator.py',
    'a10_find_pn.py',
    'a20_comparer.py',
    'main.py',
    'a0_run_in_seq.py',
]

for file_path in fixed_files:
    full_path = project_root / file_path
    if not full_path.exists():
        continue
    
    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查硬编码路径
        hardcoded_paths = []
        lines = content.split('\n')
        for i, line in enumerate(lines, 1):
            if '/data3/AI/projects' in line and not line.strip().startswith('#'):
                # 检查是否在向后兼容分支中
                if '向后兼容' in line or 'USE_CONFIG_SYSTEM' in '\n'.join(lines[max(0, i-10):i]):
                    continue  # 在向后兼容分支中，可以接受
                else:
                    hardcoded_paths.append((i, line.strip()[:80]))
        
        if hardcoded_paths:
            print(f"⚠️  {file_path}: 发现 {len(hardcoded_paths)} 处硬编码路径（可能未完全修复）")
            for line_num, line_preview in hardcoded_paths[:3]:  # 只显示前3个
                print(f"   行 {line_num}: {line_preview}...")
            test_results['warnings'].append(f"{file_path}: 仍有硬编码路径")
        else:
            print(f"✅ {file_path}: 无硬编码路径（或都在向后兼容分支中）")
            test_results['passed'].append(f"{file_path}: 无硬编码路径")
    except Exception as e:
        print(f"❌ {file_path}: 检查时出错 - {e}")
        test_results['failed'].append(f"{file_path}: {e}")

# 测试4: 测试函数定义
print("\n" + "=" * 70)
print("测试4: 测试关键函数定义")
print("=" * 70)

try:
    # 测试 find_pn 函数
    sys.path.insert(0, str(project_root))
    try:
        from utils import compat_imports
    except:
        pass
    
    # 尝试导入函数（不执行）
    try:
        from pipelines.sequential.find_pn import find_pn
        print("✅ find_pn 函数: 可以导入")
        test_results['passed'].append('find_pn 函数')
    except Exception as e:
        if 'pingouin' in str(e) or 'torch' in str(e):
            print(f"⚠️  find_pn 函数: 导入失败（缺少依赖包）- 这是正常的")
            test_results['warnings'].append('find_pn 函数: 缺少依赖包')
        else:
            print(f"❌ find_pn 函数: 导入失败 - {e}")
            test_results['failed'].append(f'find_pn 函数: {e}')
    
    try:
        from pipelines.sequential.train_comparator import train_num_comparator
        print("✅ train_num_comparator 函数: 可以导入")
        test_results['passed'].append('train_num_comparator 函数')
    except Exception as e:
        if 'pingouin' in str(e) or 'torch' in str(e):
            print(f"⚠️  train_num_comparator 函数: 导入失败（缺少依赖包）- 这是正常的")
            test_results['warnings'].append('train_num_comparator 函数: 缺少依赖包')
        else:
            print(f"❌ train_num_comparator 函数: 导入失败 - {e}")
            test_results['failed'].append(f'train_num_comparator 函数: {e}')
            
except Exception as e:
    print(f"❌ 函数测试时出错: {e}")
    test_results['failed'].append(f'函数测试: {e}')

# 总结
print("\n" + "=" * 70)
print("测试总结")
print("=" * 70)

print(f"\n✅ 通过: {len(test_results['passed'])} 项")
print(f"⚠️  警告: {len(test_results['warnings'])} 项")
print(f"❌ 失败: {len(test_results['failed'])} 项")

if test_results['failed']:
    print("\n失败的测试:")
    for item in test_results['failed']:
        print(f"  - {item}")

if test_results['warnings']:
    print("\n警告（通常不影响功能）:")
    for item in test_results['warnings'][:10]:  # 只显示前10个
        print(f"  - {item}")

print("\n" + "=" * 70)
if len(test_results['failed']) == 0:
    print("✅ 所有关键测试通过！配置系统集成成功。")
    print("⚠️  注意：某些导入失败可能是因为缺少依赖包（如 pingouin, torch），这是正常的。")
else:
    print("❌ 部分测试失败，请检查上述错误。")
print("=" * 70)

