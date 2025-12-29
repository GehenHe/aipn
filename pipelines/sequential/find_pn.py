# _*_ coding:utf-8 _*_
import warnings
import torch
import help_api
import os
import numpy as np
import framework_api
import pandas as pd
# requirement always,do not change
warnings.filterwarnings("ignore")
import torchvision.models as models
import s1_repeat

# 导入配置系统
try:
    from utils.path_manager import get_path_manager
    from config import get_config
    USE_CONFIG_SYSTEM = True
except ImportError:
    # 向后兼容：如果配置系统不可用，使用默认值
    USE_CONFIG_SYSTEM = False

# 从配置获取参数，如果配置系统不可用则使用默认值
if USE_CONFIG_SYSTEM:
    try:
        config = get_config()
        num_classes = config.get('model', {}).get('num_classes', 10)
        default_layer = config.get('model', {}).get('default_layer', 12)
        p_value_default = config.get('analysis', {}).get('p_value_for_anova', 0.01)
    except:
        num_classes = 10
        default_layer = 12
        p_value_default = 0.01
else:
    num_classes = 10
    default_layer = 12
    p_value_default = 0.01

def find_pn(exp_name,use_acc_models,re_run=False,rp=3,model_path_pre='./',save_dir_pre='./'):
    # exp_name = 'kaiming_V0'
    # use_acc_models = ['acc_00', 'acc_02', 'acc_10', 'acc_13', 'acc_19', 'acc_23', 'acc_30', 'acc_35', 'acc_40',]
    # re_run = False   # re run the exp? or not
    for feature_model_name in use_acc_models:
        np.random.seed(15)
        rep_seed = int(rp)+1
        
        # 使用路径管理器获取数据路径（如果可用）
        if USE_CONFIG_SYSTEM:
            try:
                path_mgr = get_path_manager()
                exp_f50_base = path_mgr.get_data_path('exp_f50_rep10')
                cd_data_path = os.path.join(exp_f50_base, f'f50_rp_{str(rep_seed).zfill(2)}')
            except (KeyError, Exception) as e:
                # 如果路径配置不存在，使用默认路径（向后兼容）
                print(f"警告: 无法从配置获取路径，使用默认路径。错误: {e}")
                cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_' + str(rep_seed).zfill(2)
        else:
            # 向后兼容：使用硬编码路径
            cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_' + str(rep_seed).zfill(2)


        pre = False
        model = models.alexnet(pretrained=pre, num_classes=num_classes)
        model.load_state_dict(
            torch.load(model_path_pre+'feature_models/'+ exp_name + '/' + feature_model_name + '.pkl',
                       map_location='cpu'))
        p_value_for_anova = p_value_default
        set_layer_want = default_layer
        feature_model_name = feature_model_name
        model_name = feature_model_name
        print(model_name)
        model.eval()
        # path
        current_path = os.getcwd()
        data_path = os.path.join(current_path, 'data')
        # task one conditions data
        exp_output_path = help_api.make_dir(current_path, save_dir_pre+'resp_output')
        exp_output_path = help_api.make_dir(exp_output_path, exp_name)
        script_output_path = os.path.join(exp_output_path,model_name)

        run_find_pn = True

        if os.path.exists(script_output_path):
            if not re_run:
                run_find_pn = False
        if run_find_pn:
            script_output_path = help_api.make_dir(exp_output_path, model_name)
            print(script_output_path)
            nasr_save_path = os.path.join(script_output_path ,'nasr_50df.csv')
            nasr_factors = [1]
            nasr_factors.extend([i for i in range(2, 31, 2)])
            groups_cd = ['cd0', 'cd1', 'cd2']
            if not os.path.exists(nasr_save_path):
                cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path,
                                                                      set_layer_want=set_layer_want,
                                                                      factors=nasr_factors, groups=groups_cd)
                # import pandas as pd
                # cd_resp = pd.read_csv('/data3/AI/projects/p2022/resp_output/exp_init_para/stds0.035/nasr_50df.csv',header=0,index_col=0)
                mul_anova = s1_repeat.stage_one_anova(cd_resp, p_value_for_anova, mul_p=True)

                pn_units = mul_anova
                nasr_50df = cd_resp[pn_units]
                nasr_50df.to_csv(os.path.join(script_output_path, 'nasr_50df.csv'), header=True, index=True)
                pn_tot, pn_list, pn_dict = s1_repeat.stage_one(nasr_50df, script_output_path, show=False)
                # %%
                from gaussian_for_tuning import gas_fit_program
                gas_fit_program(pn_tot, script_output_path, show=False)
            else:
                nasr_50df = pd.read_csv(nasr_save_path,header=0,index_col=0)
                pn_units = list(nasr_50df.columns)
            # cd_data_path 已在上面定义，这里不需要重新定义
            # 但如果需要，可以再次使用路径管理器获取
            all_resp = framework_api.get_dir_response_select_layer_select_units(model=model, data_path=cd_data_path,
                                                                                set_layer_want=set_layer_want,
                                                                                select_units=pn_units, groups=groups_cd)
            all_resp.to_csv(os.path.join(script_output_path, '50img_df.csv'), header=True, index=True)
            # rep200f = '/data3/AI/projects/oct/data/rep200f'
            #
            # all_resp = framework_api.get_dir_response_select_layer_select_units(model=model, data_path=rep200f,
            #                                                                    set_layer_want=set_layer_want,
            #                                                                     select_units=pn_units, groups=groups_cd)
            # all_resp.to_csv(os.path.join(script_output_path, '199df.csv'), header=True, index=True)
            print(all_resp.shape)
            # _,_,_ = s1_repeat.stage_one(nasr_50df,script_output_path,show=True)

if __name__ =="__main__":
    for i in range(1):
        exp_name = 'default_init_V'+str(i).zfill(2)
        all_models = os.listdir('./run_cifar/feature_models/'+exp_name)
        # eps = [1,2,3,4,5,6,7,8,9,10]
        eps = []
        eps.extend([i for i in range(0,121,5)])
        eps = ['EP'+str(x).zfill(3) for x in eps]
        use_acc_models = [x for x in all_models if x[:5] in eps]
        use_acc_models = [x[:-4] for x in use_acc_models]
        # use_acc_models = ['acc_00', 'acc_02', 'acc_10', 'acc_13', 'acc_19', 'acc_23', 'acc_30', 'acc_35', 'acc_40',]
        print(use_acc_models)
        find_pn(exp_name,use_acc_models=use_acc_models,re_run=False,
                model_path_pre='./run_cifar/',save_dir_pre='./run_cifar/')