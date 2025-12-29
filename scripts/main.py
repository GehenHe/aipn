# _*_ coding:utf-8 _*_
'''
@author: Ming
@time: 12.02.2021
@target: ________
      __      __
     &&&     &&&              &&
    && $$   $$ &&            &&
   &&   $$ $$   &&          &&
  &&     $$$     &&        &&
 &&      £¤       &&      &&
&&                 &&    &&&&&&&&&&&&
'''
# _*_ coding:utf-8 _*_
import help_analysis_api as ha_api
import warnings
import torch
import torch.nn as nn
import help_api
import os
import pandas as pd
import framework_api

# requirement always,do not change
warnings.filterwarnings("ignore")
import torchvision.models as models
import s1_repeat as stage_one_repeat

# 导入配置系统
try:
    from utils.path_manager import get_path_manager
    from config import get_config
    USE_CONFIG_SYSTEM = True
except ImportError:
    # 向后兼容：如果配置系统不可用
    USE_CONFIG_SYSTEM = False

def feature_model(model_name):
    # alex = models.alexnet(pretrained=True)
    # torch.save(alex.state_dict(), os.path.join('./feature_model', 'alexnet' + '.pkl'))
    dp = './feature_model'
    mp = os.path.join(dp,model_name+'.pkl')
    if model_name == 'alexnet':
        model = models.AlexNet()
        model.load_state_dict(torch.load(mp))
    elif model_name == 'vgg19':
        model = models.vgg19()
        model.load_state_dict(torch.load(mp))
    elif model_name == 'vgg19_bn':
        model = models.vgg19_bn()
        model.load_state_dict(torch.load(mp))
    else:
        model = models.alexnet()
        means = 0
        stds = 0.025
        for ly in model.features:
            if isinstance(ly, nn.Conv2d):
                ly.weight.data.normal_(means, stds)
                ly.weight.requires_grad_(requires_grad=False)
                ly.bias.data.normal_(means, stds)
                ly.bias.requires_grad_(requires_grad=False)
    model.eval()
    return model
def feature_df_0():
    # resp of stage one
    nasr_factors = [1]
    nasr_factors.extend([i for i in range(2, 31, 2)])
    groups_cd = ['cd0', 'cd1', 'cd2']
    model_name = 'alexnet'
    model = feature_model(model_name)
    set_layer_want = 12
    for rep_seed in range(1,11):
        # 使用路径管理器获取数据路径（如果可用）
        if USE_CONFIG_SYSTEM:
            try:
                path_mgr = get_path_manager()
                exp_f50_base = path_mgr.get_data_path('exp_f50_rep10')
                cd_data_path = os.path.join(exp_f50_base, f'f50_rp_{str(rep_seed).zfill(2)}')
            except (KeyError, Exception) as e:
                # 如果路径配置不存在，使用默认路径（向后兼容）
                cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_' + str(rep_seed).zfill(2)
        else:
            # 向后兼容：使用硬编码路径
            cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_' + str(rep_seed).zfill(2)
        cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path,
                                                              set_layer_want=set_layer_want,factors=nasr_factors,groups=groups_cd
                                                              )
        cd_resp.to_csv(os.path.join('feature_df', 'nasr_'+str(rep_seed).zfill(2)+model_name+str(set_layer_want)+'_df.csv'), index=True, header=True)
def feature_df_1():
    model_name = 'alexnet'
    model = feature_model(model_name)
    set_layer_want = 12
    for rep_seed in range(1,11):
        # 使用路径管理器获取数据路径（如果可用）
        if USE_CONFIG_SYSTEM:
            try:
                path_mgr = get_path_manager()
                exp_f50_base = path_mgr.get_data_path('exp_f50_rep10')
                cd_data_path = os.path.join(exp_f50_base, f'f50_rp_{str(rep_seed).zfill(2)}')
            except (KeyError, Exception) as e:
                # 如果路径配置不存在，使用默认路径（向后兼容）
                cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_' + str(rep_seed).zfill(2)
        else:
            # 向后兼容：使用硬编码路径
            cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_' + str(rep_seed).zfill(2)
        cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path,
                                                              set_layer_want=set_layer_want
                                                              )
        cd_resp.to_csv(os.path.join('feature_df', 'data_'+str(rep_seed).zfill(2)+model_name+str(set_layer_want)+'_df.csv'), index=True, header=True)
def feature_df_2():
    model_name = 'alexnet'
    model = feature_model(model_name)
    set_layer_want = 12
    for rep_seed in [39,55]:
        # 使用路径管理器获取数据路径（如果可用）
        if USE_CONFIG_SYSTEM:
            try:
                path_mgr = get_path_manager()
                # 注意：exp_rep10 路径需要在 paths.yaml 中配置
                # 如果未配置，使用默认路径
                cd_data_path = os.path.join(path_mgr.get_data_path('base'), 'exp_rep10', f'{str(rep_seed).zfill(2)}')
            except (KeyError, Exception) as e:
                # 如果路径配置不存在，使用默认路径（向后兼容）
                print(f"警告: 无法从配置获取路径，使用默认路径。错误: {e}")
                cd_data_path = '/data3/AI/projects/AUG/data/exp_rep10/' + str(rep_seed).zfill(2)
        else:
            # 向后兼容：使用硬编码路径
            cd_data_path = '/data3/AI/projects/AUG/data/exp_rep10/' + str(rep_seed).zfill(2)
        cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path,
                                                              set_layer_want=set_layer_want
                                                              )
        cd_resp.to_csv(os.path.join('feature_df', 'data_'+str(rep_seed).zfill(2)+model_name+str(set_layer_want)+'_df.csv'), index=True, header=True)

def feature_df(df_name,units=None,cd_data_path=None,na_save=None,set_layer_want=None):
    dp = os.path.join('./feature_df',df_name)
    if os.path.exists(dp):
        cd_resp = pd.read_csv(dp, index_col=0, header=0)
    else:
        model = feature_model(model_name=na_save)
        cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path,
                                                              set_layer_want=set_layer_want)
        cd_resp.to_csv(dp, index=True, header=True)
    if units is not None:
        pn_df = cd_resp[units]
    else:
        pn_df = cd_resp
    return pn_df

def rep_anova(rep_seed,na_save='alexnet'):
    current_path = os.getcwd()
    data_path = os.path.join(current_path, 'data')
    # task one conditions data
    set_layer_want = 12
    p_value_for_anova = 0.01
    exp_name = 'final_run'
    stds = 'pt'
    model_name = na_save + str(stds)[-2:] + '_' + 'ly' + str(set_layer_want) + '_' + 'r' + str(rep_seed).zfill(2)
    exp_output_path = help_api.make_dir(current_path, 'resp_output')
    exp_output_path = help_api.make_dir(exp_output_path, exp_name)
    script_output_path = help_api.make_dir(exp_output_path, model_name)

    cd_df_path = os.path.join('./feature_df','nasr_'+str(rep_seed).zfill(2)+na_save+str(set_layer_want)+'_df.csv')
    cd_resp = pd.read_csv(cd_df_path, index_col=0, header=0)
    # mul ANOVA
    mul_anova = stage_one_repeat.stage_one_anova(cd_resp, p_value_for_anova, mul_p=False)
    mul_anova_select_resp = cd_resp[mul_anova]
    ha_api.store_units(model_name, mul_anova)

    pn_tot, pn_list, pn_dict = stage_one_repeat.stage_one(mul_anova_select_resp, exp_output_path, script_output_path)
    # pn_tot,[pn_list,pn_dict,num_se_units]

    from gaussian_for_tuning import gas_fit_program
    gas_fit_program(pn_tot, script_output_path)

# def pn_consistency(na_save='alexnet'):
#     model = feature_model(model_name=na_save)
#     set_layer_want = 12
#     from pn_consistency import pn_consistency_in_ori_new
#     test_data_path = '/data3/AI/projects/may/data/exp_fig_num050/'
#     # test_df = feature_df(na_save+'test_50.csv',cd_data_path=test_data_path,na_save=na_save,set_layer_want=set_layer_want)
#     test_df = framework_api.get_dir_response_select_layer_select_units(model=model, data_path=test_data_path,
#                                                                        set_layer_want=set_layer_want,
#                                                                        select_units=mul_anova, factors=nasr_factors,
#                                                                        groups=groups_cd)
#     ori = ha_api.mean_df(df=mul_anova_select_resp, dim=1, ind_end=5)
#     ori_total = ha_api.mean_df(df=ori, dim=1, ind_start=4, ind_end=5)
#     test_mean = ha_api.mean_df(df=test_df[mul_anova], dim=1, ind_end=5)
#     test_total = ha_api.mean_df(df=test_mean, dim=1, ind_start=4, ind_end=5)
#     ori_total.index = ['tot' + x for x in ori_total.index]
#     test_total.index = ['tot' + x for x in test_total.index]
#     exp_sp = help_api.make_dir(script_output_path, 'pn_test_new_old_cd0')
#     pn_consistency_in_ori_new(x_label='new_cd0', y_label='old_cd0', new_data_df=test_mean, new_data_group='cd0',
#                               pn_list=pn_list, script_output_path=script_output_path, ori_df=ori, ori_group='cd0',
#                               save_path=exp_sp)
#     exp_sp = help_api.make_dir(script_output_path, 'pn_test_new_old_tot')
#     pn_consistency_in_ori_new(x_label='new_tot', y_label='ori_tot', new_data_df=test_total, new_data_group='tot',
#                               pn_list=pn_list, script_output_path=script_output_path, ori_df=ori_total, ori_group='tot',
#                               save_path=exp_sp)
#
#     # color test
#     test_data_path = '/data3/AI/projects/may/data/color_test_516/'
#     color_groups = ['hei', 'hui']
#     color_test_df = framework_api.get_dir_response_select_layer_select_units(model=model, data_path=test_data_path,
#                                                                              set_layer_want=set_layer_want,
#                                                                              select_units=mul_anova,
#                                                                              factors=nasr_factors,
#                                                                              groups=color_groups)
#     mean_length = len(color_groups[0]) + 2
#     test_mean = ha_api.mean_df(df=color_test_df[mul_anova], dim=1, ind_end=mean_length)
#
#     # 黑灰要对比，黑灰通过换DF可以和其他的数据对比
#     exp_sp = help_api.make_dir(script_output_path, 'pn_test_color_cd0')
#     pn_consistency_in_ori_new(x_label='new_cd0', y_label='old_cd0', new_data_df=test_mean, new_data_group='hui',
#                               pn_list=pn_list, script_output_path=script_output_path, ori_df=test_mean, ori_group='hei',
#                               save_path=exp_sp)
#
#
#
#     pass



# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    pass