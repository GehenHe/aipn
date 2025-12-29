# _*_ coding:utf-8 _*_
import help_analysis_api as ha_api
import help_api
import pandas as pd
import os
import numpy as np
import torch
import warnings
import datetime as dt
import matplotlib.pyplot as plt

# requirement always,do not change
warnings.filterwarnings("ignore")
exp_name = 'same_pos_acg'
model_name = 'alex_c2_na_64' # 2 category, norm_all, 64 accuracy
# path
current_path = os.getcwd()
data_path = os.path.join(current_path, 'data')
exp_data_path = os.path.join(data_path, exp_name)

exp_output_path = help_api.make_dir(current_path, 'resp_output')
exp_output_path = help_api.make_dir(exp_output_path,exp_name)
exp_output_path = help_api.make_dir(exp_output_path, model_name)
figure_output = help_api.make_dir(current_path,'fig_output')
figure_output = help_api.make_dir(figure_output,exp_name)
figure_output = help_api.make_dir(figure_output,model_name)
# change according to model name
from pretrained import pre_alexnet_ML_with_norm_all
model = pre_alexnet_ML_with_norm_all(2)

# model.state_dict()
#model name
model_accuracy = model_name[-2:]
load_model_path = r'/data/home/mlzhang/PycharmProjects/catvsdog/catgory2_alex_n_model' # here because I write wrong about n and na
load_model_path = load_model_path+'/'+model_accuracy+'/'+model_accuracy+'.pkl'
if torch.cuda.is_available():
    model.load_state_dict(torch.load(load_model_path))
else:
    model.load_state_dict(torch.load(load_model_path,map_location='cpu'))
# model.state_dict()
model.eval()
# groups
groups_cd = ['cd0', 'cd1', 'cd2', 'cd3']
# cd_resp = ha_api.get_dir_response(model=model, data_path=exp_data_path, groups=groups_cd)
# cd_resp.to_csv(os.path.join(exp_output_path,'cd_groups_all_resp.csv'), header=True, index=True)
cd_resp = pd.read_csv(os.path.join(exp_output_path, 'cd_groups_all_resp.csv'), index_col=0, header=0)
groups_tp = ['tp0', 'tp1', 'tp2', 'tp3','tp4','tp5','tp6']
# tp_resp = ha_api.get_dir_response(model=model, data_path=exp_data_path, groups=groups_tp)
# tp_resp.to_csv(os.path.join(exp_output_path,'tp_groups_all_resp.csv'), header=True, index=True)
tp_resp = pd.read_csv(os.path.join(exp_output_path, 'tp_groups_all_resp.csv'), index_col=0, header=0)
if True:
    # test ind
    test_name = 'cd227015'
    test_data = exp_data_path + '/' + test_name[:3] + '/' + test_name[3:5] + '/' + test_name[5:8] + '.png'
    img = ha_api.read_img_to_tensor(test_data)
    resp_test = model.get_response(img)[0]
    # resp_test = resp_test.view(resp_test.size(0), -1)[0].cpu().detach().numpy()
    c = sum(resp_test == cd_resp.loc[test_name, :])
    if c != cd_resp.shape[1]:
        print('wrong data process')
        # exit()

# tdf = cd_resp.copy()
cd_resp = ha_api.normalize_in_group(cd_resp)

#ANOVA
bt_group = [x[0:3] for x in cd_resp.index]
inter_group = [x[3:5] for x in cd_resp.index]
df_resp = cd_resp.copy()
df_resp['bt_group'] = bt_group
df_resp['inter_group'] = inter_group

twANOVA_select = ha_api.two_way_anova(df_resp, factors=['bt_group', 'inter_group'])
twANOVA_select_resp = cd_resp[twANOVA_select]

import help_api as ha
ha.write_ind(twANOVA_select,exp_output_path+'twanova')

del df_resp
corr_select = ha_api.find_corr_across_group_units(df=cd_resp, groups=groups_cd,p_requirement=0.05)
corr_select_resp = cd_resp[corr_select]
ha.write_ind(corr_select,exp_output_path+'corrselect')

final_select = [x for x in corr_select if x in twANOVA_select]
print('the num_select find under both anova&corr is:',len(final_select))
if len(final_select)<1000:
    final_select = twANOVA_select
final_select_resp = cd_resp[final_select]
final_select_resp.to_csv(os.path.join(exp_output_path, 'final_select_resp.csv'), header=True, index=True)
# final_select_resp = pd.read_csv(os.path.join(exp_output_path, 'final_select_resp.csv'), header=True, index=True)
#do max rearange
before_do_max = final_select_resp.copy()
do_max = ha_api.mean_df(df=final_select_resp,dim=1,ind_end=5)
final_select_resp = ha_api.pn_compare_across_group(do_max,groups=groups_cd,xran=5)

# meaned then normalized then ana called method 1
m1_df = ha_api.mean_df(df=final_select_resp,dim=1,ind_end=5)
m1_norm = ha_api.normalize_in_group(m1_df,groups = groups_cd)
m1_total = ha_api.mean_df(df=m1_norm,dim=1,ind_start=4,ind_end=5)
# find_pn
if True:
    num_se_units = m1_total.columns
    x_list = [int(x) for x in range(1,31)]
    pn_dict = ha_api.find_pn(m1_total,x_list)
    pn_list = list(pn_dict.keys())
    pn_back_up = pn_dict.copy()

    # plot pn_units distribution
    pn_num_list = [len(pn_dict[i]) for i in pn_list]
    plt.bar(x_list,pn_num_list)
    plt.savefig(figure_output+'pn_distribution.png')
    plt.close()

m1_total.index = ['tot'+x for x in m1_total.index]
m1 = pd.concat([m1_norm,m1_total],axis=0)

groups_cd_tot = ['cd0', 'cd1', 'cd2', 'cd3', 'tot']
clear_pn_units = list(m1_df.columns)
for p in pn_list:
    pn_dict[p] = ha_api.erase_0_res(pn_dict[p],clear_pn_units)

unit_figs = help_api.make_dir(figure_output,'unit_resp_m1')
for pn in pn_list:
    pn_units = pn_dict[pn]
    print(pn)
    if pn !=[]:
        ha_api.plot_df_across_groups(m1[pn_units],groups=groups_cd_tot,save_path=unit_figs)
    # single pn unit across all pn

pn_figs = help_api.make_dir(figure_output,'pn_tuning_m1')
pn_m1 = ha_api.mean_df(df=m1,dim=0,pn_dict=pn_dict) # avg for units have the same pn
ha_api.plot_df_across_groups(pn_m1,groups=groups_cd_tot,save_path=pn_figs)

# m2
m2_norm = ha_api.normalize_in_group(final_select_resp,groups = groups_cd)
m2_df = ha_api.mean_df(df=m2_norm,dim=1,ind_end=5)

m2_total = ha_api.mean_df(df=m2_df,dim=1,ind_start=4,ind_end=5)
# find_pn
num_se_units = m2_total.columns
x_list = [int(x) for x in range(1,31)]
pn_dict = ha_api.find_pn(m2_total,x_list)
pn_list = list(pn_dict.keys())
# plot pn_units distribution
pn_num_list = [len(pn_dict[i]) for i in pn_list]
plt.bar(x_list,pn_num_list)
plt.savefig(figure_output+'/pn_dis_m2.png')
plt.close()

m2_total.index = ['tot'+x for x in m2_total.index]
m2 = pd.concat([m2_df,m2_total],axis=0)
unit_figs = help_api.make_dir(figure_output,'unit_resp_m2')
for pn in pn_list:
    pn_units = pn_dict[pn]
    print(pn)
    if pn !=[]:
        ha_api.plot_df_across_groups(m2[pn_units],groups=groups_cd_tot,save_path=unit_figs)
    # single pn unit across all pn
pn_figs = help_api.make_dir(figure_output,'pn_tuning_m2')
pn_m2 = ha_api.mean_df(df=m2,dim=0,pn_dict=pn_dict) # avg for units have the same pn
ha_api.plot_df_across_groups(pn_m2,groups=groups_cd_tot)

#topo
if True:
    pn_dict = pn_back_up.copy()
    pn_list = list(pn_dict.keys())
    groups_tp = ['tp0', 'tp1', 'tp2', 'tp3', 'tp4', 'tp5', 'tp6']
    # tp_resp = pd.read_csv(os.path.join(exp_output_path, 'tp_groups_all_resp.csv'), index_col=0, header=0)
    all_selected_units = []
    for pn in pn_list:
        pn_unit = pn_dict[pn]
        all_selected_units.extend(pn_unit)

tp_select = tp_resp[all_selected_units]
# two norm!!!!!!!!!!!!!!!!!!!!
tp_norm = ha_api.normalize_in_group(tp_select,groups=groups_tp)
# like m1
tp_mn = ha_api.mean_df(tp_norm,ind_end=5)
tp_norm = ha_api.normalize_in_group(tp_mn,groups=groups_tp)
clear_pn_units = list(tp_norm.columns)
for p in pn_list:
    pn_dict[p] = ha_api.erase_0_res(pn_dict[p],clear_pn_units)

tp_norm_pn_av = ha_api.mean_df(df=tp_norm,dim=0,pn_dict=pn_dict) # avg for units have the same pn
tp_norm_pn_av = ha_api.normalize_in_group(tp_norm_pn_av)

tp_save_fig = help_api.make_dir(figure_output,'tp_xpn_figs')
ha_api.plot_ig_across_group(tp_norm_pn_av,save_name=tp_save_fig)

tp_save_fig = help_api.make_dir(figure_output,'tp_pn_tuning')
ha_api.plot_df_across_groups(tp_norm_pn_av,groups=groups_tp,save_path=tp_save_fig)