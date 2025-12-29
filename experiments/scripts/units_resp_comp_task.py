import plotting_api as pla
import multi_process as mp1
import help_analysis_api as ha_api
import framework_api
import matplotlib.pyplot as plt
import os
def example_to_see_level_units_resp(use_data,pn_dict,p_number,sf_img_num,groups,ind_end_g_plus_f):
    # tp_line_group = ['tp0','tp1','tp2','tp3']
    # example to see original all data
    # 一些单元的单个图片响应,线图和点图
    pla.line_plot_df_unit_mul_trial_value_mul_groups(use_data,trial_num=sf_img_num,
                                                 units=pn_dict[p_number],groups=groups)
    pla.scatter_plot_df_unit_value_mul_groups(use_data,units=pn_dict[p_number],groups=groups)

    # example to see mean line
    mean_df_line = ha_api.mean_df(df=use_data,ind_end=ind_end_g_plus_f)
    pla.line_plot_df_unit_value_mul_groups(mean_df_line,units=pn_dict[p_number],groups=groups)

    # units highly consist across groups
    line_high_corr = get_high_corr_units(use_data,groups,r_value=0.8)
    pla.line_plot_df_unit_value_mul_groups(mean_df_line,units=line_high_corr[:25],groups=groups)

    mean_df_all_line, _ = ha_api.mean_df(df=mean_df_line, dim=0, return_se=False, pn_dict=pn_dict)
    pla.line_plot_df_mean_unit_num_dis_mul_groups(mean_df_all_line,groups=groups)

def get_high_corr_units(use_data,groups,r_value):
    for_corr_df = pla.make_corr_df(use_data, groups=groups)
    line_high_corr = mp1.multi_process_corr(for_corr_df, groups=groups, r=r_value)
    return line_high_corr
def explore_with_ori_or_exp_pn_dict(mean_df,groups,high_corr=None,pn_dict=None,save_fig_name=None,
                                    pn_decisive_group=None,save_path=None):
    if pn_dict is None:
        # need exp pn_dict
        pn_dict = framework_api.create_pn_dict_ad_group(mean_df, group=pn_decisive_group)
    # ori pn_dict
    # sub_dict = {key:pn_dict[key] for key in ['12','16','22']}
    # pla.line_plot_df_unit_num_dis_mul_groups(mean_df_line,pn_dict=sub_dict,groups=tp_line_group)
    mean_df_all, _ = ha_api.mean_df(df=mean_df, dim=0, return_se=False, pn_dict=pn_dict)
    pla.line_plot_df_mean_unit_num_dis_mul_groups(mean_df_all, groups=groups)
    # mean_df_all_line.columns

    # whole units level
    framework_api.nd2_line_plot_df_mean_unit_all_num_dis_mul_groups_norm(mean_df_all, groups=groups)
    if save_fig_name is not None:
        plt.savefig(os.path.join( save_path,save_fig_name+'.png'), dpi=300,face_color='white')
    ## the other method  without norm or norm in group(no recommend)
    # framework_api.nd1_line_plot_df_mean_unit_all_num_dis_mul_groups(df=new_mdal,groups=tp_line_group)
    # plt.show()
    # framework_api.nd3_line_plot_df_mean_unit_all_num_dis_norm_mul_groups(df=new_mdal,groups=tp_line_group)

    if high_corr is not None:
        # ori high corr unit with old pn_dict
        high_corr_pn_dict = ha_api.update_pn_dict(pn_dict, high_corr)
        new_mdl = mean_df[high_corr]
        new_mdal, _ = ha_api.mean_df(df=new_mdl, dim=0, return_se=False, pn_dict=high_corr_pn_dict)
        pla.line_plot_df_mean_unit_num_dis_mul_groups(new_mdal, groups=groups)
        framework_api.nd2_line_plot_df_mean_unit_all_num_dis_mul_groups_norm(new_mdal, groups=groups)
        if save_fig_name is not None:
            plt.savefig(os.path.join(save_path, save_fig_name + 'high_corr.png'), dpi=300)
    # most clear curve
def new_NDS(mean_df,groups,pn_dict=None,save_fig_name=None,max_nd=29,min_nd=-29,
                                    pn_decisive_group=None,save_path=None,nor_in_group=False):
    # NDS did not care the Truth of PN, The truth of PN decide by pn_dict,set search pn in some group by using pn_decisive_group
    # use the original pn by input pn_dict.
    # mean df for each group each unit, avg the resp of the imgs of same numerosity.
    if pn_dict is None:
        # need exp pn_dict
        pn_dict = framework_api.create_pn_dict_ad_group(mean_df, group=pn_decisive_group)
    pns = list(pn_dict.keys())
    # normalise the df
    if nor_in_group:
        norm_df = ha_api.normalize_in_group(mean_df,groups=groups)
    else:
        norm_df = ha_api.normalize_in_group(mean_df)
    pn_dict = ha_api.update_pn_dict(pn_dict,list(norm_df.columns))
    g_dict = ha_api.group_dict(groups, norm_df.index.to_list())
    groups_nds_dict = {}
    for gn in groups:
        groups_nds_dict[gn] = {}
        for i in range(min_nd,max_nd+1):
            groups_nds_dict[gn][i] = []
    for group_name in groups:
        x_list = [int(x[len(group_name):]) for x in g_dict[group_name]]
        for pn in pns:
            pn_num = int(pn)
            x_axis = [x - pn_num for x in x_list]
            for unit in pn_dict[pn]:
                y =  norm_df.loc[g_dict[group_name], unit]
                for nid in range(len(x_axis)):
                    groups_nds_dict[group_name][x_axis[nid]].append(y[nid])
    g_curve = {}
    for group_name in groups:
        g_curve[group_name] = [[],[]]
        for i in range(min_nd,max_nd+1):
            gnd = groups_nds_dict[group_name][i]
            if gnd != []:
                avg = sum(gnd)/len(gnd)
                g_curve[group_name][0].append(i)
                g_curve[group_name][1].append(avg)
    return g_curve

## history code
# # plot example for norm and mean

# # normalise
# nor_df = ha_api.normalize_in_group(use_data)
# # another method norm in group
# # nor_ing_df = ha_api.normalize_in_group(use_data,groups=tp_line_group)

# new_pn_dict = ha_api.update_pn_dict(pn_dict,nor_df.columns)
# mean_nor_df = ha_api.mean_df(df=nor_df,ind_end=5)
# line_plot_df_unit_value_mul_groups(mean_nor_df,units=new_pn_dict['16'],groups=tp_line_group)

# # according to pn plot
# pn_mean_nor_df_line,_ = ha_api.mean_df(mean_nor_df_line,dim=0,pn_dict=new_pn_dict)
# ha_api.plot_ig_across_group(pn_mean_nor_df_line)

# # norm mean norm
# nmn = ha_api.normalize_in_group(mean_nor_df)
# new_pn_dict= ha_api.update_pn_dict(pn_dict,nmn.columns)
# pn_mean_nor_df_line,_ = ha_api.mean_df(nmn,dim=0,pn_dict=new_pn_dict)
# ha_api.plot_ig_across_group(pn_mean_nor_df_line)

# # see all pn s
# for pn_name in pn_dict.keys():
#     print(pn_name)
#     line_plot_df_unit_value_mul_groups(use_data,units=pn_dict[pn_name],groups=tp_line_group)