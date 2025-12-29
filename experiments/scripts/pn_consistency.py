import framework_api
import matplotlib.pyplot as plt
import help_api
import help_analysis_api as ha_api
import numpy as np
import seaborn as sns
import os
def pn_consistency_in_ori_new(new_data_df,new_data_group,pn_list,script_output_path,x_label='new_set',y_label='original',
                   ori_data_dict=None,ori_df=None,ori_group=None,save_path=None):
    # new_data_df the avg of image with same number, new_data_group, name of group, only one at a time
    if ori_data_dict is None:
        ori_data_dict= framework_api.create_pn_dict_ad_group(df_input=ori_df,group=ori_group)
    new_data_pn_dict=framework_api.create_pn_dict_ad_group(df_input=new_data_df,group=new_data_group)

    nds = framework_api.nds_pn_units(ori_data_dict,new_data_pn_dict)
    # framework_api.plot_nd(nds)
    nds_log = np.log10(nds+1)
    sns.heatmap(data=nds_log,cmap=plt.cm.hot)
    plt.xlabel(x_label)# second postion
    plt.ylabel(y_label)
    plt.title('number-distance/lg(counts+1)')
    plt.savefig(os.path.join(save_path, 'consistency' + '.png'),facecolor='white', dpi=300)
    plt.show()
    plt.close()

    x_list = [int(x) for x in pn_list]
    pn_num_list = [len(new_data_pn_dict[i]) for i in pn_list]
    plt.title('new_data_distribution')
    plt.bar(x_list, pn_num_list)
    plt.savefig(os.path.join(save_path, 'new_data_distribution' + '.png'),facecolor='white', dpi=300)
    plt.show()
    plt.close()

    gc_d = ha_api.group_dict(indexs=new_data_df.index, groups=[new_data_group])
    test_df = new_data_df.loc[gc_d[new_data_group],:]
    pn_m1, se_error = ha_api.mean_df(df=test_df, dim=0, return_se=1, pn_dict=new_data_pn_dict)  # avg for units have the same pn
    ha_api.jp_plot_with_error_all_cols(pn_m1, se_error, save_path=os.path.join(save_path,'shift_new_pn.png'))
    # tuning curve after normalised
    pn_m1 = ha_api.normalize_all(pn_m1)
    ha_api.jp_plot_with_error_all_cols(pn_m1, se_error, save_path=os.path.join( save_path,'shift_new_pn_norm_tuning.png'))

    # use ori pn_dict
    pn_m1, se_error = ha_api.mean_df(df=test_df, dim=0, return_se=1,pn_dict=ori_data_dict)  # avg for units have the same pn
    ha_api.jp_plot_with_error_all_cols(pn_m1, se_error, save_path=os.path.join(save_path , 'non_shift_new_pn.png'))
    # tuning curve after normalised
    pn_m1 = ha_api.normalize_all(pn_m1)
    ha_api.jp_plot_with_error_all_cols(pn_m1, se_error, save_path=os.path.join(save_path , 'non_shift__new_pn_norm_tuning.png'))


