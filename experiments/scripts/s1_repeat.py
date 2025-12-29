import help_api
import help_analysis_api as ha_api
import framework_api
import matplotlib.pyplot as plt
import os
import numpy as np
import multi_process as mp1


def stage_one_anova(cd_resp,p_value_for_anova,mul_p=True):
    bt_group = [x[0:3] for x in cd_resp.index]
    inter_group = [x[3:5] for x in cd_resp.index]
    df_resp = cd_resp.copy()
    df_resp['bt_group'] = bt_group
    df_resp['inter_group'] = inter_group
    if mul_p:
        mul_anova = mp1.multi_process_anova(df=df_resp, factors=['bt_group', 'inter_group'],
                                        p_value_for_anova=p_value_for_anova)
    else:
        mul_anova = ha_api.two_way_anova(df=df_resp, factors=['bt_group', 'inter_group'],
                                           p_value_for_anova=p_value_for_anova)
    rt = sorted(mul_anova)
    return rt

def stage_one(mul_anova_select_resp,script_output_path,show=False):
    # pn construction
    m1_df = ha_api.mean_df(df=mul_anova_select_resp, dim=1, ind_end=5)
    m1_total = ha_api.mean_df(df=m1_df, dim=1, ind_start=4, ind_end=5)
    if True:
        pn_dict = ha_api.find_pn(m1_total)
        pn_list = list(pn_dict.keys())
        # plot pn_units distribution
        x_list = [int(x) for x in pn_list]
        pn_num_list = [len(pn_dict[i]) for i in pn_list]
        plt.bar(x_list, pn_num_list)
        an = sum(pn_num_list)
        plt.title('quantity distribution of pn-units'+str(an))
        plt.savefig(os.path.join(script_output_path, 'stage_1_pn_dst.png'),facecolor='white', dpi=300)
        # plt.savefig('./for_thesis_figs/stage_1_pn_dst.png', facecolor='white', dpi=300)
        if show:
            plt.show()
        plt.close()

    m1_total.index = ['tot' + x for x in m1_total.index]
    # pn_m1_norm = ha_api.normalize_all(pn_m1)
    pn_m1, se_error = ha_api.mean_df(df=m1_total, dim=0, return_se=1, pn_dict=pn_dict)  # avg for units have the same pn

    ha_api.jp_plot_with_error_all_cols(pn_m1, se_error, save_path=os.path.join(script_output_path, 'nature_tuning_c_error.png'),show=show)
    # tuning curve after normalised
    pn_m1 = ha_api.normalize_all(pn_m1)
    fig3_path = help_api.make_dir(script_output_path, 'fig3figs')
    ha_api.jp_plot_with_error(pn_m1, se_error, fig3_path)
    ha_api.jp_plot_with_error_all_cols(pn_m1, se_error, save_path=os.path.join(script_output_path, 'norm_tuning_c_error.png'),show=show)
    # save high resolution for thesis
    # framework_api.plot_with_error_all_cols(pn_m1, se_error)

    tot = [x for x in pn_m1.index if x[:3] == 'tot']
    pn_tot = pn_m1.loc[tot, :]
    if True:
        plt.figure()
        for col in pn_tot.columns:
            y = pn_tot[col].values
            x = [1]
            x.extend([i for i in range(2, 31, 2)])
            x = np.array(x)
            plt.plot(x, y, label=col)
        plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
        plt.savefig(os.path.join(script_output_path, 'tuning_c' + '.png'),facecolor='white', dpi=300)
        if show:
            plt.show()
        # plt.show()
        plt.close()
    if True:
        plt.figure()
        for col in pn_tot.columns:
            y = pn_tot[col].values
            x = [1]
            x.extend([i for i in range(2, 31, 2)])
            x = np.array(x)
            x = np.log2(x)
            plt.plot(x, y, label=col)
        plt.xticks([0, 1, 2, 3, 4, 5], [0, 2, 4, 8, 16, 32])
        plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
        plt.savefig(os.path.join(script_output_path, 'log_tuning_c' + '.png'))
        if show:
            plt.show()
        # plt.show()
        plt.close()

    return pn_tot,pn_list,pn_dict

