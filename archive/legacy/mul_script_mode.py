# _*_ coding:utf-8 _*_
import help_analysis_api as ha_api
import help_api
import pandas as pd
import os
import numpy as np
import torch
import warnings
import datetime as dt
import numpy as np
import matplotlib.pyplot as plt
def plot_df_across_groups(df, groups, units=None, x_new=False, save_path=None):
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        plt.figure()
        plt.title(unit)
        for group_name in groups:
            group_ind = g_dict[group_name]
            y_value = df.loc[group_ind, unit]
            if x_new:
                x_list = list(range(1, len(y_value) + 1))
            else:
                x_list = [int(x[-2:]) for x in group_ind]
            plt.plot(x_list, y_value, label=group_name)
        plt.legend()
        #plt.show()
def plot_ig_across_group(df, ind_in_group_start=-2, save_name=None):
    ig_dict = ha_api.init_in_group_factors(df, ind_in_group_start=ind_in_group_start)
    ig_fac_name = list(ig_dict.keys())

    for ig in ig_fac_name:
        ig_fac = ig_dict[ig]
        ig_df = df.loc[ig_fac, :]
        ha_api.plot_img_resp_across_group(ig_df, ig_name=ig, save_name=save_name)
select_tag = 0
std_list = [1,0.8,0.6,0.4,0.2,0.1,0.08,0.06,0.04,0.02,0.008,0.004,0.001,0.0001,0.00001,0.000001]
model_tag = 1
# requirement always,do not change
warnings.filterwarnings("ignore")
# torch.random.manual_seed(15)
# np.random.seed(15)
# func
means = 0
exp_name = 'same_pos_for_mul_test'
model_names = ['1alex_init_sigma_cov','1alex_norm_init_sigma_cov','1vgg_init_sigma']
for mt in range(2):
    model_tag = mt+1
    model_name = model_names[mt]
    for t_std in range(4):
        stds = std_list[select_tag+4*t_std]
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
        sigma_output = help_api.make_dir(exp_output_path,str(stds))
        # change according to model name
        from model_init import alexnet_without_norm_init,alexnet_with_norm_init,vgg16_with_norm_init
        if model_tag==3:
            model = vgg16_with_norm_init(number_output=10,use_pretrain=False,means=0,stds=1)
            for ly in model.layer_list:
                ly[0].weight.data.normal_(means, stds)
                ly[0].weight.requires_grad_(requires_grad=False)
                ly[0].bias.data.normal_(means, stds)
                ly[0].bias.requires_grad_(requires_grad=False)
        else:
            if model_tag==2:
                model = alexnet_with_norm_init(number_output=10,use_pretrain=False,means=0,stds=1)
            else:
                model = alexnet_without_norm_init(number_output=10,use_pretrain=False,means=0,stds=1)
            for ly in model.layer_list:
                ly.weight.data.normal_(means, stds)
                ly.weight.requires_grad_(requires_grad=False)
                ly.bias.data.normal_(means, stds)
                ly.bias.requires_grad_(requires_grad=False)

        #finish init
        groups_cd = ['cd0', 'cd1', 'cd2', 'cd3']
        cd_resp = ha_api.get_dir_response_nasr(model=model, data_path=exp_data_path, groups=groups_cd)
        cd_resp.to_csv(os.path.join(sigma_output,'stds'+str(stds)+'cd_resp.csv'), header=True, index=True)

        #ANOVA
        bt_group = [x[0:3] for x in cd_resp.index]
        inter_group = [x[3:5] for x in cd_resp.index]
        df_resp = cd_resp.copy()
        df_resp['bt_group'] = bt_group
        df_resp['inter_group'] = inter_group

        twANOVA_select = ha_api.two_way_anova(df_resp, factors=['bt_group', 'inter_group'],p_requirement=0.01)
        twANOVA_select_resp = cd_resp[twANOVA_select]

        final_select_resp = twANOVA_select_resp

        m1_df = ha_api.mean_df(df=twANOVA_select_resp,dim=1,ind_end=5)
        m1_total = ha_api.mean_df(df=m1_df,dim=1,ind_start=4,ind_end=5)

        # find_pn
        if True:
            num_se_units = m1_total.columns
            pn_dict = ha_api.find_pn(m1_total)
            pn_list = list(pn_dict.keys())
            pn_back_up = pn_dict.copy()
                # plot pn_units distribution
            x_list = [int(x) for x in pn_list]
            pn_num_list = [len(pn_dict[i]) for i in pn_list]
            plt.bar(x_list,pn_num_list)
            plt.savefig(os.path.join(sigma_output,'stds'+str(stds)+'pn_dst.png'))
            plt.close()
        m1_total.index = ['tot'+x for x in m1_total.index]
        # pn_m1_norm = ha_api.normalize_in_group(pn_m1)
        pn_m1,se_error = ha_api.mean_df(df=m1_total,dim=0,return_std=1,pn_dict=pn_dict) # avg for units have the same pn
        pn_m1 = ha_api.normalize_in_group(pn_m1)
        fig3_path = help_api.make_dir(sigma_output,'fig3figs')
        ha_api.plot_with_error(pn_m1,se_error,fig3_path)

        tot = [x for x in pn_m1.index if x[:3]=='tot']
        pn_tot = pn_m1.loc[tot,:]
        if True:
            plt.figure()
            for col in pn_tot.columns:
                y =  pn_tot[col].values
                x=[1]
                x.extend([i for i in range(2,31,2)])
                x = np.array(x)
                plt.plot(x,y,label=col)
            plt.savefig(os.path.join(sigma_output,'stds'+str(stds)+'-'+'Nfig4A'+'.png'))
                #plt.show()
            plt.close()
        # import numpy as np
        import matplotlib.pyplot as plt
        from scipy.optimize import curve_fit
        # import pandas as pd
        def gaussian(x,sigma,a):
            global pn
            return np.exp(-np.square(x - pn) / (2 * np.square(sigma))) * a
        sigmas = []
        sim_figs = help_api.make_dir(sigma_output,'gas_sim')
        for col in pn_tot.columns:
            plt.figure()
            pn = int(col)
            y =  np.array(pn_tot[col].values.tolist())
            x=[1]
            x.extend([i for i in range(2,31,2)])
            x = np.array(x)
            p1,_ = curve_fit(gaussian,xdata=x,ydata=y)
            sigmas.append((pn,p1[0]))
            y_pre = gaussian(x,sigma=p1[0],a=p1[1])
            plt.scatter(x,y,marker='*')
            plt.plot(x,y_pre,c='red')
            plt.savefig(os.path.join(sim_figs,'stds'+str(stds)+'-'+str(pn)+'.png'))
            plt.close()
            # #plt.show()
        plt.figure()
        x_pn = [x[0] for x in sigmas]
        sigma_pn = [x[1] for x in sigmas]
        plt.plot(x_pn,sigma_pn)
        plt.savefig(os.path.join(sigma_output,'sigma_of_stds'+str(stds)+'.png'))
        plt.close()
        #plt.show()

        # fig 4 ar
        if True:
            plt.figure()
            for col in pn_tot.columns:
                y = pn_tot[col].values
                x = [1]
                x.extend([i for i in range(2, 31, 2)])
                x = np.array(x)
                x = np.log2(x)
                plt.plot(x, y, label=col)
            plt.savefig(os.path.join(sigma_output, 'stds' + str(stds) + '-' + 'Nfig4AR1' + '.png'))
            plt.close()

'''
# _*_ coding:utf-8 _*_
import help_analysis_api as ha_api
import help_api
import pandas as pd
import os
import numpy as np
import torch
import warnings
import datetime as dt
import numpy as np
import matplotlib.pyplot as plt


def plot_df_across_groups(df, groups, units=None, x_new=False, save_path=None):
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        plt.figure()
        plt.title(unit)
        for group_name in groups:
            group_ind = g_dict[group_name]
            y_value = df.loc[group_ind, unit]
            if x_new:
                x_list = list(range(1, len(y_value) + 1))
            else:
                x_list = [int(x[-2:]) for x in group_ind]
            plt.plot(x_list, y_value, label=group_name)
        plt.legend()
        # plt.show()


def plot_ig_across_group(df, ind_in_group_start=-2, save_name=None):
    ig_dict = ha_api.init_in_group_factors(df, ind_in_group_start=ind_in_group_start)
    ig_fac_name = list(ig_dict.keys())

    for ig in ig_fac_name:
        ig_fac = ig_dict[ig]
        ig_df = df.loc[ig_fac, :]
        ha_api.plot_img_resp_across_group(ig_df, ig_name=ig, save_name=save_name)


select_tag = 0
std_list = [1,0.7,0.5, 0.3,  0.1, 0.08, 0.06, 0.04, 0.02, 0.008, 0.004,0.001, 0.0001, 0.00001]
# requirement always,do not change
warnings.filterwarnings("ignore")
# torch.random.manual_seed(15)
# np.random.seed(15)
# func
means = 0
exp_name = 'same_pos_for_mul_test'
model_names = ['0alex_init_sigma_cov', '0alex_norm_init_sigma_cov', '0vgg_init_sigma']
layer_list = [None,13,  11,]
for mt in range(2, 3):
    model_tag = mt + 1
    model_name = model_names[mt]
    for t_std in range(7):
        stds = std_list[select_tag + 7 * t_std]
        for layer_want in layer_list:
            # path
            current_path = os.getcwd()
            data_path = os.path.join(current_path, 'data')
            exp_data_path = os.path.join(data_path, exp_name)

            exp_output_path = help_api.make_dir(current_path, 'resp_output')
            exp_output_path = help_api.make_dir(exp_output_path, exp_name)
            exp_output_path = help_api.make_dir(exp_output_path, model_name)
            figure_output = help_api.make_dir(current_path, 'fig_output')
            figure_output = help_api.make_dir(figure_output, exp_name)
            figure_output = help_api.make_dir(figure_output, model_name)
            sigma_output = help_api.make_dir(exp_output_path, str(stds))
            sigma_output = help_api.make_dir(sigma_output, str(layer_want))
            # change according to model name
            from model_init import alexnet_without_norm_init, alexnet_with_norm_init, vgg16_with_norm_init

            if model_tag == 3:
                model = vgg16_with_norm_init(number_output=10, use_pretrain=False, means=0, stds=1)
                for ly in model.layer_list:
                    ly[0].weight.data.normal_(means, stds)
                    ly[0].weight.requires_grad_(requires_grad=False)
                    ly[0].bias.data.normal_(means, stds)
                    ly[0].bias.requires_grad_(requires_grad=False)
            else:
                if model_tag == 2:
                    model = alexnet_with_norm_init(number_output=10, use_pretrain=False, means=0, stds=1)
                else:
                    model = alexnet_without_norm_init(number_output=10, use_pretrain=False, means=0, stds=1)
                for ly in model.layer_list:
                    ly.weight.data.normal_(means, stds)
                    ly.weight.requires_grad_(requires_grad=False)
                    ly.bias.data.normal_(means, stds)
                    ly.bias.requires_grad_(requires_grad=False)

            # finish init
            groups_cd = ['cd0', 'cd1', 'cd2', 'cd3']
            cd_resp = ha_api.get_dir_response_nasr_vgg(model=model, layer=layer_want, data_path=exp_data_path,
                                                       groups=groups_cd)
            cd_resp.to_csv(os.path.join(sigma_output, 'stds' + str(stds) + 'cd_resp.csv'), header=True, index=True)

            # ANOVA
            bt_group = [x[0:3] for x in cd_resp.index]
            inter_group = [x[3:5] for x in cd_resp.index]
            df_resp = cd_resp.copy()
            df_resp['bt_group'] = bt_group
            df_resp['inter_group'] = inter_group

            twANOVA_select = ha_api.two_way_anova(df_resp, factors=['bt_group', 'inter_group'], p_requirement=0.01)
            twANOVA_select_resp = cd_resp[twANOVA_select]

            final_select_resp = twANOVA_select_resp

            m1_df = ha_api.mean_df(df=twANOVA_select_resp, dim=1, ind_end=5)
            m1_total = ha_api.mean_df(df=m1_df, dim=1, ind_start=4, ind_end=5)

            # find_pn
            if True:
                num_se_units = m1_total.columns
                pn_dict = ha_api.find_pn(m1_total)
                pn_list = list(pn_dict.keys())
                pn_back_up = pn_dict.copy()
                # plot pn_units distribution
                x_list = [int(x) for x in pn_list]
                pn_num_list = [len(pn_dict[i]) for i in pn_list]
                plt.bar(x_list, pn_num_list)
                plt.savefig(os.path.join(sigma_output, 'stds' + str(stds) + 'pn_dst.png'))
                plt.close()
            m1_total.index = ['tot' + x for x in m1_total.index]
            # pn_m1_norm = ha_api.normalize_in_group(pn_m1)
            pn_m1, se_error = ha_api.mean_df(df=m1_total, dim=0, return_std=1,
                                             pn_dict=pn_dict)  # avg for units have the same pn
            pn_m1 = ha_api.normalize_in_group(pn_m1)
            fig3_path = help_api.make_dir(sigma_output, 'fig3figs')
            ha_api.plot_with_error(pn_m1, se_error, fig3_path)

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
                plt.savefig(os.path.join(sigma_output, 'stds' + str(stds) + '-' + 'Nfig4A' + '.png'))
                # plt.show()
                plt.close()
            # import numpy as np
            import matplotlib.pyplot as plt
            from scipy.optimize import curve_fit


            # import pandas as pd
            def gaussian(x, sigma, a):
                global pn
                return np.exp(-np.square(x - pn) / (2 * np.square(sigma))) * a


            sigmas = []
            sim_figs = help_api.make_dir(sigma_output, 'gas_sim')
            for col in pn_tot.columns:
                plt.figure()
                pn = int(col)
                y = np.array(pn_tot[col].values.tolist())
                x = [1]
                x.extend([i for i in range(2, 31, 2)])
                x = np.array(x)
                p1, _ = curve_fit(gaussian, xdata=x, ydata=y)
                sigmas.append((pn, p1[0]))
                y_pre = gaussian(x, sigma=p1[0], a=p1[1])
                plt.scatter(x, y, marker='*')
                plt.plot(x, y_pre, c='red')
                plt.savefig(os.path.join(sim_figs, 'stds' + str(stds) + '-' + str(pn) + '.png'))
                # #plt.show()
            plt.figure()
            x_pn = [x[0] for x in sigmas]
            sigma_pn = [x[1] for x in sigmas]
            plt.plot(x_pn, sigma_pn)
            plt.savefig(os.path.join(sigma_output, 'sigma_of_stds' + str(stds) + '.png'))
            # plt.show()

            # fig 4 ar
            if True:
                plt.figure()
                for col in pn_tot.columns:
                    y = pn_tot[col].values
                    x = [1]
                    x.extend([i for i in range(2, 31, 2)])
                    x = np.array(x)
                    x = np.log2(x)
                    plt.plot(x, y, label=col)
                    plt.savefig(os.path.join(sigma_output, 'stds' + str(stds) + '-' + 'Nfig4AR1' + '.png'))


'''
