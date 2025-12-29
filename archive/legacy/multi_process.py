# _*_ coding:utf-8 _*_
import datetime as dt
import datetime
import multiprocessing as mp
import ai_bebavior_api
import help_analysis_api as ha_api
import warnings
import torch
import torch.nn as nn
import help_api
import datetime as dt
import os
import torchvision.models as models
import matplotlib.pyplot as plt
import pandas as pd
import framework_api

def en_vs_an_balance_input_for_mp(compare_model, axis_df, est_df, AN, EN):
    compare_model.eval()
    # for model , if A > B THEN return prediction 1.
    # EN  = EXP-GROUP-HEAD + EN , SO DO AN
    LR = []
    lr_want = 1
    comp_data = framework_api.group_trials(est_df, axis_df, [EN, AN])
    prob = compare_model.forward(comp_data)
    pob_lr, pred_lr = torch.max(prob.data, 1)
    RL = []
    rl_want = 0
    comp_data = framework_api.group_trials(axis_df, est_df, [AN, EN])
    prob = compare_model.forward(comp_data)
    pob_rl, pred_rl = torch.max(prob.data, 1)
    if pred_lr.shape[0] == pred_rl.shape[0]:
        compare_num = pred_lr.shape[0]
        lr_bias_num = 0
        count = 0
        for i in range(compare_num):
            if pred_lr[i] == pred_rl[i]:
                lr_bias_num += 1
            else:
                if pred_lr[i] == lr_want:
                    count += 1
                if pred_rl[i] == rl_want:
                    count += 1
        if lr_bias_num != 0:
            print('num of bias-compare:AN-VS-EN ' + AN + 'vs' + EN + ':', lr_bias_num)
        unbias_cp = count / 2 / compare_num
    else:
        print('inconsistent input LR')
        raise Exception
    # aline
    return unbias_cp


def mul_model_exp_for_mp(model_name, compare_model, df_comp, paired_method, df_ref, bound, exp_group, x_ticks,
                         exp_factors,
                         axis_group, axis_factors, managed_dict, managed_locker):
    start_t = dt.datetime.now()
    print(model_name, start_t)
    pse_list = []
    for reference_num in exp_factors:
        name_fig = model_name + 'be_compared_pn:' + str(reference_num)
        pse = ai_bebavior_api.plot_mul_ref_groups_s_curve(compare_model, task_compare=df_comp,
                                                          paired_method=paired_method,
                                                          task_reference=df_ref, bound=bound,
                                                          reference_heads=exp_group,
                                                          x_ticks=x_ticks, reference_num=reference_num,
                                                          comp_head=axis_group,
                                                          factors=axis_factors, save_path=None, log_scale=False)
        plt.title(name_fig)
        plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
        plt.show()
        pse_list.append(pse)
    end_t = dt.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print(model_name + " consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    with managed_locker:
        managed_dict[model_name] = pse_list
    return


def multi_mul_model_exp(exp_data_path, model_dict, axis_group, exp_group, feature_model,
                        all_num_se_units, paired_method=1, df_comp_all=None, df_ref_all=None,
                        set_layer_want=11, axis_factors=None, exp_factors=None):
    exp_dict = {}
    compare_model_names = list(model_dict.keys())
    for cm in compare_model_names:
        exp_dict[cm] = []
    if df_comp_all is None:
        df_comp_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                               data_path=exp_data_path,
                                                                               select_units=all_num_se_units,
                                                                               set_layer_want=set_layer_want,
                                                                               groups=[axis_group],
                                                                               factors=axis_factors)
    # ref df
    if df_ref_all is None:
        df_ref_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                              data_path=exp_data_path,
                                                                              select_units=all_num_se_units,
                                                                              set_layer_want=set_layer_want,
                                                                              groups=exp_group,
                                                                              factors=exp_factors)
    bound = [min(axis_factors), max(axis_factors)]
    x_ticks = [i for i in range(bound[0], bound[1] + 1)]

    num_cores = int(mp.cpu_count())
    print("computer core num: " + str(num_cores))
    param_dict = {}
    for cm_name in compare_model_names:
        compare_model = model_dict[cm_name][0]
        select_units = model_dict[cm_name][1]
        df_comp = df_comp_all[select_units]
        df_ref = df_ref_all[select_units]
        param_dict[cm_name] = []
        param_dict[cm_name].append(compare_model)
        param_dict[cm_name].append(df_comp)
        param_dict[cm_name].append(df_ref)
    pool = mp.Pool(num_cores)
    manager = mp.Manager()
    managed_locker = manager.Lock()
    managed_dict = manager.dict()
    # model_name,compare_model,df_comp,paired_method,df_ref,bound,exp_group,x_ticks,exp_factors,
    # axis_group,axis_factors,exp_dict,save_path=None, log_scale=False
    results = [pool.apply_async(mul_model_exp_for_mp,
                                args=(model_name, model_data[0], model_data[1], paired_method, model_data[2],
                                      bound, exp_group, x_ticks, exp_factors, axis_group, axis_factors,
                                      managed_dict, managed_locker)) for
               model_name, model_data in
               param_dict.items()]
    results = [p.get() for p in results]
    return managed_dict


def corr_fun_for_mp(name, param, df, groups, r, result_dict, result_lock):
    start_t = dt.datetime.now()
    indexs = df.index
    g_dict = {}
    for group_name in groups:
        t = len(group_name)
        g_dict[group_name] = [x for x in indexs if x[:t] == group_name]
    print(name + ':', param[0], len(param), param[-1])
    select_units = ha_api.corr_df(df, r=r, g_dict=g_dict, units=param)
    end_t = dt.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print(name + " consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    with result_lock:
        result_dict[name] = select_units
    return


def multi_process_corr(df, groups, r):
    start_t = datetime.datetime.now()
    num_cores = int(mp.cpu_count())
    print("computer core num: " + str(num_cores))
    pool = mp.Pool(num_cores)
    columns = list(df.columns)
    step = int(len(columns) / num_cores)
    param_dict = {}
    for i in range(num_cores - 1):
        # for i in range(3):
        param_dict['task' + str(i)] = columns[i * step:(i + 1) * step]
    param_dict['task' + str(i + 1)] = columns[(i + 1) * step:]
    manager = mp.Manager()
    managed_locker = manager.Lock()
    managed_dict = manager.dict()
    results = [pool.apply_async(corr_fun_for_mp, args=(name, param, df, groups, r, managed_dict, managed_locker)) for
               name, param in
               param_dict.items()]
    results = [p.get() for p in results]

    end_t = datetime.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print("mul-p consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    se = []
    for name, x in managed_dict.items():
        se.extend(x)
    print(se)
    return se


def read_fun_for_mp(name, group, model, data_path, set_layer_want, factors, result_dict, result_lock, select_units):
    import framework_api
    start_t = datetime.datetime.now()
    print(name)
    if select_units is None:
        cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=data_path,
                                                              set_layer_want=set_layer_want,
                                                              factors=factors, groups=[group])
    else:
        cd_resp = framework_api.get_dir_response_select_layer_select_units(model=model, data_path=data_path,
                                                                           select_units=select_units,
                                                                           set_layer_want=set_layer_want,
                                                                           factors=factors, groups=[group])
    end_t = datetime.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print(name + "-consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    with result_lock:
        result_dict[group] = cd_resp
    return


def multi_process_read(model, data_path, set_layer_want, factors, groups, select_units=None):
    start_t = datetime.datetime.now()
    num_cores = int(mp.cpu_count())
    print("computer core num: " + str(num_cores))
    pool = mp.Pool(num_cores)
    param_dict = {}
    for i in range(len(groups)):
        param_dict['task' + str(i)] = groups[i]
    manager = mp.Manager()
    managed_locker = manager.Lock()
    managed_dict = manager.dict()
    results = [pool.apply_async(read_fun_for_mp, args=(name, group, model, data_path, set_layer_want, factors,
                                                       managed_dict, managed_locker, select_units)) for name, group in
               param_dict.items()]
    results = [p.get() for p in results]
    df_list = []
    for name in groups:
        print(name, managed_dict[name].shape)
        df_list.append(managed_dict[name])
    result_df = pd.concat(df_list, axis=0)
    print(result_df.shape)
    end_t = datetime.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print("mul-p consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    return result_df


def anova_fun_for_mp(name, pc_units, df, factors, p, result_dict, result_lock):
    start_t = datetime.datetime.now()
    print(name + ':', pc_units[0], len(pc_units), pc_units[-1])
    select_units = ha_api.two_way_anova(df, factors=factors, p_value_for_anova=p, units=pc_units)
    end_t = datetime.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print(name + " consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    with result_lock:
        result_dict[name] = select_units
    return


def multi_process_anova(df, factors, p_value_for_anova, units=None):
    start_t = datetime.datetime.now()
    num_cores = int(mp.cpu_count())
    print("computer core num: " + str(num_cores))
    pool = mp.Pool(num_cores)
    columns = list(df.columns) if units is None else units
    step = int(len(columns) / num_cores)
    param_dict = {}
    for i in range(num_cores - 1):
        param_dict['pc' + str(i)] = columns[i * step:(i + 1) * step]
    param_dict['pc' + str(i + 1)] = columns[(i + 1) * step:]
    manager = mp.Manager()
    managed_locker = manager.Lock()
    managed_dict = manager.dict()
    results = [pool.apply_async(anova_fun_for_mp,
                                args=(name, pc_units, df, factors, p_value_for_anova, managed_dict, managed_locker)) for
               name, pc_units in
               param_dict.items()]
    results = [p.get() for p in results]

    end_t = datetime.datetime.now()
    elapsed_sec = (end_t - start_t).total_seconds()
    print("mul-p consume time: " + "{:.2f}".format(elapsed_sec) + " sec")
    se = []
    for name, x in managed_dict.items():
        se.extend(x)
    print(se)
    return se


if __name__ == '__main__':
    # requirement always,do not change
    warnings.filterwarnings("ignore")
    random_or_ignore = 'ie'
    exp_name = 'final_attemp'
    cd_name = 'kim_data'
    import torchvision.models as models

    pre = True

    model = models.alexnet(pretrained=True)
    if pre:
        stds = 'pt'
    else:
        #     stds= 'it'
        #     weight_list,bias_list = cal_para_dis(model)
        #     lyi = 0
        #     for ly in model.features:
        #         if isinstance(ly, nn.Conv2d):
        #             wl = weight_list[lyi]
        #             bl = bias_list[lyi]
        #             ly.weight.data.normal_(wl[0], wl[1])
        #             ly.weight.requires_grad_(requires_grad=False)
        #             ly.bias.data.normal_(bl[0], bl[1])
        #             ly.bias.requires_grad_(requires_grad=False)
        #             lyi+=1
        means = 0
        stds = 0.05
        for ly in model.features:
            if isinstance(ly, nn.Conv2d):
                ly.weight.data.normal_(means, stds)
                ly.weight.requires_grad_(requires_grad=False)
                ly.bias.data.normal_(means, stds)
                ly.bias.requires_grad_(requires_grad=False)
    model = model
    p_value_for_anova = 0.05
    set_layer_want = 12
    model_name = 'alex_' + str(stds)[-2:] + '_' + 'ly' + str(set_layer_want) + '_' + '_p' + str(p_value_for_anova)[-1]
    print(model_name)
    # remember to modify the model_name in last step and to modify the get_resp according to the model we select.
    model.eval()
    # path
    all_data_path = '/data3/AI/projects/experiment_20210123/data/'
    current_path = os.getcwd()
    data_path = os.path.join(current_path, 'data')
    # task one conditions data
    cd_data_path = os.path.join(data_path, cd_name)

    exp_output_path = help_api.make_dir(current_path, 'resp_output')
    exp_output_path = help_api.make_dir(exp_output_path, exp_name)
    exp_output_path = help_api.make_dir(exp_output_path, model_name)
    sigma_output = help_api.make_dir(exp_output_path, str(stds))
    # resp of stage one
    nasr_factors = [1]
    # nasr_factors.extend([i for i in range(2, 4, 2)])
    groups_cd = ['cd0', 'cd1', 'cd2']
    df = multi_process_read(model=model, data_path=cd_data_path, set_layer_want=set_layer_want,
                            factors=nasr_factors, groups=groups_cd)
    print(df.index)

    # import pandas as pd
    # # df = pd.read_csv('/data/home/mlzhang/PycharmProjects/cognitive_exp_temp/alex_resp_output/86_alex_cd_groups_all_resp.csv')
    # df = pd.read_csv('/data/home/mlzhang/PycharmProjects/cognitive_exp_temp/alex_resp_output/90_corr_select_resp.csv')
    columns = df.columns[5:135]
    print(df.index)
    test_df = df.loc[:, columns]
    se_units = multi_process_corr(test_df, groups=['cd0', 'cd1', 'cd2'], r=0.1)
    print(se_units)
    # start_t = datetime.datetime.now()
    # num_cores = int(mp.cpu_count())
    # print("computer core num: " + str(num_cores))
    # pool = mp.Pool(num_cores)
    # param_dict = {'task1': list(range(10, 30000000)),
    #               'task2': list(range(30000000, 60000000)),
    #               'task3': list(range(60000000, 90000000)),
    #               'task4': list(range(90000000, 120000000)),
    #               'task5': list(range(120000000, 150000000)),
    #               'task6': list(range(150000000, 180000000)),
    #               'task7': list(range(180000000, 210000000)),
    #               'task8': list(range(210000000, 240000000))}
    # manager = mp.Manager()
    # managed_locker = manager.Lock()
    # managed_dict = manager.dict()
    # results = [pool.apply_async(train_on_parameter, args=(name, param, managed_dict, managed_locker)) for name, param in param_dict.items()]
    # results = [p.get() for p in results]
    #
    # print(managed_dict)
    #
    # end_t = datetime.datetime.now()
    # elapsed_sec = (end_t - start_t).total_seconds()
    # print("mul-p consume time: " + "{:.2f}".format(elapsed_sec) + " sec")

# import os
# import numpy as np
# import help_api
# from pretrained import pre_alexnet_ML
# import pandas as pd
# import pingouin as pg
# import torch
# import threading
# from threading import Thread,Lock
# import datetime as dt
# import warnings
# warnings.filterwarnings("ignore")
# if torch.cuda.is_available():
#     pass
#     # model.cuda()
# else:
#     print('using cpu')
# df_for_analysis = pd.DataFrame(columns=['index','sets','numbers','response'])
# model = pre_alexnet_ML(number_output=64,use_pretrain=True)
#
# model.eval()
# test_single_trial = 100
#
# current_path = os.getcwd()
# sets = ['sets_condition_1','sets_condition_2','sets_condition_3']
# count = 0
# thread_num = 3
# thread_task = 1600
# lock = Lock()
# set_num_list = []
#
# def get_num(set_name):
#     global set_num_list,current_path
#     set_path = os.path.join(current_path, set_name)
#     pictures_list = os.listdir(set_path)
#     number_ids = [x[8:10] for x in pictures_list]
#     number_ids = np.unique(number_ids)
#     num_dict = {}
#     for number in number_ids:
#         print(set_name, '-', number)
#         res = None
#         c = 0
#         for img_name in pictures_list:
#             if img_name[8:10] == number:
#                 c += 1
#                 # get each image
#                 img_id = os.path.join(set_path, img_name)
#                 # read the img into the tensor format
#                 img = help_api.read_img_to_tensor(img_id)
#                 # we should know about the image
#                 response = model.get_response(img)
#                 if isinstance(res, np.ndarray):
#                     res = np.concatenate([res, response])
#                 else:
#                     res = response
#                 if c == 100:
#                     res = res.T
#                     print(res.shape)
#                     num_dict[number] = res
#                     print('finish', set_name, '-', number)
#                     break
#     lock.acquire()
#     set_num_list.append(num_dict)
#     lock.release()
# threads = []
#
# for i in range(thread_num):
#     th = Thread(target=get_num,args=(sets[i],))
#     th.start()
#     threads.append(th)
# for th in threads:
#     th.join()
# print('success')
