# _*_ coding:utf-8 _*_
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import datetime as dt
import pingouin as pg
import os
from scipy.stats import pearsonr as psr
from scipy.optimize import curve_fit
import numpy as np
import math
import framework_api



def mul_model_exp(exp_data_path, model_dict, axis_group, exp_group, feature_model, all_num_se_units, paired_method=1,
                  df_comp_all=None, df_ref_all=None, set_layer_want=11, axis_nums=None, exp_factors=None):
    exp_dict = {}
    compare_model_names = list(model_dict.keys())

    if df_comp_all is None:
        df_comp_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                               data_path=exp_data_path,
                                                                               select_units=all_num_se_units,
                                                                               set_layer_want=set_layer_want,
                                                                               groups=[axis_group],
                                                                               factors=axis_nums)
    # ref df
    if df_ref_all is None:
        df_ref_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                              data_path=exp_data_path,
                                                                              select_units=all_num_se_units,
                                                                              set_layer_want=set_layer_want,
                                                                              groups=exp_group,
                                                                              factors=exp_factors)
    bound = [min(axis_nums), max(axis_nums)]
    for cm_name in compare_model_names:
        compare_model = model_dict[cm_name][0]
        select_units = model_dict[cm_name][1]
        df_comp = df_comp_all[select_units]
        df_ref = df_ref_all[select_units]
        pse_list = []
        for reference_num in exp_factors:
            name_fig = 'be_compared_pn:' + str(reference_num)
            pse = plot_mul_ref_groups_s_curve(compare_model, task_compare=df_comp,
                                                              paired_method=paired_method,
                                                              task_reference=df_ref, bound=bound,
                                                              reference_heads=exp_group,
                                                              x_ticks=[i for i in range(bound[0], bound[1] + 1)]
                                                              , reference_num=reference_num, comp_head=axis_group,
                                                              factors=axis_nums, save_path=None, log_scale=False)
            plt.title(name_fig)
            plt.show()
            pse_list.append(pse)
        exp_dict[cm_name] = pse_list
    return exp_dict

def mul_model_pse_result(exp_dict, refs, ):
    f_num = len(refs)
    model_names = list(exp_dict.keys())
    #     refs = [6,12,15,18,22]
    exam = exp_dict[model_names[0]]
    groups = [x[0] for x in exam[0]]
    x_num = np.array([i for i in range(1, len(groups) + 1)])
    bar_width = 0.5
    plt.figure(dpi=300)
    row_num = math.ceil(f_num / 3)
    for i in range(len(refs)):
        plt.subplot(row_num, 3, i + 1)
        ref = refs[i]
        pse_df = pd.DataFrame(columns=model_names)
        for md in model_names:
            pse = exp_dict[md][i]
            pse_df[md] = [x[1] for x in pse]
        mean = pse_df.mean(axis=1).values
        std = pse_df.std(axis=1).values
        for bi in range(len(mean)):
            plt.bar(x_num[bi], mean[bi], bar_width, yerr=std[bi], label='exp_G-' + str(bi))
        plt.xticks(x_num, ['g-' + str(i) for i in range(len(groups))])
        plt.title('ref-num:' + str(ref))
    # plt.subplot(2,3,i+2)
    plt.subplots_adjust(left=None, bottom=None, right=None, top=None,
                        wspace=0.5, hspace=0.5)
    plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
    plt.show()

def mul_model_pse_tend(exp_dict,refs,x,ctr_x,x_tick=None,fn_row=1):
    model_names = list(exp_dict.keys())
    ctr = x.index(ctr_x)
    x = np.array(x)
    plt.figure(dpi=300)
    row_num = math.ceil(len(refs)/fn_row)
    for i in range(len(refs)):
        plt.subplot(row_num,fn_row,i+1)
        ref = refs[i]
        pse_df = pd.DataFrame(columns=model_names)
        for md in model_names:
            pse = exp_dict[md][i]
            pse_df[md] = [x[1] for x in pse]
        mean = pse_df.mean(axis=1).values
        std = pse_df.std(axis=1).values
        mi = min(mean)
        ma = max(mean)
#         plt.plot(x,mean)
        plt.errorbar(x,mean,std,label='pse-exp')
        plt.scatter(ctr_x,mean[ctr],label='ctr',)
        plt.plot([x[0],x[-1]],[int(ref),int(ref)],label='ref-num',linestyle='--')
        if x_tick is not None:
            plt.xticks(x,x_tick)
#         plt.xticks(x_num,['g-'+str(i) for i in range(len(groups))])
        plt.title('ref-num:'+str(ref))
    # plt.subplot(2,3,i+2)
    plt.subplots_adjust(left=None, bottom=None, right=None, top=None,
                    wspace=0.5, hspace=0.5)
    plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
#     plt.show()
def count_num(arr, steps=None):
    if steps is None:
        k = len(arr)
        if k < 1000:
            steps = 10
        elif k < 30000:
            steps = 100
        elif k < 100000:
            steps = 1000
        else:
            steps = 10000
    vamin = max(arr)
    vamax = min(arr)
    print(vamin, vamax)
    d = (vamax - vamin) / steps
    count = np.zeros(shape=steps)
    t = arr - vamin
    for num in t:
        ind = round(num / d) - 1
        count[ind] += 1
    x_list = [vamin + k * d for k in range(steps)]
    plt.plot(x_list, count)
    # plt.show()


def cal_para_dis(model):
    # model.state_dict()
    weight_list = []
    bias_list = []
    layer_weight_list = []
    layer_bias_list = []
    for ly in model.features:
        if isinstance(ly, nn.Conv2d):
            tw = ly.weight.detach().numpy().reshape(-1)
            layer_weight_list.append(tw)
            tb = ly.bias.detach().numpy().reshape(-1)
            layer_bias_list.append(tb)
    for i in range(len(layer_weight_list)):
        plt.figure()
        plt.title(str(i) + 'ly-weight')
        count_num(layer_weight_list[i])
        weight_list.append((np.mean(layer_weight_list[i]), np.std(layer_weight_list[i])))
        plt.close()

        plt.figure()
        plt.title(str(i) + 'ly-bias')
        bias_list.append((np.mean(layer_weight_list[i]), np.std(layer_weight_list[i])))
        count_num(layer_bias_list[i])
        plt.close()
    return weight_list, bias_list


def read_ir_img_to_tensor(path):
    img = cv2.imread(path)
    new_img = cv2.resize(img, (224, 224))
    # cv2.imshow('ori',img)
    # cv2.imshow('new',new_img)
    # cv2.waitKey(10000)
    tensor = torch.from_numpy(np.asarray(new_img)).permute(2, 0, 1).float() / 255.0
    tensor = tensor.reshape((1, 3, 224, 224))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor


def read_img_to_tensor(path):
    img = cv2.imread(path)
    tensor = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
    tensor = tensor.reshape((1, 3, 224, 224))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor


def get_layer(model, x, num):
    model.eval()
    for i in range(num):
        x = model.features[i](x)
    #     x=x.view(x.size(0), -1)[0].cpu().detach().numpy()
    #     print(x.shape)
    return x


def get_dir_response_select_layer_select_units(model, data_path, set_layer_want, select_units, ratio=1,
                                               img_id_list=None, groups=None, factors=None):
    # the fold where you place your data
    # under data_path, folds of groups, groups indicate the sub-groups we want to exam.
    # if factors = None, we get all groups, we can get groups resp one by one by passing factors=[group-x]
    # all the output will be store in dataframe, the columns are units of nn and the rows are the input image
    # return the dataframe and another index of the input images.
    # the groups and factors your want to fetch
    col_inds = [int(x[-6:]) for x in select_units]
    t_start = dt.datetime.now()
    model.eval()
    df_count = 0
    index = []
    # use groups to store between-groups factor
    time_start = dt.datetime.now()
    if groups is None:
        groups = os.listdir(data_path)
    df_select = pd.DataFrame(columns=select_units)
    for i in range(len(groups)):
        bt_group_name = groups[i]
        print(bt_group_name)
        bt_group_path = os.path.join(data_path, bt_group_name)
        inter_group_list = os.listdir(bt_group_path)
        inter_group_list.sort()
        new_inter_group_list = []
        if factors is None:
            for temp_item in inter_group_list:
                new_inter_group_list.append(temp_item)
        else:
            new_inter_group_list = [str(x).zfill(2) for x in factors]

        for inter_group in new_inter_group_list:
            print(bt_group_name, '-', inter_group)
            inter_group_path = os.path.join(bt_group_path, inter_group)
            repeat_trials = os.listdir(inter_group_path)
            if img_id_list is None:
                num_t = int(len(repeat_trials) * ratio)
                select_trials = repeat_trials[:num_t]
            else:
                select_trials = [repeat_trials[stx] for stx in img_id_list]
            for trial in select_trials:
                trial_path = os.path.join(inter_group_path, trial)
                # get each image
                # read the img into the tensor format
                img = read_img_to_tensor(trial_path)
                response = get_layer(model, img, set_layer_want)
                # we should know about the image
                # response = model.features(img) # in model we use batch forward that means in flatten will be (batch,length) so we need to index the batch with 0
                # response = model.get_layer_x(img,10)
                response = response.view(response.size(0), -1)[0].cpu().detach().numpy()
                # or response = model.get_response(img)
                arr_list = [response[i] for i in col_inds]
                df_select.loc[df_count] = arr_list
                index.append(bt_group_name + inter_group.zfill(2) + trial[:-4])
                df_count += 1
            #                 print(df_step1.shape)
            if df_count % 10000 == 0:
                time_end = dt.datetime.now()
                print('process', str(int(df_count / 1000)), '10k')
                print('%s' % (time_end - time_start))
    df_select.index = index
    t_ed = dt.datetime.now()
    print(t_ed - t_start)
    return df_select


'''
api for compare task
'''


# ONE-VS-ONE OR ONE VS ALL?
#  paired_method : 1=1vsa 0=1vs1
def make_trail(df1, df2, index1, index2):
    vlist = []
    max_num = min(len(index1), len(index2))
    for i in range(max_num):
        x_data_1 = df1.loc[index1[i], :].values
        x_data_2 = df2.loc[index2[i], :].values
        c = np.concatenate((x_data_1, x_data_2), 0)
        vlist.append(c)
    arr = np.vstack(vlist)
    ten = torch.from_numpy(arr).to(torch.float32)
    #     print(ten.shape)
    return ten


def make_trail_all(df1, df2, index1, index2):
    vlist = []
    # max_num = min(len(index1), len(index2))
    # all data would be use, the index1 and index2 must >= 1
    for i in range(len(index1)):
        x_data_1 = df1.loc[index1[i], :].values
        for j in range(len(index2)):
            x_data_2 = df2.loc[index2[j], :].values
            c = np.concatenate((x_data_1, x_data_2), 0)
            vlist.append(c)
    arr = np.vstack(vlist)
    ten = torch.from_numpy(arr).to(torch.float32)
    #     print(ten.shape)
    return ten


def group_trials(df1, df2, fix_list, paired_method=1, ):
    # fix_list[0] the test index( group_name + factor name)
    # fix_list[1] the ref index( group_name + factor name)
    x_len_1 = len(fix_list[0])
    x_len_2 = len(fix_list[1])
    group_1 = [x for x in df1.index if x[:x_len_1] == fix_list[0]]
    group_2 = [x for x in df2.index if x[:x_len_2] == fix_list[1]]
    if paired_method:
        comp_data = make_trail_all(df1, df2, group_1, group_2)
    else:
        comp_data = make_trail(df1, df2, group_1, group_2)
    # make_trial one-vs-one make_trail_all all_vs_all
    return comp_data


def sigmoid(x, a, b, c, d):
    return (d + b / (1 + np.exp(-c * (x - a))))



def plot_mul_ref_groups_s_curve(compare_model, task_compare, task_reference, bound, reference_heads, reference_num,
                                comp_head, x_ticks=None, factors=None, gap=1, paired_method=1, save_path=None,
                                log_scale=False):
    # ! ref_heads
    PSEs = []
    for ref_group in reference_heads:
        pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference,
                                       bound=bound, reference_head=ref_group, reference_num=reference_num,
                                       comp_head=comp_head, log_scale=log_scale, gap=gap, factors=factors,
                                       paired_method=paired_method)
        PSEs.append(pse_info)
    if x_ticks is None:
        x_ticks = [i for i in range(bound[0], bound[1] + 1)]
    if log_scale:
        x = np.log2(x_ticks)
        xt = np.log2(reference_num)
    else:
        x = x_ticks
        xt = reference_num
    plt.plot([xt, xt], [0, 1], linestyle='--', label=str(reference_num))
    plt.xticks(x, x_ticks)
    plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
    if save_path is not None:
        plt.savefig(save_path)
    # plt.show()
    for pse in PSEs:
        print(pse)
    return (PSEs)

def plot_mul_comp_groups_s_curve(compare_model, task_compare, task_reference, bound, reference_head, reference_num,
                                 comp_heads, factors=None, gap=1, paired_method=1, save_path=None, log_scale=False):
    # comp_heads
    PSEs = []
    for g_head in comp_heads:
        pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference,
                                       bound=bound, reference_head=reference_head, reference_num=reference_num,
                                       comp_head=g_head, log_scale=log_scale, gap=gap, factors=factors,
                                       paired_method=paired_method)
        PSEs.append(pse_info)
    plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
    if save_path is not None:
        plt.savefig(save_path)
    # plt.show()
    for pse in PSEs:
        print(pse)
    return (PSEs)
def plot_s_curve_along_exp_factors(compare_model, task_compare_list, task_reference_list, task_name_list, bound,
                                   reference_head, reference_num,
                                   comp_head, factors=None, gap=1, paired_method=1, log_scale=False, save_path=None):
    # comp_heads
    PSEs = []
    if len(task_compare_list) == 1:
        task_compare = task_compare_list[0]
        for i in range(len(task_name_list)):
            task_reference = task_reference_list[i]
            task_name = task_name_list[i]
            pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference,
                                           bound=bound, reference_head=reference_head, reference_num=reference_num,
                                           log_scale=log_scale,
                                           comp_head=comp_head, paired_method=paired_method, gap=gap, factors=factors,
                                           curve_name=task_name)
            PSEs.append((task_name, pse_info[1]))
    else:
        for i in range(len(task_name_list)):
            task_reference = task_reference_list[i]
            task_compare = task_compare_list[i]
            task_name = task_name_list[i]
            pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference,
                                           bound=bound, reference_head=reference_head, reference_num=reference_num,
                                           log_scale=log_scale,
                                           comp_head=comp_head, paired_method=paired_method, gap=gap, factors=factors,
                                           curve_name=task_name)
            PSEs.append((task_name, pse_info[1]))

    if save_path is not None:
        plt.savefig(save_path)
    return PSEs


def plot_single_s_curve(compare_model, task_compare, task_reference, bound, reference_head, reference_num,
                        comp_head, curve_name=None, gap=1, paired_method=1, factors=None, log_scale=False):
    compare_model.eval()
    # for model , if A > B THEN return prediction 1.
    # here we ask model if tp > reference or not, and return it choice porprotion
    # the input bound should be symmetry about an odd pn.
    # only one ref group compared with one compare group
    bounds = ([bound[0], 0.99, 0.001, 0.0], [bound[1], 1, 1000, 0.01])
    if factors is None:
        bound_factors = [str(i).zfill(2) for i in range(bound[0], bound[1] + 1, gap)]
    else:
        bound_factors = [str(x).zfill(2) for x in factors]
    mid = int((bound[0] + bound[1]) / 2)
    # line_list = []
    # PSEs = []
    if reference_num is None:
        # tp0 but you can change with reference_head
        reference = reference_head + str(mid).zfill(2)
    else:
        reference = reference_head + str(reference_num).zfill(2)
    aline = []
    for f2 in bound_factors:
        comp_data = group_trials(task_compare, task_reference, [comp_head + f2, reference],
                                 paired_method=paired_method, )
        prob_a = compare_model.forward(comp_data)
        pob_a, pred_a = torch.max(prob_a.data, 1)
        count = 0
        for i in pred_a:
            if i == 1:
                count += 1
        t = count / pred_a.shape[0]
        aline.append(t)
    # line_list.append(aline)
    t = [int(x) for x in bound_factors]
    x = [bound[0] + i * 0.2 for i in range(int((bound[1] - bound[0]) / 0.2))]
    xt = reference_num
    if log_scale:
        t = np.log2(t)
        xt = np.log2(xt)
        x = np.log2(x)

    bmin = min(t)
    b0 = bmin - 0.5
    bmax = max(t)
    b1 = bmax + 0.5
    bound_cp = ([b0, 0.99, 0.001, 0.0], [b1, 1, 10, 0.01])

    p1, _ = curve_fit(sigmoid, xdata=t, ydata=aline, bounds=(bound_cp[0], bound_cp[1]))

    y_pre = sigmoid(x, p1[0], p1[1], p1[2], p1[3])
    label = reference_head + 'exp_units' if curve_name is None else curve_name

    plt.scatter(t, aline, marker='*')
    plt.plot(x, y_pre, label=label)
    if log_scale:
        pse = np.exp2(p1[0])
    else:
        pse = p1[0]
    return (label, pse)


def make_df_from_pse_lists(pse_lists, columns=None):
    # columns is the exp name of each pse_list
    if columns is None:
        columns = ['exp' + str(x) for x in range(len(pse_lists))]
    df = pd.DataFrame(index=[x[0] for x in pse_lists[0]])
    for it in range(len(pse_lists)):
        kd = {x[0]: x[1] for x in pse_lists[it]}
        df[columns[it]] = pd.Series(kd)
    return df


def plot_human_single_s_curve(compare_model, task_compare, task_reference, bound, reference_head, reference_num,
                              comp_head, curve_name=None, gap=1, paired_method=1, factors=None, log_scale=False):
    compare_model.eval()
    # for model , if A > B THEN return prediction 1.
    # here we ask model if tp > reference or not, and return it choice porprotion
    # the input bound should be symmetry about an odd pn.
    # only one ref group compared with one compare group
    bound_va = [0, 1.1]
    bounds = ([bound[0], bound_va[0], 0.5, 0.0], [bound[1], bound_va[1], 2, 0.5])
    if factors is None:
        bound_factors = [str(i).zfill(2) for i in range(bound[0], bound[1] + 1, gap)]
    else:
        bound_factors = [str(x).zfill(2) for x in factors]
    mid = int((bound[0] + bound[1]) / 2)
    # line_list = []
    # PSEs = []
    if reference_num is None:
        # tp0 but you can change with reference_head
        reference = reference_head + str(mid).zfill(2)
    else:
        reference = reference_head + str(reference_num).zfill(2)
    aline = []
    for f2 in bound_factors:
        comp_data = group_trials(task_compare, task_reference, [comp_head + f2, reference],
                                 paired_method=paired_method, )
        prob_a = compare_model.forward(comp_data)
        pob_a, pred_a = torch.max(prob_a.data, 1)
        count = 0
        for i in pred_a:
            if i == 1:
                count += 1
        t = count / pred_a.shape[0]
        aline.append(t)
    # line_list.append(aline)
    t = [int(x) for x in bound_factors]
    bounds_cp = bounds[1].copy()
    max_low_bound = min(aline)
    if max_low_bound > 0:
        bounds_cp[-1] = max_low_bound
    else:
        bounds_cp[-1] = 0.01
    p1, _ = curve_fit(sigmoid, xdata=t, ydata=aline, bounds=(bounds[0], bounds_cp))
    x = [bound[0] + i * 0.2 for i in range(int((bound[1] - bound[0]) / 0.2))]
    y_pre = sigmoid(x, p1[0], p1[1], p1[2], p1[3])

    label = reference_head + '-exp-units' if curve_name is None else curve_name
    if log_scale:
        t = np.log2(np.array(t))
        plt.scatter(t, aline, marker='*')
        x = np.log2(np.array(x))
        plt.plot(x, y_pre, label=label)
    else:
        plt.scatter(t, aline, marker='*')
        plt.plot(x, y_pre, label=label)
    return (label, p1[0])

def en_vs_an_balance_input(compare_model, axis_df, esti_df,AN,EN,paired_method=1):
    compare_model.eval()
    # for model , if A > B THEN return prediction 1.
    # EN  = EXP-GROUP-HEAD + EN , SO DO AN
    lr_want = 0
    comp_data = group_trials(esti_df, axis_df, [EN, AN],paired_method=paired_method)
    prob = compare_model.forward(comp_data)
    pob_lr, pred_lr = torch.max(prob.data, 1)
    rl_want = 1
    comp_data = group_trials(axis_df,esti_df, [AN,EN],paired_method=paired_method)
    prob = compare_model.forward(comp_data)
    pob_rl, pred_rl = torch.max(prob.data, 1)
    if pred_lr.shape[0] == pred_rl.shape[0]:
        compare_num = pred_lr.shape[0]
        valid_count = 0
        lr_bias_num=0
        count = 0
        for i in range(compare_num):
            if pred_lr[i] == pred_rl[i]:
                lr_bias_num+=1
            else:
                valid_count+=2
                if pred_lr[i]==lr_want:
                    count+=1
                if pred_rl[i]==rl_want:
                    count+=1
                if count%2!=0:
                    print('here are bugs!')
        ig_dif_count = 0
        for i in range(compare_num):
            if pred_lr[i]==lr_want:
                ig_dif_count+=1
            if pred_rl[i]==rl_want:
                ig_dif_count+=1
        ig_dif = ig_dif_count/2/compare_num
        if lr_bias_num!=0:
            print('num of bias-compare:'+AN+'vs'+EN+':',lr_bias_num,' /tot:'+str(compare_num))
        if valid_count:
            unbias_cp = count / valid_count
        else:
            unbias_cp = np.NAN
#             print([i for i in np.array( pred_rl)[:100]])
#             print([i for i in np.array(pred_lr)[:100]])
    else:
        print('inconsistent input LR')
        raise Exception
    # aline
    return (ig_dif,unbias_cp)
#     return unbias_cp
def en_vs_ans_balance(compare_model, axis_df, esti_df,axis_group_head,axis_nums,EN,paired_method=1):
    aline_ign_dif = []
    aline_del_dif = []
    for af in axis_nums:
        af_str = str(af).zfill(2)
        AN = axis_group_head+af_str
        cp_af = en_vs_an_balance_input(compare_model,axis_df,esti_df,AN=AN,EN=EN,paired_method=paired_method)
        aline_ign_dif.append(cp_af[0])
        aline_del_dif.append(cp_af[1])
    return (aline_ign_dif,aline_del_dif)
def dif_group_en_vs_ans_balance(compare_model, axis_df, esti_df,axis_group_head,axis_nums,exp_group_heads,esti_num,
                               ign_del='all',paired_method=1):
    group_out_line = []
    for group in exp_group_heads:
        EN = group + str(esti_num).zfill(2)
        group_line = en_vs_ans_balance(compare_model,axis_df,esti_df,axis_group_head,axis_nums,EN=EN,paired_method=paired_method)
        group_out_line.append(group_line)
    if ign_del =='ign':
        return [x[0] for x in group_out_line]
    elif ign_del == 'del':
        return [x[1] for x in group_out_line]
    else:
        return group_out_line
def dif_ens_vs_ans_balance(compare_model, axis_df, esti_df,axis_group_head,axis_nums,exp_group_head,esti_nums,ign_del='all',paired_method=1):
    en_lines = []
    for en in esti_nums:
        EN = exp_group_head+str(en).zfill(2)
        en_line = en_vs_ans_balance(compare_model,axis_df,esti_df,axis_group_head,axis_nums,EN=EN,paired_method=paired_method)
        en_lines.append(en_line)
    if ign_del =='ign':
        return [x[0] for x in en_lines]
    elif ign_del == 'del':
        return [x[1] for x in en_lines]
    else:
        return en_lines


def s_fit_for_aline(axis_nums, aline, curve_name, log_scale=True,color = None):
    if log_scale:
        x_axis = np.log2(axis_nums)
    else:
        x_axis = np.array((axis_nums))
    bmin = min(x_axis)
    bmax = max(x_axis)
    b0 = bmin - 0.5
    b1 = bmax + 0.5
    bound_cp = ([b0, 0.99, 0.0001, 0.0], [b1, 1, 100, 0.01])

    p1, _ = curve_fit(sigmoid, xdata=x_axis, ydata=aline, bounds=(bound_cp[0], bound_cp[1]))

    step = (bmax - bmin) / 100
    x_fit = [bmin + i * step for i in range(101)]
    x_fit = np.array(x_fit)
    y_pre = sigmoid(x_fit, p1[0], p1[1], p1[2], p1[3])

    plt.scatter(x_axis, aline, marker='*', color='r')
    if color is None:
        plt.plot(x_fit, y_pre, label=curve_name)
    else:
        plt.plot(x_fit, y_pre, label=curve_name,c=color)
    if log_scale:
        pse = np.exp2(p1[0])
    else:
        pse = p1[0]
    return (curve_name, pse)


def balance_confused_matrix(compare_model, axis_df, esti_df,axis_group_head,axis_nums,exp_group_head,esti_nums,ign_del='ign'):
    # ! ref_heads
    inds = [str(x).zfill(2) for x in esti_nums]
    inds = inds[::-1]
    draw_df = pd.DataFrame(index=inds, columns=[str(x).zfill(2) for x in axis_nums], dtype=np.float32)
    for en in esti_nums:
        EN = exp_group_head+str(en).zfill(2)
        en_line = en_vs_ans_balance(compare_model,axis_df,esti_df,axis_group_head,axis_nums,EN=EN)
        if ign_del =='ign':
            ign = en_line[0]
            draw_df.loc[str(en).zfill(2), :] = [np.float(x) for x in ign]
        else:
            del_str = en_line[1]
            draw_df.loc[str(en).zfill(2), :] = [np.float(x) for x in del_str]
    return draw_df


def change_cp_to_ac(df):
    ndf = pd.DataFrame(index=df.index,columns=df.columns,dtype=np.float)
    for col in df.columns:
        c = int(col)
        for ind in df.index:
            i = int(ind)
            if i>c:
                ndf.loc[ind,col] = 1-df.loc[ind,col]
            else:
                ndf.loc[ind,col] = df.loc[ind,col]
    return ndf

import seaborn as sns
def accuracy_map(compare_model, axis_df, esti_df,axis_group_head,axis_nums,exp_group_head,esti_nums,ign_del='ign'):
    ba = balance_confused_matrix(compare_model, axis_df, esti_df,axis_group_head,axis_nums,exp_group_head,esti_nums,ign_del=ign_del)
    ac_map = change_cp_to_ac(ba)
    sns.heatmap(data=ac_map, cmap=plt.cm.hot)
    plt.xlabel('axis_set')
    plt.ylabel('esti_set')
    plt.title('accuracy map')
    plt.legend()
    # plt.savefig(os.path.join( save_path,save_name+'.png'), dpi=300,face_color='white')
    # plt.show()