# _*_ coding:utf-8 _*_
"""
框架API模块 (framework)
提供高级工作流：数据加载、响应提取、曲线拟合等

职责: 高级工作流和数据处理
依赖: core/analysis, utils/file_utils, torch, cv2
"""
from typing import List, Optional, Dict, Tuple, Union, Any, Callable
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
import sys
from pathlib import Path
# 兼容性导入：支持新旧路径
try:
    from . import analysis as ha_api
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core import analysis as ha_api

### number distance
## not plt.show() use plt.store please
def ARND_single_f2_pnx(pndf, groups,f2, columns=None):
    if columns is None:
        columns = pndf.columns

    for group_name in groups:
        dis_ind = group_name+str(f2).zfill(2)
        nds=[]
        ys = []
        for cl in columns:
            nd= f2-int(cl)
            y = pndf.loc[dis_ind,cl]
            nds.append(nd)
            ys.append(y)

        plt.plot(nds, ys, label=group_name)
    plt.title('numerical-distance')
    plt.plot([0, 0], [0, 1], c='black', linestyle="--")
#     plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)

def nd1_line_plot_df_mean_unit_all_num_dis_mul_groups(df, groups, columns=None, move_center=True):
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}

    if move_center:
        for pn in columns:
            m = None
            mi = None
            pn_num = int(pn)
            mc = pn_num
            for group_name in groups:
                y_value = df.loc[g_dict[group_name], pn]
                gnl = len(group_name)
                if mi is None:
                    mi = min(y_value)
                    m = max(y_value)
                    yv = list(y_value)
                    indmc = yv.index(m)
                    gf = g_dict[group_name][indmc]
                    mc = int(gf[gnl:])
                else:
                    mi = mi if mi < min(y_value) else min(y_value)
                    m = m if m > max(y_value) else max(y_value)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - mc for x in x_list]
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name], x_list, y_value)

    my = 0
    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd]) / len(dis_dict[nd]))
        my = max(y_list) if max(y_list) > my else my
        plt.plot(num_dis, y_list, label=group_name)

    plt.title('numerical-distance')
    plt.plot([0, 0], [0, my], c='black', linestyle="--")
    plt.legend()

def nd3_line_plot_df_mean_unit_all_num_dis_norm_mul_groups(df, groups, columns=None, move_center=True):
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    norm_df = ha_api.normalize_in_group(df, groups=groups)
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}

    if move_center:
        for pn in columns:
            m = None
            mi = None
            pn_num = int(pn)
            mc = pn_num
            for group_name in groups:
                y_value = norm_df.loc[g_dict[group_name], pn]
                gnl = len(group_name)
                if mi is None:
                    mi = min(y_value)
                    m = max(y_value)
                    yv = list(y_value)
                    indmc = yv.index(m)
                    gf = g_dict[group_name][indmc]
                    mc = int(gf[gnl:])
                else:
                    mi = mi if mi < min(y_value) else min(y_value)
                    m = m if m > max(y_value) else max(y_value)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - mc for x in x_list]
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name], x_list, y_value)
    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd]) / len(dis_dict[nd]))
        plt.plot(num_dis, y_list, label=group_name)

    plt.title('numerical-distance')
    plt.plot([0, 0], [0, 1], c='black', linestyle="--")
    plt.legend()

def nd2_line_plot_df_mean_unit_all_num_dis_mul_groups_norm(df, groups, columns=None, move_center=True):
    # the input df is the avg for same unit's same numerosity, then the avg of each unit was normalised
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    norm_df = ha_api.normalize_in_group(df)
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}

    if move_center:
        for pn in columns:
            m = None
            mi = None
            pn_num = int(pn)
            mc = pn_num
            for group_name in groups:
                y_value = norm_df.loc[g_dict[group_name], pn]
                gnl = len(group_name)
                if mi is None:
                    mi = min(y_value)
                    m = max(y_value)
                    yv = list(y_value)
                    indmc = yv.index(m)
                    gf = g_dict[group_name][indmc]
                    mc = int(gf[gnl:])
                else:
                    mi = mi if mi < min(y_value) else min(y_value)
                    m = m if m > max(y_value) else max(y_value)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - mc for x in x_list]
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name], x_list, y_value)
    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd]) / len(dis_dict[nd]))
        plt.plot(num_dis, y_list, label=group_name)

    plt.title('numerical-distance')
    plt.plot([0, 0], [0, m], c='black', linestyle="--")
    plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)

def plot_with_error_all_cols(df,error):
    plt.title('Normalized tuning curve of pn-units')
    for col  in df.columns:
        x = [int(t[-2:]) for t in df.index]
        y = df.loc[:,col]
        err = error[col].values
        plt.plot(x,y)
        plt.errorbar(x,y,yerr=err)
    plt.savefig('./for_thesis_figs/norm_tuning_c_error.png',facecolor='white',dpi=300)
    plt.show()
    plt.close()

def store_num_dis(d, x, y):
    dk = list(d.keys())
    for k in x:
        if k not in dk:
            d[k] = []
    for i in range(len(x)):
        d[x[i]].append(y[i])
    return d

def create_pn_dict_ad_group(df_input,group):
    di = {}
    inds = list(df_input.index)
    gl = len(group)
    g_ind = [x for x in inds if x[:gl]==group]
    df=df_input.loc[g_ind,:]
    pnkeys=[x[gl:] for x in g_ind]
    for it in pnkeys:
        di[str(it)] = []
    units = df.columns
    a = df.values
    max_inds = np.argmax(a, axis=0)
    for i in range(len(units)):
        k = pnkeys[max_inds[i]]
        di[k].append(units[i])
    return di


def nds_pn_units(d1, d2):
    keys = list(d1.keys())
    df = pd.DataFrame(index=keys[::-1], columns=keys, dtype=np.float)

    for key1 in keys:
        kl1 = d1[key1]
        ind_dict = {}
        for init in keys:
            ind_dict[init] = 0

        for x in kl1:
            for key2 in keys:
                kl2 = d2[key2]
                if x in kl2:
                    ind_dict[key2] += 1
                    break

        for key2 in keys:
            df.loc[key1, key2] = ind_dict[key2]
    return df
def plot_nd(nds):
    d2l= nds.columns
    d1l = nds.index
    p = {}
    for d2 in d2l:
        for d1 in d1l:
            p[str(int(d2)-int(d1))]=0
    for d2 in d2l:
        for d1 in d1l:
            va = int(nds.loc[d1,d2])
            p[str(int(d2)-int(d1))] += va
    x_list = list(p.keys())
    x_list=[int(x) for x in x_list]
    x_list.sort()
    y_list = [p[str(k)] for k in x_list]
    plt.bar(x_list,y_list)
    return p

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
    plt.show()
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
        plt.title(str(i)+'ly-weight')
        count_num(layer_weight_list[i])
        weight_list.append((np.mean(layer_weight_list[i]),np.std(layer_weight_list[i])))
        plt.close()

        plt.figure()
        plt.title(str(i)+'ly-bias')
        bias_list.append((np.mean(layer_weight_list[i]),np.std(layer_weight_list[i])))
        count_num(layer_bias_list[i])
        plt.close()
    return weight_list,bias_list

'''
api for stage one
or sub-program for stage one
'''
def read_ir_img_to_tensor(path):
    img = cv2.imread(path)
    new_img = cv2.resize(img,(224,224))
    # cv2.imshow('ori',img)
    # cv2.imshow('new',new_img)
    # cv2.waitKey(10000)
    tensor = torch.from_numpy(np.asarray(new_img)).permute(2, 0, 1).float() / 255.0
    tensor = tensor.reshape((1, 3, 224, 224))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor
def read_img_to_tensor(path,use_cuda=False):
    img = cv2.imread(path)
    tensor = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
    tensor = tensor.reshape((1, 3, 224, 224))
    if torch.cuda.is_available() and use_cuda:
        tensor = tensor.cuda()
    return tensor
def get_layer(model: nn.Module, x: torch.Tensor, num: int) -> torch.Tensor:
    model.eval()
    for i in range(num):
        x = model.features[i](x)
#     x=x.view(x.size(0), -1)[0].cpu().detach().numpy()
#     print(x.shape)
    return x
def get_dir_response_select_layer(model: nn.Module,
                                  data_path: str,
                                  set_layer_want: int,
                                  groups: Optional[List[str]] = None,
                                  factors: Optional[List[int]] = None) -> pd.DataFrame:
    # the fold where you place your data
    # under data_path, folds of groups, groups indicate the sub-groups we want to exam.
    # if factors = None, we get all groups, we can get groups resp one by one by passing factors=[group-x]
    # all the output will be store in dataframe, the columns are units of nn and the rows are the input image
    # return the dataframe and another index of the input images.
    # the groups and factors your want to fetch
    model.eval()
    ratio = 1
    df_count = 0
    index = []
    # use groups to store between-groups factor
    time_start = dt.datetime.now()
    if groups is None:
        groups = os.listdir(data_path)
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
            num_t = int(len(repeat_trials)*ratio)
            for trial in repeat_trials[:num_t]:
                trial_path = os.path.join(inter_group_path, trial)
                # get each image
                # read the img into the tensor format
                img = read_img_to_tensor(trial_path)
                response = get_layer(model,img,set_layer_want)
                # we should know about the image
                #response = model.features(img) # in model we use batch forward that means in flatten will be (batch,length) so we need to index the batch with 0
                # response = model.get_layer_x(img,10)
                response = response.view(response.size(0), -1)[0].cpu().detach().numpy()
                # or response = model.get_response(img)
                if df_count == 0:
                    l = response.shape[0]
                    columns = ['units'+str(i).zfill(6) for i in range(l)]
                    df_step1 = pd.DataFrame(columns=columns)
                #             response = response.tolist()
                df_step1.loc[df_count] = response
                index.append(bt_group_name + inter_group.zfill(2) + trial[:-4])
                df_count += 1
#                 print(df_step1.shape)
            if df_count % 1000 == 0:
                time_end = dt.datetime.now()
                print('process', str(int(df_count / 1000)), '1k')
                print('%s' % (time_end - time_start))
    df_step1.index = index
    time_end = dt.datetime.now()
    print('%s' % (time_end - time_start))
    return df_step1
def get_dir_response_select_layer_select_units(model: nn.Module,
                                               data_path: str,
                                               set_layer_want: int,
                                               select_units: List[str],
                                               ratio: float = 1,
                                               img_id_list: Optional[List[str]] = None,
                                               groups: Optional[List[str]] = None,
                                               factors: Optional[List[int]] = None) -> pd.DataFrame:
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
                num_t = int(len(repeat_trials)*ratio)
                select_trials=repeat_trials[:num_t]
            else:
                select_trials = [repeat_trials[stx] for stx in img_id_list]
            for trial in select_trials:
                trial_path = os.path.join(inter_group_path, trial)
                # get each image
                # read the img into the tensor format
                img = read_img_to_tensor(trial_path)
                response = get_layer(model,img,set_layer_want)
                # we should know about the image
                #response = model.features(img) # in model we use batch forward that means in flatten will be (batch,length) so we need to index the batch with 0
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
    print(t_ed-t_start)
    return df_select
'''
api for compare task
'''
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

def group_trials(df1, df2, fix_list,paired_method=1, ):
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


def plot_s_curve_final_edition(compare_model: nn.Module,
                               task_change: pd.DataFrame,
                               task_reference: pd.DataFrame,
                               bound: List[int],
                               factors: Optional[List[int]] = None,
                               reference_head: str = 'tp0',
                               reference_num: Optional[int] = None,
                               groups_head: Optional[List[int]] = None,
                               paired_method: int = 1,
                               save_path: Optional[str] = None) -> List[Tuple[str, float]]:
    # for model , if A > B THEN return prediction 1.
    # here we ask model if tp > reference or not, and return it choice porprotion
    # the input bound should be symmetry about an odd pn.
    # groups_head the topo-group you want to compare
    compare_model.eval()
    bound_va = [0, 1.1]
    bounds = ([bound[0], bound_va[0], 0.5, 0.0], [bound[1], bound_va[1], 2, 0.5])
    if factors is None:
        g2 = [str(i).zfill(2) for i in range(bound[0], bound[1] + 1, 2)]
    else:
        g2 = [str(x).zfill(2) for x in factors]
    if bound[0]<12:
        k = int(bound[0] / 2) + 1  # int fetch the integer part of number, but k is the upper limitation of range
    else:
        k = 7

    mid = int((bound[0] + bound[1]) / 2)
    line_list = []
    PSEs = []
    if reference_num is None:
        # tp0 but you can change with reference_head
        reference = reference_head + str(mid).zfill(2)
    else:
        reference = reference_head + str(reference_num).zfill(2)
    if groups_head is None:
        g = [str(i) for i in range(k)]
    else:
        g = [str(x) for x in groups_head]
    for head in g:
        aline = []
        for fg2 in g2:
            comp_data = group_trials(task_change, task_reference, [head + fg2, reference],paired_method=paired_method)
            prob_a = compare_model.forward(comp_data)
            pob_a, pred_a = torch.max(prob_a.data, 1)
            count = 0
            for i in pred_a:
                if i == 1:
                    count += 1
            t = count / pred_a.shape[0]
            aline.append(t)
        line_list.append(aline)
        t = [int(x) for x in g2]
        #     t = [np.log2(x) for x in t]

        bounds_cp = bounds[1].copy()
        max_low_bound = min(aline)
        if max_low_bound > 0:
            bounds_cp[-1] = max_low_bound
        else:
            bounds_cp[-1] = 0.01
        p1, _ = curve_fit(sigmoid, xdata=t, ydata=aline, bounds=(bounds[0], bounds_cp))
        x = [bound[0] + i * 0.2 for i in range(int((bound[1] - bound[0]) / 0.2))]
        y_pre = sigmoid(x, p1[0], p1[1], p1[2], p1[3])

        plt.scatter(t, aline, marker='*')
        plt.plot(x, y_pre, label=head + 'tp-units')
        PSEs.append((head + 'tp-units', p1[0]))
    #     plt.plot(t,aline,label=head)

    plt.legend()
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()
    for pse in PSEs:
        print(pse)
    return (PSEs)

def plot_mul_ref_groups_s_curve(compare_model, task_compare, task_reference, bound, reference_heads, reference_num,
                 comp_head,factors=None, gap=1,paired_method=1,save_path=None):
    # ! ref_heads
    plt.figure()
    PSEs = []
    for ref_group in reference_heads:
        pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference, bound=bound,reference_head=ref_group, reference_num=reference_num,
                 comp_head=comp_head,gap=gap, factors=factors,paired_method=paired_method)
        PSEs.append(pse_info)
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()
    for pse in PSEs:
        print(pse)
    return (PSEs)
def plot_mul_comp_groups_s_curve(compare_model, task_compare, task_reference, bound, reference_head, reference_num,
                 comp_heads,factors=None,gap=1,paired_method=1, save_path=None):
    # comp_heads
    plt.figure()
    PSEs = []
    for g_head in comp_heads:
        pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference, bound=bound,reference_head=reference_head, reference_num=reference_num,
                 comp_head=g_head, gap=gap,factors=factors,paired_method=paired_method)
        PSEs.append(pse_info)
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()
    for pse in PSEs:
        print(pse)
    return (PSEs)


def plot_s_curve_along_exp_factors(compare_model, task_compare_list, task_reference_list,task_name_list,bound, reference_head, reference_num,
                 comp_head,factors=None,gap=1,paired_method=1,save_path=None):
    # comp_heads
    plt.figure()
    PSEs = []
    for i in range(len(task_name_list)):
        task_compare = task_compare_list[i]
        task_reference = task_reference_list[i]
        task_name = task_name_list[i]
        pse_info = plot_single_s_curve(compare_model, task_compare=task_compare, task_reference=task_reference,
                bound=bound,reference_head=reference_head, reference_num=reference_num,
                 comp_head=comp_head, paired_method=paired_method,gap=gap,factors=factors,curve_name=task_name)
        PSEs.append((task_name,pse_info[1]))
    if save_path is not None:
        plt.savefig(save_path)
    return PSEs

def plot_single_s_curve(compare_model, task_compare, task_reference, bound, reference_head, reference_num,
                 comp_head,curve_name=None,gap=1,paired_method=1,factors=None):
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
        comp_data = group_trials(task_compare, task_reference, [comp_head + f2, reference],paired_method=paired_method,)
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

    plt.scatter(t, aline, marker='*')
    label = reference_head + '-tp-units' if curve_name is None else curve_name
    plt.plot(x, y_pre, label=label)
    return (label, p1[0])

def make_df_from_pse_lists(pse_lists,columns=None):
    # columns is the exp name of each pse_list
    if columns is None:
        columns = ['exp'+str(x) for x in range(len(pse_lists))]
    df = pd.DataFrame(index=[x[0] for x in pse_lists[0]])
    for  it in range(len(pse_lists)):
        kd = {x[0]:x[1] for x in pse_lists[it]}
        df[columns[it]] = pd.Series(kd)
    return df


def get_single_compare_trial(compare_model, task_axis, task_exp, axis_factors, exp_group_head, exp_num,
                             axis_group_head, gap=1):
    compare_model.eval()
    # for model , if A > B THEN return prediction 1.
    bound_factors = [str(x).zfill(2) for x in axis_factors]
    reference = exp_group_head + str(exp_num).zfill(2)
    aline = []

    for f2 in bound_factors:
        comp_data = group_trials(task_axis, task_exp, [axis_group_head + f2, reference])
        prob_a = compare_model.forward(comp_data)
        pob_a, pred_a = torch.max(prob_a.data, 1)
        count = 0
        for i in pred_a:
            if i == 1:
                count += 1
        t = count / pred_a.shape[0]
        aline.append(t)
    # aline
    return aline


def plot_mul_matrix_ref_comp(compare_model, task_axis, task_exp, axis_factors, exp_group_head, exp_num_list,
                             axis_group_head, gap=1):
    # ! ref_heads
    inds = [str(x).zfill(2) for x in exp_num_list]
    inds = inds[::-1]
    draw_df = pd.DataFrame(index=inds, columns=[str(x).zfill(2) for x in axis_factors], dtype=np.float32)
    dict_df = {}
    for exp_num in exp_num_list:
        compare_out = get_single_compare_trial(compare_model, task_axis=task_axis, task_exp=task_exp,
                                               axis_factors=axis_factors,
                                               exp_group_head=exp_group_head, exp_num=exp_num,
                                               axis_group_head=axis_group_head, gap=gap)
        draw_df.loc[str(exp_num).zfill(2), :] = [np.float(x) for x in compare_out]

    return draw_df



# for confused matrix
def single_compare(compare_model, task_axis, task_exp, axis_factors,axis_group_head, exp_group_head, exp_num,
                              prefer,gap=1):
    compare_model.eval()
    # for model , if A > B THEN return prediction 1.
    bound_factors = [str(x).zfill(2) for x in axis_factors]
    reference = exp_group_head + str(exp_num).zfill(2)
    aline = []

    for f2 in bound_factors:
        # label depend by f2 of axis and the reference's exp_num
        if prefer:
            label_want = 0 if int(f2)<int(exp_num) else 1
        else:
            label_want = 1 if int(f2)>int(exp_num) else 0
        comp_data = group_trials(task_axis, task_exp, [axis_group_head + f2, reference])
        prob_a = compare_model.forward(comp_data)
        pob_a, pred_a = torch.max(prob_a.data, 1)
        count = 0
        for i in pred_a:
            if i == label_want:
                count += 1
        t = count / pred_a.shape[0]
        aline.append(t)
    # aline
    return aline

def confused_matrix_df(compare_model, task_axis, task_exp, axis_factors,axis_group_head, exp_group_head, exp_num_list,
                         gap=1,prefer=1):

    # ! ref_heads
    inds = [str(x).zfill(2) for x in exp_num_list]
    inds = inds[::-1]
    draw_df = pd.DataFrame(index=inds, columns=[str(x).zfill(2) for x in axis_factors], dtype=np.float32)
    dict_df = {}
    for exp_num in exp_num_list:
        compare_out = single_compare(compare_model, task_axis=task_axis, task_exp=task_exp,
                                               axis_factors=axis_factors,axis_group_head=axis_group_head,
                                               exp_group_head=exp_group_head, exp_num=exp_num,
                                                gap=gap,prefer=prefer)
        draw_df.loc[str(exp_num).zfill(2), :] = [np.float(x) for x in compare_out]

    return draw_df