# _*_ coding:utf-8 _*_
"""
分析工具模块 (analysis)
提供统计分析功能：ANOVA、调谐曲线、统计归一化等

职责: 统计分析功能
依赖: utils/file_utils, pandas, numpy, scipy, pingouin
"""
from typing import List, Optional, Dict, Tuple, Union, Any
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
import pandas as pd
import datetime as dt
import pingouin as pg
import os
from scipy.stats import pearsonr as psr
import pickle
import sys
from pathlib import Path
# 兼容性导入：支持新旧路径
try:
    from ..utils import file_utils as help_api
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from utils import file_utils as help_api
ratio = 1

'''
def read_img_to_tensor(path):
    img = cv2.imread(path)
    tensor = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
    tensor = tensor.reshape((1, 3, 224, 224))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor
def get_dir_response(model,data_path,groups=None):
    # the fold where you place your data
    # under data_path, folds of groups, groups indicate the sub-groups we want to exam.
    # if factors = None, we get all groups, we can get groups resp one by one by passing factors=[group-x]
    # all the output will be store in dataframe, the columns are units of nn and the rows are the input image
    # return the dataframe and another index of the input images.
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
        for inter_group in inter_group_list:
            print(bt_group_name, '-', inter_group)
            inter_group_path = os.path.join(bt_group_path, inter_group)
            repeat_trials = os.listdir(inter_group_path)
            num_t = int(len(repeat_trials)*ratio)
            for trial in repeat_trials[:num_t]:
                trial_path = os.path.join(inter_group_path, trial)
                # get each image
                # read the img into the tensor format
                img = read_img_to_tensor(trial_path)
                # we should know about the image
                response = model.get_response(img)[0] # in model we use batch forward that means in flatten will be (batch,length) so we need to index the batch with 0
                # response = model.get_layer_x(img,10)
                # response = response.view(response.size(0), -1)[0].cpu().detach().numpy()
                # or response = model.get_response(img)
                if df_count == 0:
                    l = response.shape[0]
                    columns = ['units'+str(i).zfill(5) for i in range(l)]
                    df_step1 = pd.DataFrame(columns=columns)
                #             response = response.tolist()
                df_step1.loc[df_count] = response
                index.append(bt_group_name + inter_group + trial[:-4])
                df_count += 1
            if df_count % 10000 == 0:
                time_end = dt.datetime.now()
                print('process', str(int(df_count / 1000)), '10k')
                print('%s' % (time_end - time_start))
            df_step1.index = index
    return df_step1
def get_layer(model,x,num):
    model.eval()
    for i in range(num):
        x = model.features[i](x)
#     x=x.view(x.size(0), -1)[0].cpu().detach().numpy()
#     print(x.shape)
    return x
def get_dir_response_select_layer(model: nn.Module,
                                  data_path: str,
                                  set_lay_want: int,
                                  groups: Optional[List[str]] = None) -> pd.DataFrame:
    # the fold where you place your data
    # under data_path, folds of groups, groups indicate the sub-groups we want to exam.
    # if factors = None, we get all groups, we can get groups resp one by one by passing factors=[group-x]
    # all the output will be store in dataframe, the columns are units of nn and the rows are the input image
    # return the dataframe and another index of the input images.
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
        for temp_item in inter_group_list:
            if int(temp_item)%2==0 or temp_item=='01':
                new_inter_group_list.append(temp_item)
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
                response = get_layer(model,img,set_lay_want)
                # we should know about the image
#                 response = model.features(img) # in model we use batch forward that means in flatten will be (batch,length) so we need to index the batch with 0
                # response = model.get_layer_x(img,10)
                response = response.view(response.size(0), -1)[0].cpu().detach().numpy()
                # or response = model.get_response(img)
                if df_count == 0:
                    l = response.shape[0]
                    columns = ['units'+str(i).zfill(6) for i in range(l)]
                    df_step1 = pd.DataFrame(columns=columns)
                #             response = response.tolist()
                df_step1.loc[df_count] = response
                index.append(bt_group_name + inter_group + trial[:-4])
                df_count += 1
#                 print(df_step1.shape)
            if df_count % 10000 == 0:
                time_end = dt.datetime.now()
                print('process', str(int(df_count / 1000)), '10k')
                print('%s' % (time_end - time_start))
        df_step1.index = index
    return df_step1
'''

def two_way_anova(df: pd.DataFrame,
                  factors: Optional[List[str]] = None,
                  units: Optional[List[str]] = None,
                  p_value_for_anova: float = 0.05) -> List[str]:
    if factors is None:
        factors = ['bt_group','inter_group']
    if units is None:
        units = list(df.columns)
    for f in factors:
        if f in units:
            units.remove(f)
    units_num = len(units)
    if units_num==df.shape[1]:
        print('failed removing')
    # two way anova analysis
    time_start = dt.datetime.now()
    marker_list = []
    error = 0
    outcome = []
    for i in range(units_num):
        unit = units[i]
        aov = pg.anova(data=df, dv=unit, between=factors)
        try:
            temp = aov['p-unc']
        except KeyError:
            error += 1
        else:
            if aov['p-unc'][0] > p_value_for_anova and aov['p-unc'][1] < p_value_for_anova:
                if aov['p-unc'][2] > p_value_for_anova:
                    marker_list.append(unit)
                    outcome.append([i, temp[0], temp[1], temp[2]])
        if i % 1000 == 0:
            time_end = dt.datetime.now()
            print('process', str(int(i / 1000)), 'k')
            print('%s' % (time_end - time_start))
    return marker_list
def get_total(df,index_range=None):
    indexs = df.index

    f1 = list(np.unique([x[0] for x in indexs]))
    f2 = list(np.unique([x[1] for x in indexs]))
    for item in f2:
        temp = df.loc[(f1,item),:].mean(axis=0)
        df.loc[('total',item),:] = temp
    return df

def mean_trials(df):
    # 这个比下面那个要好。 average_for_repeat_trails
    columns = df.columns
    avg_df = pd.DataFrame(columns=columns,dtype='float64')
    indexs = np.unique(df.index)
    for ind in indexs:
        avg_df.loc[ind,:] = df.loc[ind,:].mean(axis=0)
    return avg_df
#
def mean_df(df: pd.DataFrame,
           dim: int = 1,
           ind_start: int = 1,
           return_se: int = 0,
           return_std: int = 0,
           ind_end: Optional[int] = None,
           pn_dict: Optional[Dict[str, List[str]]] = None) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    # dim = 1 , find the same index and calculate the avg
    # dim = 0 , input should include the dict of columns_list
    # ind_char use to dif the ind's
    # single index!
    # if ind_start is not given, start from 0, so default is 1.
    if dim:
        columns = df.columns
        avg_df = pd.DataFrame(columns=columns, dtype='float64')
        index_copy = df.index.copy()
        if ind_end is None:
            ind_end = len(index_copy[0])
        index = [x[ind_start-1:ind_end] for x in df.index]
        df.index = index
        indexs = np.unique(index)
        for ind in indexs:
            avg_df.loc[ind, :] = df.loc[[ind], :].mean(axis=0)
        #re-store df's index
        df.index = index_copy
        return avg_df
    else:
        avg_df = pd.DataFrame(index=df.index, dtype='float64')
        pn_names = list(pn_dict.keys())
        for i in range(len(pn_names)):
            pn_name = pn_names[i]
            pn_units = pn_dict[pn_name]
            if len(pn_units) >=1:
                dorig = df.loc[:][pn_units]
                columns = dorig.columns
                dorig['avg'] = dorig[columns].mean(axis=1)
                avg_df[pn_name] = dorig['avg']
        se = pd.DataFrame(index=df.index, dtype='float64')
        if return_se:
            for i in range(len(pn_names)):
                pn_name = pn_names[i]
                pn_units = pn_dict[pn_name]
                n_pu = len(pn_units)
                if len(pn_units) >= 1:
                    dorig = df.loc[:][pn_units]
                    columns = dorig.columns
                    dorig['std'] = dorig[columns].std(axis=1)
                    dorig['se'] = dorig['std'].div(np.sqrt(n_pu))
                    se[pn_name] = dorig['se']
        return avg_df,se

def corr_unit(df,unit,groups):
    indexs = df.index
    g_dict = {}
    for group_name in groups:
        t = len(group_name)
        g_dict[group_name] = [x for x in indexs if x[:t] == group_name]
    df_unit = pd.DataFrame(dtype='float64')
    for group_name in groups:
        df_unit[group_name] = df.loc[g_dict[group_name]][unit].values
    corr = df_unit.corr().values.reshape(-1)
    return corr

def corr_df(df,r=0.8,dim=1,groups=None,g_dict=None,units=None):
    if dim:
        if g_dict is None:
            indexs = df.index
            g_dict = {}
            for group_name in groups:
                t = len(group_name)
                g_dict[group_name] = [x for x in indexs if x[:t]==group_name]
        else:
            groups = list(g_dict.keys())
        if units is None:
            all_units = df.columns
        else:
            all_units = units
        nan_count = 0
        cor = []
        for unit in all_units:
            df_unit = pd.DataFrame(dtype='float64')
            for group_name in groups:
                df_unit[group_name] = df.loc[g_dict[group_name],unit].values
            corr = df_unit.corr().values.reshape(-1)
            if min(corr) >= r:
                tag = True
                for x in corr:
                    if np.isnan(x):
                        nan_count += 1
                        tag = False
                        break
                if tag:
                    cor.append(unit)
        print(nan_count,'-nan')
        return cor
def col_group_df(df,groups=None,g_dict=None):
    indexs = list(df.index)
    if g_dict is None:
        g_dict = group_dict(groups,indexs)
    df_unit = pd.DataFrame(dtype='float64')
    unit = df.columns[0]
    for group_name in groups:
        df_unit[group_name] = df.loc[g_dict[group_name]][unit].values
    return df_unit
def group_dict(groups,indexs):
    g_dict = {}
    for group_name in groups:
        t = len(group_name)
        g_dict[group_name] = [x for x in indexs if x[:t] == group_name]
    return g_dict

def get_pearsonr_df(df):
    units = list(df.columns)
    rp_list = []
    for u1 in units:
        for u2 in units:
            if u1 is not u2:
                rp = psr(df[u1],df[u2])
                rp_list.append(rp)
    return rp_list
def find_corr_across_group_units(df,groups,p_requirement=0.05):
    units = list(df.columns)
    final_select = []
    for unit in units:
        unit_df = col_group_df(df[[unit]], groups=groups)
        if judge_pearsonr_df(unit_df,p_requirement=p_requirement):
            final_select.append(unit)
    return final_select

def judge_pearsonr_df(df, p_requirement=0.05):
    units = list(df.columns)
    for u1 in units:
        for u2 in units:
            if u1 is not u2:
                rp = psr(df[u1], df[u2])
                if rp[1] > p_requirement:
                    return False
    return True
def find_pn(df):
    di = {}
    inds = list(df.index)
    for it in inds:
        di[str(it)] = []
    units = df.columns
    a = df.values
    max_inds = np.argmax(a, axis=0)
    for i in range(len(units)):
        k = inds[max_inds[i]]
        di[k].append(units[i])
    return di


def getIndexes(y_predict, y_data):
    n = y_data.size
    # SSEÎªºÍ·½²î
    SSE = ((y_data - y_predict) ** 2).sum()
    # MSEÎª¾ù·½²î
    MSE = SSE / n
    # RMSEÎª¾ù·½¸ù,Ô½½Ó½ü0£¬ÄâºÏÐ§¹ûÔ½ºÃ
    RMSE = np.sqrt(MSE)

    # ÇóR·½£¬0<=R<=1£¬Ô½¿¿½ü1,ÄâºÏÐ§¹ûÔ½ºÃ
    u = y_data.mean()
    SST = ((y_data - u) ** 2).sum()
    SSR = SST - SSE
    R_square = SSR / SST
    return SSE, MSE, RMSE, R_square
def plot_with_error(df,error,save_path=None):
    for col  in df.columns:
        plt.figure()
        plt.title(col)
        x = [int(t[-2:]) for t in df.index]
        y = df.loc[:,col]
        err = error[col].values
        plt.plot(x,y)
        plt.errorbar(x,y,yerr=err)
        if save_path is not None:
            plt.savefig(os.path.join(save_path,col+'.png'))
            plt.close()
        else:
            plt.show()
def jp_plot_with_error(df,error,save_path=None):
    for col  in df.columns:
        plt.figure()
        plt.title(col)
        x = [int(t[-2:]) for t in df.index]
        y = df.loc[:,col]
        err = error[col].values
        plt.plot(x,y)
        plt.errorbar(x,y,yerr=err)
        if save_path is not None:
            plt.savefig(os.path.join(save_path,col+'.png'),facecolor='white', dpi=300)
            # plt.show()
            plt.close()
        else:
            plt.show()
def plot_with_error_all_cols(df,error,save_path=None):
    plt.title('all')
    for col  in df.columns:
        x = [int(t[-2:]) for t in df.index]
        y = df.loc[:,col]
        err = error[col].values
        plt.plot(x,y)
        plt.errorbar(x,y,yerr=err)
    if save_path is not None:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
def store_units(model_name,mul_anova):
    dict_sp = help_api.make_dir(os.getcwd(), 'rep_out')
    di_p = os.path.join(dict_sp, 'units' + model_name[:-4] + '.pkl')
    if os.path.exists(di_p):
        with open(di_p, 'rb') as di:
            #         save_list = []
            save_list = pickle.load(di)
    else:
        with open(di_p, mode='a', encoding='utf-8') as di:
            save_list = []
    save_list.append((model_name, mul_anova))
    with open(di_p, 'wb') as di:
        pickle.dump(save_list, di)
    print(len(mul_anova))
def jp_plot_with_error_all_cols(df,error,save_path=None,show=False):
    import plotting_api
    plt.title('Normalized tuning curve of pn-units')
    scalarMap = plotting_api.init_gist_rainbow(1,30)
    for col  in df.columns:
        x = [int(t[-2:]) for t in df.index]
        y = df.loc[:,col]
        err = error[col].values
        plt.plot(x,y,c=scalarMap.to_rgba(int(col)))
        plt.errorbar(x,y,yerr=err)
    if save_path is not None:
        plt.savefig(save_path,facecolor='white', dpi=300)
        if show:
            plt.show()
        plt.close()
    else:
        plt.show()

def pn_compare_across_group(df,groups,units=None,xran=None):
    g_dict = group_dict(groups,df.index.to_list())
    if units is None:
        units = list(df.columns)
    near_max = []
    if xran is not None:
        cp = xran
    else:
        cp = 3
    for unit in units:
        inds = []
        for group_name in groups:
            group_ind = g_dict[group_name]
            y_value = df.loc[group_ind,unit]
            ind = np.argmax(y_value)
            inds.append(ind)
        if max(inds)-min(inds)<=cp:
            near_max.append(unit)
    return df[near_max]

def plot_df_across_groups(df, groups,units=None,x_new=False,save_path=None):
    g_dict = group_dict(groups,df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        plt.figure()
        plt.title(unit)
        for group_name in groups:
            group_ind = g_dict[group_name]
            y_value = df.loc[group_ind,unit]
            if x_new:
                x_list = list(range(1,len(y_value)+1))
            else:
                x_list = [int(x[-2:]) for x in group_ind]
            plt.plot(x_list,y_value,label=group_name)
        plt.legend()
        if save_path is not None:
            save_name = os.path.join(save_path,str(unit))
            plt.savefig(save_name)
        else:
            plt.show()
        plt.close()

def plot_df_unit_value(df,units=None,x_label=None,groups=None):
    if groups is None:
        groups = ['g0']
        g_dict = {}
        g_dict['g0'] = df.index.to_list()
    else:
        g_dict = group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        for group_name in groups:
            plt.figure()
            plt.title(unit)
            y_value = df.loc[g_dict[group_name],unit]
            if x_label is None:
                x_list = list(range(1, 1 + len(y_value)))
            else:
                x_list = x_label
            plt.scatter(x_list,y_value)
            plt.show()

def nor_array(arr):
    #arr array
    resp_max = max(arr)
    resp_min = min(arr)

    if resp_max == 0:
        # print('zero_resp')
        tag = 0
    elif resp_min < 0:
        tag = -1
        print('neg_resp')
    else:
        tag = 1
    if tag==0:
        return tag,0
    else:
        d = resp_max - resp_min
        if d == 0:
            print('max==min=True')
            return tag,arr/arr
        else:
            t = (arr-resp_min)/d
            return tag,t

def normalize_all(df: pd.DataFrame, dim: int = 0, drop_neg: bool = False) -> pd.DataFrame:

    re_df_temp = pd.DataFrame(dtype='float64', index=df.index)
    zero_resp = 0
    ind = df.index
    for unit in df.columns:
        arr = df.loc[ind, unit]
        tag, arr = nor_array(arr)
        if tag==1:
            re_df_temp.loc[ind, unit] = arr
        elif tag == -1 :
            if not drop_neg:
                re_df_temp.loc[ind, unit] = arr
        else:
            zero_resp += 1
    print(zero_resp)
    return re_df_temp
def update_pn_dict(pn_dict,new_units):
    new_pn_dict = {}
    for k,li in pn_dict.items():
        t = [x for x in li if x in new_units]
        new_pn_dict[k] = t
    return new_pn_dict
def normalize_in_group(df, dim=0,units=None,groups=None):
    # discard since it become useless
    if dim:
        re_df = pd.DataFrame(dtype='float64')
        pass
    else:#along y direction
        re_df = pd.DataFrame(dtype='float64',index=df.index)
        re_df_temp= pd.DataFrame(dtype='float64',index=df.index)
        if groups is None:
            groups = ['g0']
            g_dict = {}
            g_dict['g0'] = df.index.to_list()
        else:
            g_dict = group_dict(groups, df.index.to_list())
        if units is None:
            units = list(df.columns)
        zero_resp =0
        for unit in units:
            is_nan = 0
            for group_name in groups:
                group_ind = g_dict[group_name]
                arr = df.loc[group_ind,unit]
                tag,arr = nor_array(arr)
                if tag:
                    re_df_temp.loc[group_ind,unit]=arr
                else:
                    is_nan = True
            if not is_nan:
                re_df[unit] = re_df_temp[unit]
            else:
                zero_resp +=1
        print(zero_resp)
    return re_df


def init_in_group_factors(df, ind_in_group_start=None, ind_in_group_end=None):
    index = list(df.index)
    ig_dict = {}
    if ind_in_group_start is None:
        ind_in_group_start = 0
    if ind_in_group_end is None:
        ind_in_group_end = len(index[0])

    in_groups = np.unique([x[ind_in_group_start:ind_in_group_end] for x in df.index])
    for ig in in_groups:
        ig_dict[ig] = [x for x in df.index if x[ind_in_group_start:ind_in_group_end] == ig]
    return ig_dict


def plot_ig_across_group(df, ind_in_group_start=-2,save_name =None):
    ig_dict = init_in_group_factors(df, ind_in_group_start=ind_in_group_start)
    ig_fac_name = list(ig_dict.keys())

    for ig in ig_fac_name:
        ig_fac = ig_dict[ig]
        ig_df = df.loc[ig_fac,:]
        plot_img_resp_across_group(ig_df, ig_name=ig,save_name=save_name)

def plot_img_resp_across_group(df, ig_name, x_label=None,save_name =None):
    inds = list(df.index)
    if x_label is None:
        x_label = [int(x) for x in df.columns]
    plt.figure()
    plt.title(ig_name)
    for index in inds:
        y_value = df.loc[index, :]
        plt.plot(x_label, y_value, label=index)
    plt.legend()
    if save_name is not None:
        sa = os.path.join(save_name,ig_name+'.png')
        plt.savefig(sa)
    else:
        plt.show()
    plt.close()

def plot_img_resp(df, x_label=None, inds=None):
    if inds is None:
        inds = list(df.index)
    if x_label is None:
        x_label = [int(x) for x in df.columns]
    for index in inds:
        plt.figure()
        plt.title(index)
        y_value = df.loc[index, :]
        plt.plot(x_label, y_value)
