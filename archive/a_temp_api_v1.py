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

def read_img_to_tensor(path):
    img = cv2.imread(path)
    tensor = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
    tensor = tensor.reshape((1, 3, 224, 224))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor
def get_layer(model,x,num):
    model.eval()
    for i in range(num):
        x = model.features[i](x)
#     x=x.view(x.size(0), -1)[0].cpu().detach().numpy()
#     print(x.shape)
    return x
def get_dir_response_select_layer(model,data_path,set_lay_want,groups=None,factors=None):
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
                if int(temp_item)%2==0 or temp_item=='01':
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

def group_trials(df1, df2, fix_list, ):
    # fix_list[0] the test index( group_name + factor name)
    # fix_list[1] the ref index( group_name + factor name)
    x_len_1 = len(fix_list[0])
    x_len_2 = len(fix_list[1])
    group_1 = [x for x in df1.index if x[:x_len_1] == fix_list[0]]
    group_2 = [x for x in df2.index if x[:x_len_2] == fix_list[1]]
    comp_data = make_trail_all(df1, df2, group_1, group_2)
    # make_trial one-vs-one make_trail_all all_vs_all
    return comp_data


def sigmoid(x, a, b, c, d):
    return (d + b / (1 + np.exp(-c * (x - a))))


def plot_s_curve_final_edition(compare_model, task_change, task_reference, bound,factors=None, reference_head='tp0', reference_num=None,
                 groups_head=None, save_path=None):
    # for model , if A > B THEN return prediction 1.
    # here we ask model if tp > reference or not, and return it choice porprotion
    # the input bound should be symmetry about an odd pn.
    # groups_head the topo-group you want to compare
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
            comp_data = group_trials(task_change, task_reference, [head + fg2, reference])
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
def make_df_from_pse_lists(pse_lists,columns=None):
    # columns is the exp name of each pse_list
    if columns is None:
        columns = ['exp'+str(x) for x in range(len(pse_lists))]
    df = pd.DataFrame(index=[x[0] for x in pse_lists[0]])
    for  it in range(len(pse_lists)):
        kd = {x[0]:x[1] for x in pse_lists[it]}
        df[columns[it]] = pd.Series(kd)
    return df