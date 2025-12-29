'''
api for compare task
'''
# _*_ coding:utf-8 _*_
import cv2
import torch
import matplotlib.pyplot as plt
import pandas as pd
import datetime as dt
import pingouin as pg
import os
from scipy.stats import pearsonr as psr
from scipy.optimize import curve_fit
import numpy as np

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
    max_num = min(len(index1), len(index2))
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
    group_1 = [x for x in df1.index if x[2:5] == fix_list[0]]
    group_2 = [x for x in df2.index if x[2:5] == fix_list[1]]
    comp_data = make_trail_all(df1, df2, group_1, group_2)
    return comp_data


def sigmoid(x, a, b, c, d):
    return (d + b / (1 + np.exp(-c * (x - a))))


def plot_s_curve(compare_model, task_change, task_reference, bound, reference_head='0', reference_num=None,
                 groups_head=None, save_path=None):
    # for model , if A > B THEN return prediction 1.
    # here we ask model if tp > reference or not, and return it choice porprotion
    # the input bound should be symmetry about an odd pn.
    # groups_head the topo-group you want to compare
    bound_va = [0, 1.1]
    bounds = ([bound[0], bound_va[0], 0.5, 0.0], [bound[1], bound_va[1], 2, 0.5])
    g2 = [str(i).zfill(2) for i in range(bound[0], bound[1] + 1, 2)]

    if bound[0]<12:
        k = int(bound[0] / 2) + 1  # int fetch the integer part of number, but k is the upper limitation of range
    else:
        k = 7

    mid = int((bound[0] + bound[1]) / 2)
    line_list = []
    zhou = []
    if reference_num is None:
        # turns out to be tp0 or cd0 but you can change with reference_head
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
        plt.plot(x, y_pre, label=head + 'lines')
        zhou.append((head + 'lines', p1[0]))
    #     plt.plot(t,aline,label=head)
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()
    for z in zhou:
        print(z)
    return (zhou)