import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
import numpy as np
import plotting_api as pla

class alexnet_with_norm(nn.Module):
    def __init__(self, num_classes=1000, use_pretrain=True,means=None,stds=None):
        super(alexnet_with_norm, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(192),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(384),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
            nn.Softmax(dim=1)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        # x = self.avgpool(x)
        x = x.view(x.shape[0],-1)
        x = self.classifier(x)
        return x

def get_color(cpn):
    r = ['black', 'green', 'blue', 'red']
    if cpn <= 4:
        return r[:cpn]
    elif cpn == 5:
        return ['black', 'green', 'blue', 'yellow', 'red']
    else:
        scalarMap = pla.init_color_map(0, cpn, 'hsv')
        color = scalarMap.to_rgba([i for i in range(cpn)])
        return color

def sigmoid(x, a, b, c, d):
    return (d + b / (1 + np.exp(-c * (x - a))))
def distance(a, b):
    c = 1 - b
    if abs(a - c) < 0.1:
        return True
def guess_s_fit_for_aline(axis_nums, aline, curve_name, log_scale=True, color=None, return_all_paras=False):
    if log_scale:
        x_axis = np.log2(axis_nums)
    else:
        x_axis = np.array((axis_nums))
    cid = 0
    bmin,bmax = None,None
    for i in range(len(aline) - 1):
        if aline[i] <= 0.5 and aline[i + 1] >= 0.5:

            if aline[i] == 0.5:
                bmin = x_axis[i]
                bmax = x_axis[i]+0.0001
            elif aline[i + 1] == 0.5:
                bmin = x_axis[i + 1]-0.0001
                bmax = x_axis[i + 1]
            else:
                bmin = x_axis[i]
                bmax = x_axis[i + 1]
    if bmin is None or bmax is None:
        bmin=min(x_axis)-0.1
        bmax = max(x_axis)+0.5
    b0 = bmin
    b1 = bmax
    x_bound = (min(x_axis) - 0.5, max(x_axis) + 0.5)
    bound_cp = ([b0, 0.99, 0.0001, 0.0], [b1, 1, 100, 0.01])

    p1, _ = curve_fit(sigmoid, xdata=x_axis, ydata=aline, bounds=(bound_cp[0], bound_cp[1]),maxfev = 10000)

    step = (x_bound[1] - x_bound[0]) / 100
    x_fit = [x_bound[0] + i * step for i in range(101)]
    x_fit = np.array(x_fit)
    y_pre = sigmoid(x_fit, p1[0], p1[1], p1[2], p1[3])

    plt.scatter(x_axis, aline, marker='*', color='r')
    if color is None:
        plt.plot(x_fit, y_pre, label=curve_name)
    else:
        plt.plot(x_fit, y_pre, label=curve_name, c=color)
    if log_scale:
        pse = np.exp2(p1[0])
        if return_all_paras:
            return (curve_name, [np.exp2(p1[0]), np.exp2(p1[1]), p1[2], p1[3]])
        return (curve_name, pse)

    else:
        pse = p1[0]
        return (curve_name, pse)
def io_exp_plot(ign_del, io1, exp_groups=None, esti_num=12, cty=True,axis_nums=None, return_ap=False):
    if axis_nums is None:
        axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
    cpn = len(exp_groups)
    #     scalarMap = init_color_map(0-int(cpn/2),int(1.5*cpn)-1,'Set1')
    #     scalarMap = init_color_map(0,cpn-1,'Set1')
    color = pla.get_color(cpn)
    gn = len(exp_groups)
    plt.figure(figsize=(16, 5), dpi=300)
    plt.subplot(121)
    pses = []
    bn = []
    al_paras = []
    for i in range(len(exp_groups)):
        if exp_groups is None:
            curve_name = 'Group' + str(i)
        else:
            curve_name = exp_groups[i]
        bn.append(curve_name)
        aline = io1[i][ign_del]
        pse_ap = guess_s_fit_for_aline(axis_nums, aline, curve_name, log_scale=True,
                                       color=color[i], return_all_paras=True)
        al_paras.append(pse_ap[1])
        pse = (pse_ap[0], pse_ap[1][0])
        pses.append(pse)
    xt = list(axis_nums)
    xt.append(12)
    xt.sort()
    plt.xticks(np.log2(xt), xt)
    stp = np.log2(esti_num)
    plt.plot([stp, stp], [0, 1], linestyle='--', label='actual dot num')
    plt.legend(loc='best')
    plt.subplot(122)
    x = [i for i in range(1, 1 + cpn)]
    y = [round(x[1], 3) for x in pses]
    plt.plot([0, 5], [12, 12], linestyle='--', label='actual dot num')
    plt.bar(x=x, height=y, width=0.5, color=color)
    for xx, yy in zip(x, y):
        plt.text(xx, yy + 0.1, str(yy), ha='center')
    plt.xticks(x, bn)
    #     plt.ylim(5,15)
    xmin = x[0] - 0.5
    xmax = 7 if x[-1] <= 7.5 else x[-1] + 0.5
    plt.xlim(xmin, xmax)
    if cty:
        ymin = int(min(y)) - 2
        ymax = int(max(y)) + 6
        plt.ylim(ymin, ymax)
    #     plt.legend(loc=2)
    #     plt.show()
    if return_ap:
        return y, al_paras
    return y


def change_cp_to_ac(df):
    ndf = pd.DataFrame(index=df.index,columns=df.columns,dtype=np.float)
    acc = 0
    tacc = 0
    for col in df.columns:
        c = int(col)
        for ind in df.index:
            i = int(ind)
            if i>c:
                ac = 1-df.loc[ind,col]
            else:
                ac = df.loc[ind,col]
            ndf.loc[ind,col] = ac
            if i!=c:
                acc+=ac
                tacc+=1
    total_accuracy = acc/tacc
    print('total_accuracy:',total_accuracy)
    return ndf,total_accuracy


def low_visual_cue_exp_plot_ap(ign_del, lvc, exp_groups=None, esti_num=12, axis_nums=None,return_ap=False):
    if axis_nums is None:
        axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
    cpn = len(exp_groups)
    scalarMap = pla.init_color_map(0, cpn - 1, 'autumn')
    plt.figure(figsize=(16, 5), dpi=300)
    plt.subplot(1, 2, 1)
    pses = []
    bn = []
    al_paras = []
    for i in range(len(exp_groups)):
        if exp_groups is None:
            curve_name = 'Group' + str(i)
        else:
            curve_name = exp_groups[i]
        bn.append(curve_name)
        aline = lvc[i][ign_del]
        try:

            pse_ap = guess_s_fit_for_aline(axis_nums, aline, curve_name, log_scale=True,
                                           color=scalarMap.to_rgba(i), return_all_paras=True)
            al_paras.append(pse_ap[1])
            pse = (pse_ap[0], pse_ap[1][0])
        #             pse = ai_bebavior_api.s_fit_for_aline(axis_nums,aline,curve_name,log_scale=True,
        #                                                   color=scalarMap.to_rgba(i))
        except RuntimeError:
            pse = ('pse', 0)
        pses.append(pse)
    xt = list(axis_nums)
    xt.append(12)
    xt.sort()
    plt.xlabel('distance of paired dots')
    plt.xticks(np.log2(xt), xt)
    stp = np.log2(esti_num)
    plt.plot([stp, stp], [0, 1], linestyle='--', label='actual dot num')
    plt.legend()

    plt.subplot(1, 2, 2)
    x = [i for i in range(len(exp_groups))]
    y = [round(x[1], 3) for x in pses]
    plt.plot([0, x[-1]], [12, 12], linestyle='--', label='actual dot num')
    plt.bar(x=x, height=y, width=0.5, color=scalarMap.to_rgba([i for i in range(len(exp_groups))]))
    for xx, yy in zip(x, y):
        plt.text(xx, yy + 0.1, str(yy), ha='center')
    plt.xlabel('distance of paired dots')
    plt.xticks(x, bn)
    plt.ylim(5, 15)
    plt.legend()
    #     plt.show()
    if return_ap:
        return (x, y), al_paras
    return (x, y)