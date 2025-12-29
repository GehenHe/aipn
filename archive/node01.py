import pickle
import os
import pandas as pd
import nc_model
import torch
import torchvision.models as models
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.font_manager import FontProperties
import math
import torchvision.models as models
import ai_bebavior_api
import framework_api
import multi_process
import help_api
import help_analysis_api as ha_api
import torch.nn as nn
import plotting_api as pla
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
import plotting_api as pla
import cv2
import torch
import torch.nn as nn
import os
from scipy.stats import pearsonr as psr
from scipy.optimize import curve_fit
import math
import framework_api
import ai_bebavior_api
from visualization.train_alex_feature_layer import alexnet_p16
use_img_num = 50
first_hidden_num = 64
second_hidden_num = 16
para_names = '2022_ip_' + str(use_img_num) + 'img_' + str(first_hidden_num) + 'x' + str(second_hidden_num) + '_units'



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
def guess_s_fit_for_aline(axis_nums, aline, curve_name, log_scale=True, color=None, return_all_paras=False):
    if log_scale:
        x_axis = np.log2(axis_nums)
    else:
        x_axis = np.array((axis_nums))
    cid = 0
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
    b0 = bmin
    b1 = bmax
    x_bound = (min(x_axis) - 0.5, max(x_axis) + 0.5)
    bound_cp = ([b0, 0.99, 0.0001, 0.0], [b1, 1, 100, 0.01])

    p1, _ = curve_fit(sigmoid, xdata=x_axis, ydata=aline, bounds=(bound_cp[0], bound_cp[1]))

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


def io_exp_plot(ign_del, io1, exp_groups=None, esti_num=12, cty=True, return_ap=False):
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


class classifier(nn.Module):
    def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
        super(classifier, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=first_hidden_num, bias=True),
            nn.Dropout(drop_out_rate),
            nn.ReLU(),
            nn.Linear(in_features=first_hidden_num, out_features=second_hidden_num, bias=True),
            nn.Dropout(drop_out_rate),
            nn.ReLU(),
            nn.Linear(second_hidden_num, output_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        x = self.layers(x)
        return x

# feature_model = alexnet_p16(out_dim=16)
feature_model = models.alexnet()
feature_model.load_state_dict(torch.load('/data3/AI/projects/oct/feature_models/alexnet25.pkl',
                                 map_location='cpu'))
set_layer_want = 12
mp = '/data3/AI/projects/oct/resp_output/time_oct/alexnet25_ly12_r03/'+para_names

model_dir = mp
ger_path = mp + '/ger_test_df.csv'
if os.path.exists(ger_path):
    ger_df =  pd.read_csv(ger_path,index_col=0,header=0)
pn_units = list(ger_df.columns)
fig_path = help_api.make_dir(model_dir,'simulation_fig')

tr_situation = mp + '/gpu_training.pkl'
with open(tr_situation,'rb') as f:
    tr_si = pickle.load(f)
x = [i for i in range(1,len(tr_si['val_acc'])+1)]
fig = plt.figure()
fig, ax1 = plt.subplots()
l1 = ax1.plot(x,tr_si['val_acc'],label='validation_accuracy',color='r')
ax1.set_ylabel('accuracy', color='r')
ax1.tick_params('y', colors='r')

ax2 = ax1.twinx()
l2 = ax2.plot(x,tr_si['tr_loss'],label='averaged_batch_training_loss',color='g')
l3 = ax2.plot(x,tr_si['vl_loss'],label='averaged_batch_validation_loss',color='b')
ax2.set_ylabel('loss', color='black')
ax2.tick_params('y', colors='black')
lines = l1+l2+l3
# plt.plot([10,10],[0.4,0.9], linestyle='--',color='yellow')
plt.legend(lines,[l.get_label() for l in lines],loc=7,fontsize=12)
# fig.tight_layout()
# plt.savefig('figures/_ac.png',dpi=300)
plt.savefig(os.path.join(fig_path,'performance_ac.eps'),format='eps',dpi=300)

best_model_id = tr_si['val_acc'].index(max(tr_si['val_acc']))
best_model_id += 1

model_ids = [i for i in range(1,31)]
# model_ids = [5,24]
# model_ids = [5,24]
model_list = []
for mid in model_ids:
    model_path = os.path.join(model_dir,str(mid)+'_epoch.pkl')
    compare_model = classifier(len(pn_units) * 2, 2)
    compare_model.load_state_dict(torch.load(model_path,map_location='cpu'))
    compare_model.eval()
    model_list.append(compare_model)
md = model_list[0]
md_name = 'esti_model'
stan_path = '/data3/AI/projects/new_3_31_trial/data/kim_data/'
stan_path = '/data3/AI/projects/experiment_20210123/data/conds_version_0/'
task_df = framework_api.get_dir_response_select_layer_select_units(model=feature_model,data_path=stan_path,
                                                      set_layer_want=set_layer_want,
                                                      select_units=pn_units, groups=['cd0'])

md_result_list = []
for md in model_list:
    cp12 = ai_bebavior_api.dif_ens_vs_ans_balance(compare_model=md,axis_df=task_df,esti_df=task_df,
                     axis_group_head= 'cd0', axis_nums=[6,8,10,12,14,16,20,24],exp_group_head='cd0',esti_nums=[12],
                                                  paired_method=0)
    md_result_list.append(cp12)

scalarMap = pla.init_color_map(0,20,cmap='hot_r')
i = 0
plt.figure(dpi=300,frameon=False)
for cp12 in md_result_list:
    aline = cp12[0][0]
    axis_nums=[6,8,10,12,14,16,20,24]
    ai_bebavior_api.s_fit_for_aline(axis_nums,aline,str(model_ids[i])+'ep',log_scale=True,color=scalarMap.to_rgba(i+3))
    i+=1
plt.legend()
# plt.savefig('figures/vgg_ac_change.png',dpi=300,frameon=False)
# plt.savefig('figures/vgg_ac_change.eps',format='eps',dpi=300,frameon=False)
plt.show()




if os.path.exists(ger_path):
    ger_df = pd.read_csv(ger_path, index_col=0, header=0)
    new_id = ['ger' + x[3:5] + x[2] + x[-2:] for x in ger_df.index]
    ger_df.index = new_id
else:
    print('problems')

md_accuracy = []
for md in model_list:
    ba = ai_bebavior_api.balance_confused_matrix(compare_model=md, axis_df=ger_df, esti_df=ger_df,
                                                 axis_group_head='ger', axis_nums=[i for i in range(1, 31, 1)],
                                                 exp_group_head='ger', esti_nums=[i for i in range(1, 31, 1)])

    import seaborn as sns
    plt.figure(dpi=300,frameon=False)
    ac_map,fra = change_cp_to_ac(ba)
    md_accuracy.append(fra)
    sns.heatmap(data=ac_map, cmap=plt.cm.hot)
    plt.xlabel('axis_set')
    plt.ylabel('esti_set')
    plt.title('accuracy map')
    # plt.legend()
    plt.show()
print(md_accuracy)
# plt.savefig('figures/vgg_ac_map.png',dpi=300)
# plt.savefig('figures/vgg_ac_map.eps',format='eps',dpi=300)


#
# ba = ai_bebavior_api.balance_confused_matrix(compare_model=md,axis_df=task_df,esti_df=task_df,
#                                             axis_group_head='cd0',axis_nums=[i for i in range(1,31,1)],
#                                             exp_group_head='cd0',esti_nums=[i for i in range(1,31,1)])
#
#
# import seaborn as sns
# plt.figure(dpi=300,frameon=False)
# ac_map,fra = change_cp_to_ac(ba)
# sns.heatmap(data=ac_map, cmap=plt.cm.hot)
# plt.xlabel('axis_set')
# plt.ylabel('esti_set')
# plt.title('accuracy map')
# # plt.legend()
# # plt.show()
# # plt.savefig('figures/vgg_ac_map.png',dpi=300)
# # plt.savefig('figures/vgg_ac_map.eps',format='eps',dpi=300)




