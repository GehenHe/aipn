import torch
import torch.nn as nn
import pandas as pd
import help_api
import datetime as dt
# from torch.utils.data import dataset,dataloader
from torch.utils.data import Dataset, DataLoader
# import args
from histry import train_func
import os
from comparison_dataset_lowf_exclude import dataset_for_comparison_exlowf_ie
import numpy as np
# import help_analysis_api as ha_api
# import matplotlib.pyplot as plt
torch.cuda.set_device(0)
print('using-',torch.cuda.get_device_name(0))
class arg(object):
    def __init__(self):
        self.batch_size = 125
        self.workers = 16
        self.epoches = 50
        self.l_rate = 0.0025
        self.lr_update_step = 10
        self.lr_decay = 0.8

class classifier(nn.Module):
    def __init__(self, input_dim, output_dim,drop_out_rate=0.5):
        super(classifier, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=64, bias=True),
            nn.Dropout(drop_out_rate),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=16, bias=True),
            nn.Linear(16, output_dim),
            nn.ReLU(),
            nn.Softmax(dim=-1))
    def forward(self, x):
        x = self.layers(x)
        return x

model_save_path = help_api.make_dir('/data3/AI/projects/AUG/resp_output/train_fcnc','model_path')
args = arg()
bs = args.batch_size
task_alldf = pd.read_csv(os.path.join('/data3/AI/projects/AUG/feature_df/data_39alexnet12_df.csv'), index_col=0,header=0)
pn_units = []
alex_scripts = '/data3/AI/projects/may/resp_output/final_run'
script_names = ['alex0pt_ly12_r01', 'alex0pt_ly12_r03', 'alex0pt_ly12_r05', 'alex0pt_ly12_r07', 'alex0pt_ly12_r09', ]
model_dict = {}
for ori_script_name in script_names:
    model_dict[ori_script_name] = []
    ori_script_path = os.path.join(alex_scripts,ori_script_name)
    s_nc_data = os.path.join(ori_script_path,'nc_model_data')
    task_df_path = os.path.join(s_nc_data,'task_df.csv')
    task_df = pd.read_csv(task_df_path,index_col=0,header=0)
    se = list(task_df.columns)
    model_dict[ori_script_name].append(se)
    pn_units.extend(se)
pn_units = np.unique(pn_units)
len(pn_units)
pn_units.sort()
cat_df = task_alldf[pn_units]
task_df = cat_df
data_all = dataset_for_comparison_exlowf_ie(task_df, if_pos=(3, 5), compare_window=4)
data_length = len(data_all)
tr_length = int(0.7 * data_length)
te_length = int(data_length - tr_length)
tr_data_for_l, te_data_for_l = torch.utils.data.random_split(dataset=data_all, lengths=[tr_length, te_length])
train_data = torch.utils.data.DataLoader(tr_data_for_l, batch_size=bs, shuffle=True)
test_data = DataLoader(te_data_for_l, batch_size=bs, shuffle=True)
input_dimension = task_df.shape[1]
# model_cp = classifier(8962*2,3)
# drop_out_rate
model_cp = classifier(input_dimension * 2, 2)
model_cp.criterion = torch.nn.CrossEntropyLoss()
model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step, gamma=args.lr_decay)
model_cp.cuda()
model_cp.train()
t_start = dt.datetime.now()
print(t_start)
te_acc_list = []
tr_acc_list = []
to_store = []
tm = -1
loss_list = []
ctrl_epoch = 3
for num_epoch in range(1, ctrl_epoch):
    print('epoch:', str(num_epoch), '----------------------')
    model_cp, loss, tr_acc = train_func.train_model(train_data=train_data, epoch=num_epoch, model=model_cp,
                                                    model_tag=1)
    loss_list.append(loss)
    tr_acc_list.append(tr_acc)
    print('loss', loss)
    help_api.draw_multiple_line(y_list=[loss_list], name=['loss'])
    t_ep = dt.datetime.now()
    print('epoch' + str(num_epoch) + 'consume time:')
    print(t_ep - t_start)
    if num_epoch > 1:
        tm = max(te_acc_list)
    te_ac = train_func.validate(model_cp, test_data)
    te_acc_list.append(te_ac)
    print(te_ac, 'test_accuracy')













