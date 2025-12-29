import torch
import torch.nn as nn
from pytorchtools import EarlyStopping
import pandas as pd
import help_api
import datetime as dt
from torch.utils.data import Dataset
from histry import train_func
import os
from comparison_dataset_lowf_exclude import dataset_for_comparison_exlowf_ie
import numpy as np

# _*_ coding:utf-8 _*_
import help_analysis_api as ha_api
import seaborn as sns
from matplotlib.pyplot import MultipleLocator
import warnings
import torch
import torch.nn as nn
import help_api
import datetime as dt
from torch.utils.data import Dataset, DataLoader
from compare_task_dataset import dataset_for_comparison
import os
import numpy as np
import torchvision.models as models
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import pandas as pd
from model import HCNN
import framework_api
import pickle
import plotting_api as pla
import matplotlib.pyplot as plt
# requirement always,do not change
warnings.filterwarnings("ignore")
import torchvision.models as models
import units_resp_comp_task
import s1_repeat
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import MultiComparison
import seaborn as sns
from statannotations.Annotator import Annotator

np.random.seed(15)

# init data
rep_seed = 3
cd_data_path = '/data3/AI/projects/may/data/exp_f50_rep10/f50_rp_'  + str(rep_seed).zfill(2)
# releated to name
feature_model_name = 'hcnn_init'
exp_name = 'time_oct'
pre = False
model = HCNN(1000)
# model = models.alexnet()
if pre:
    stds = 'pt'
else:
    means = 0
    stds = 0.025
    for ly in model.features:
        if isinstance(ly, nn.Conv2d):
            ly.weight.data.normal_(means, stds)
            ly.weight.requires_grad_(requires_grad=False)
            ly.bias.data.normal_(means, stds)
            ly.bias.requires_grad_(requires_grad=False)
# feature_model = models.vgg19_bn()
# feature_model.load_state_dict(torch.load('/data3/AI/projects/oct/feature_models/vgg19bn25.pkl'))
# set_layer_want = 52
# model = feature_model
p_value_for_anova = 0.01
set_layer_want = 29
feature_model_name = feature_model_name + str(stds)[-2:]
model_name =  feature_model_name+ '_' + 'ly' + str(set_layer_want) + '_' + 'r' + str(rep_seed).zfill(2)
print(model_name)
# remember to modify the model_name in last step and to modify the get_resp according to the model we select.
torch.save(model.state_dict(), os.path.join('feature_models/',feature_model_name+'.pkl'))
model.cuda()
model.eval()

# path
current_path = os.getcwd()
data_path = os.path.join(current_path, 'data')
# task one conditions data
exp_output_path = help_api.make_dir(current_path, 'resp_output')
exp_output_path = help_api.make_dir(exp_output_path, exp_name)
script_output_path = help_api.make_dir(exp_output_path, model_name)
arnd_path = help_api.make_dir(script_output_path, 'arnd_figs')
script_output_path

# resp of stage one
nasr_factors = [1]
nasr_factors.extend([i for i in range(2, 31, 2)])
groups_cd = ['cd0', 'cd1', 'cd2']

cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path,
                                                      set_layer_want=set_layer_want,
                                                      factors=nasr_factors, groups=groups_cd)

mul_anova = s1_repeat.stage_one_anova(cd_resp,p_value_for_anova,mul_p=False)
pn_units = mul_anova
nasr_50df = cd_resp[pn_units]
nasr_50df.to_csv(os.path.join(script_output_path,'nasr_50df.csv'), header=True,index=True)

all_path = '/data3/AI/projects/oct/data/rep200f'
all_resp = framework_api.get_dir_response_select_layer_select_units(model=model, data_path=all_path,
                                                      set_layer_want=set_layer_want,
                                                      select_units=pn_units, groups=groups_cd)
all_resp.to_csv(os.path.join(script_output_path,'199df.csv'), header=True,index=True)


#-------------------training----------------


class arg(object):
    def __init__(self):
        self.tr_batch_size = 4096
        # self.batch_size = 3600
        self.te_batch_size = 4096
        self.workers = 16
        self.epoches = 60
        self.l_rate = 0.001
        self.lr_update_step = 10
        self.lr_decay = 0.5


args = arg()
tr_batch_size = args.tr_batch_size


class classifier(nn.Module):
    def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
        super(classifier, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=64, bias=True),
            nn.Dropout(drop_out_rate),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=16, bias=True),
            nn.ReLU(),
            nn.Linear(16, output_dim),
            nn.Softmax(dim=-1)
        )
    def forward(self, x):
        x = self.layers(x)
        return x
# feature_path = '/data3/AI/projects/oct/resp_output/time_oct/vgg19bn25_ly52_r03'
feature_path = script_output_path
model_save_path = help_api.make_dir(feature_path,'interpretation')
df_path = os.path.join(feature_path,'199df.csv')
rep_all = pd.read_csv(df_path, index_col=0, header=0)
pn_units = list(rep_all.columns)


def get_img_id_df(imgs, inds):
    subs = []
    for i in inds:
        img = int(i[-3:])
        if img in imgs:
            subs.append(i)
    return subs


c = [i for i in range(40)]
t = [ i for i in range(40,50)]
tr_id = []
te_id = []
tr_id.extend([100+x for x in c])
tr_id.extend([150+x for x in c])
# tr_id.extend([200+x for x in c])
te_id.extend([100+x for x in t])
te_id.extend([150+x for x in t])
# te_id.extend([200+x for x in t])


inds = rep_all.index
# folds_df = []
# third one half old half new
# tu = five_fold[2]
# for tu in five_fold:
np.random.seed(15)
np.random.shuffle(pn_units)
sub_pn_units = pn_units
tr_s1 = get_img_id_df(tr_id, inds)
te_s1 = get_img_id_df(te_id, inds)
s1tr_df = rep_all.loc[tr_s1, sub_pn_units]
s1te_df = rep_all.loc[te_s1, sub_pn_units]
print('sample train img length:',s1tr_df.shape)
print('sample test img length:',s1te_df.shape)
## data
tr_fl = dataset_for_comparison_exlowf_ie(s1tr_df, if_pos=(3, 5), compare_window=5)
train_data = torch.utils.data.DataLoader(tr_fl, batch_size=tr_batch_size, shuffle=True, pin_memory=True, num_workers=16)
val_fl = dataset_for_comparison_exlowf_ie(s1te_df, if_pos=(3, 5), compare_window=5)
validate_data = torch.utils.data.DataLoader(val_fl, batch_size=args.te_batch_size, shuffle=False, pin_memory=False,
                                            num_workers=16)

input_dimension = len(sub_pn_units) * 2

model_cp = classifier(input_dimension, 2)
# model_cp.load_state_dict(torch.load('/data3/AI/projects/oct/resp_output/time_oct/vgg19bn25_ly52_r03/interpretation/60_epoch.pkl'))
model_cp.criterion = torch.nn.CrossEntropyLoss()
model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
# model_cp.optimizer = torch.optim.Adam(model_cp.parameters(), lr=args.l_rate)
model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step,
                                                     gamma=args.lr_decay)
early_stopping = EarlyStopping(patience=5, verbose=True,delta=0.0001)
# model_cp.train()
val_list = []
tr_acc_list = []
to_store = []
tm = -1
loss_list = []
lr_list = []
# fol
torch.manual_seed(999)
auto_decay = False
if torch.cuda.is_available():
    model_cp.cuda()
    print('using_cuda')

    t_start = dt.datetime.now()
    print(t_start)
    print(len(tr_fl))

    batch_num = len(train_data)
    bs = train_data.batch_size
    print('batch-size:', bs, '  batch-num:', batch_num)
    n_epochs = args.epoches

    # to track the training loss as the model trains
    train_losses = []
    # to track the validation loss as the model trains
    valid_losses = []
    # to track the average training loss per epoch as the model trains
    avg_train_losses = []
    # to track the average validation loss per epoch as the model trains
    avg_valid_losses = []
    # model_cp, loss, tr_acc = train_func.train_model(train_data=tr_data, epoch=num_epoch+1, model=model_cp,model_tag=1)
    for num_epoch in range(1, 1 + n_epochs):
        print('epoch:', str(num_epoch), '----------------------')

        cell_num = 0
        correct = 0  # cal the accuracy
        mpt1 = []  # store loss
        c = 0
        k = [i for i in range(0, 100, 2)]
        ###################
        # train the model #
        ###################
        model_cp.train()
        for cell, cl in train_data:
            c += 1
            it = int(c / batch_num * 100)
            if it in k:
                k.remove(it)
                lft = '-' * it
                lrt = ' ' * (100 - it)
                lt = lft + lrt
                print('epoch-execution' + str(it).zfill(2) + '%:' + lt)

            cell = cell.cuda()
            cl = cl.cuda()
            out = model_cp.forward(cell)
            _, predicted = torch.max(out.data, 1)
            cell_num += cl.size(0)
            correct += (predicted == cl.data).sum()
            # ou = model.forward(cell)
            loss = model_cp.criterion(out, cl)
            print_loss = loss.data.item()
            train_losses.append(loss.item())
            print_loss = float(print_loss)
            # print(print_loss)
            mpt1.append(print_loss)
            model_cp.optimizer.zero_grad()
            loss.backward()
            model_cp.optimizer.step()
        model_cp.scheduler.step()
        loss = sum(mpt1)
        tr_acc = round(correct.item() / cell_num, 3)
        print('train_acc:', tr_acc)
        # print(loss)
        # return model, loss, tr_acc
        loss_list.append(loss)
        tr_acc_list.append(tr_acc)
        print('loss', loss)
        ######################
        # validate the model #
        ######################
        model_cp.eval()  # prep model for evaluation

        # val_ac
        test_total = 0
        correct = 0
        # eval_number = 0
        for cell, cl in validate_data:
            cell = cell.cuda()
            cl = cl.cuda()
            outputs = model_cp.forward(cell)
            loss = model_cp.criterion(outputs, cl)
            valid_losses.append(loss.item())
            _, predicted = torch.max(outputs.data, 1)
            test_total += cl.size(0)
            correct += (predicted == cl.data).sum()
            # eval_number += correct.item()
        k = correct.item()
        print("correct_item", correct.item())
        # print("eval_number",eval_number)
        accuracy = k / test_total

        val_list.append(accuracy)
        print(accuracy, 'validation_accuracy')

        # update
        t_ep = dt.datetime.now()
        print('epoch' + str(num_epoch) + 'consume time:')
        print(t_ep - t_start)

        torch.save(model_cp.state_dict(), os.path.join(model_save_path, str(num_epoch) + '_epoch.pkl'))
        lr_list.append(model_cp.scheduler.get_lr()[0])


        train_loss = np.average(train_losses)
        valid_loss = np.average(valid_losses)
        avg_train_losses.append(train_loss)
        avg_valid_losses.append(valid_loss)
        epoch_len = len(str(n_epochs))

        print_msg = (f'[{num_epoch:>{epoch_len}}/{n_epochs:>{epoch_len}}] ' +
                     f'train_loss: {train_loss:.5f} ' +
                     f'valid_loss: {valid_loss:.5f}')

        print(print_msg)
        # clear lists to track next epoch
        print('validation accuracy',val_list)
        train_losses = []
        valid_losses = []
        # early_stopping needs the validation loss to check if it has decresed,
        # and if it has, it will make a checkpoint of the current model
        # early_stopping(valid_loss, model_cp)
        if early_stopping.early_stop:
            print("Early stopping",num_epoch)
            torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'selected'+str(num_epoch) + '.pkl'))
            # break
        # if not auto_decay:
        #     if num_epoch%5==0:
        #         print('tr_acc:',tr_acc_list)
        #         print('val_acc:',val_list)
        #         print('tr_loss:',avg_train_losses)
        #         print('val_loss:',avg_valid_losses)
        #         print('learning_rate',lr_list)
        #         #model_cp.scheduler.get_lr()[0]
        #         refresh = input('to accelerate lr decay? yes or not')
        #         if refresh=='yes':
        #             for i in range(5):
        #                 model_cp.scheduler.step()
        #             print(model_cp.scheduler.get_lr()[0])
        #         if refresh=='auto':
        #             auto_decay=True
        if num_epoch>30:
            # for i in range(5):
            model_cp.scheduler.step()

import pickle

save_dict = {}
save_dict['tr_acc'] = tr_acc_list
save_dict['loss'] = loss_list
save_dict['val_acc'] = val_list
save_dict['lr'] = lr_list
save_dict['tr_loss'] = avg_train_losses
save_dict['vl_loss'] = avg_valid_losses
sp = os.path.join(model_save_path, 'gpu_training.pkl')
with open(sp, 'wb') as f:
    pickle.dump(save_dict, f)

ger_test = [ i for i in range(300,401,5)]
te_s = get_img_id_df(ger_test, inds)
te_df = rep_all.loc[te_s, sub_pn_units]
te_df.to_csv(os.path.join(model_save_path,'ger_test_df.csv'),header=True,index=True)
## data
te_fl = dataset_for_comparison_exlowf_ie(te_df, if_pos=(3, 5), compare_window=5)
te_data = torch.utils.data.DataLoader(te_fl, batch_size=tr_batch_size, shuffle=True, pin_memory=True, num_workers=16)
te_ac = train_func.validate(model_cp, te_data)
print('generalised test accuracy:',str(te_ac))

save_dict['generalised test accuracy'] = te_ac
with open(sp, 'wb') as f:
    pickle.dump(save_dict, f)