# _*_ coding:utf-8 _*_
import help_analysis_api as ha_api
import warnings
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from pytorchtools import EarlyStopping
import help_api
import datetime as dt
from histry import train_func
import os
from comparison_dataset_lowf_exclude import dataset_for_comparison_exlowf_ie
import numpy as np
class arg(object):
    def __init__(self):
        self.tr_batch_size = 4096
        # self.batch_size = 3600
        self.te_batch_size = 4096
        self.workers = 16
        self.epoches = 15
        self.l_rate = 0.008
        self.lr_update_step = 10
        self.lr_decay = 0.5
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


def get_img_id_df(imgs, inds):
    subs = []
    for i in inds:
        img = int(i[-3:])
        if img in imgs:
            subs.append(i)
    return subs





model_name = 'alexnetpt_ly12_r03'
# feature_model = models.alexnet()
# feature_model.load_state_dict(torch.load('/data3/AI/projects/oct/feature_models/alexnetpt.pkl'))
model_result_path = help_api.make_dir('/data3/AI/projects/oct/learning_influence/results',model_name)
script_output_path = os.path.join('/data3/AI/projects/oct/resp_output/time_oct',model_name)
set_layer_want = 12
nasr_50df = pd.read_csv(os.path.join(script_output_path,'nasr_50df.csv'),header=0,index_col=0)
pn_units = list(nasr_50df.columns)
m1_df = ha_api.mean_df(df=nasr_50df, dim=1, ind_end=5)
m1_total = ha_api.mean_df(df=m1_df, dim=1, ind_start=4, ind_end=5)
pn_dict = ha_api.find_pn(m1_total)
pn_list = list(pn_dict.keys())
# subsample a certain number of pn-units
x_list = [int(x) for x in pn_list]
pn_num_list = [len(pn_dict[i]) for i in pn_list]
plt.bar(x_list, pn_num_list)
plt.title('quantity distribution of pn-units')
plt.show()

torch.random.manual_seed(15)
np.random.seed(15)
# load data
if True:
    rep_all = pd.read_csv(os.path.join(script_output_path, '199df.csv'), index_col=0, header=0)
    inds = rep_all.index
    c = [i for i in range(40)]
    t = [i for i in range(40, 50)]
    tr_id = []
    te_id = []
    tr_id.extend([100 + x for x in c])
    tr_id.extend([150 + x for x in c])
    # tr_id.extend([200+x for x in c])
    te_id.extend([100 + x for x in t])
    te_id.extend([150 + x for x in t])
    # te_id.extend([200+x for x in t])
    tr_s1 = get_img_id_df(tr_id, inds)
    te_s1 = get_img_id_df(te_id, inds)

sample_accuracy = []
lastunits = []
for sample_trial_id in [1, 2, 3, 4, 5]:
    model_save_path = help_api.make_dir(model_result_path, 'sampleid_' + str(sample_trial_id))

    tag = True
    # sub sample units
    while tag:
        use_num = 256
        mr_each_pn = use_num / 16
        finished_pn = []
        finished_pn_num = []
        sel_num = 0
        for pn in pn_list[15:0:-1]:
            ri = len(pn_dict[pn]) / len(pn_units)
            pn_sel_num = round(256 * ri)
            finished_pn.append(pn)
            finished_pn_num.append(pn_sel_num)
        finished_pn.append(pn_list[0])
        finished_pn_num.append(256 - sum(finished_pn_num))
        import random

        sample_units = []
        for i in range(len(finished_pn)):
            sp = random.sample(pn_dict[finished_pn[i]], finished_pn_num[i])
            sample_units.extend(sp)
        sample_units.sort()
        count_repeat = 0
        for unit in sample_units:
            if unit in lastunits:
                count_repeat += 1
        if count_repeat < 64:
            tag = False
        else:
            print('sample too many repeat units')
    # print(sample_units)
    args = arg()
    tr_batch_size = args.tr_batch_size

    s1tr_df = rep_all.loc[tr_s1, sample_units]
    s1tr_df.to_csv(os.path.join(model_save_path, 'tr_data.csv'), header=True, index=True)
    s1te_df = rep_all.loc[te_s1, sample_units]
    s1te_df.to_csv(os.path.join(model_save_path, 'te_data.csv'), header=True, index=True)
    print('sample train img length:', s1tr_df.shape)
    print('sample test img length:', s1te_df.shape)
    ## data
    tr_fl = dataset_for_comparison_exlowf_ie(s1tr_df, if_pos=(3, 5), compare_window=5)
    train_data = torch.utils.data.DataLoader(tr_fl, batch_size=tr_batch_size, shuffle=True, pin_memory=True,
                                             num_workers=16)
    val_fl = dataset_for_comparison_exlowf_ie(s1te_df, if_pos=(3, 5), compare_window=5)
    validate_data = torch.utils.data.DataLoader(val_fl, batch_size=args.te_batch_size, shuffle=False, pin_memory=True,
                                                num_workers=16)

    input_dimension = len(sample_units) * 2

    model_cp = classifier(input_dimension, 2)
    model_cp.criterion = torch.nn.CrossEntropyLoss()
    # model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
    model_cp.optimizer = torch.optim.Adam(model_cp.parameters(), lr=args.l_rate)
    model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step,
                                                         gamma=args.lr_decay)
    early_stopping = EarlyStopping(patience=5, verbose=True, delta=0.0001)
    # model_cp.train()
    val_list = []
    tr_acc_list = []
    to_store = []
    tm = -1
    loss_list = []
    lr_list = []
    # fol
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
            print('validation accuracy', val_list)
            train_losses = []
            valid_losses = []
            # early_stopping needs the validation loss to check if it has decresed,
            # and if it has, it will make a checkpoint of the current model
            # early_stopping(valid_loss, model_cp)
            if early_stopping.early_stop:
                print("Early stopping", num_epoch)
                torch.save(model_cp.state_dict(), os.path.join(model_save_path,
                                                               'ES_selected' + str(num_epoch) + "_ac_" + str(
                                                                   round(accuracy, 3)) + '.pkl'))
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
            if num_epoch > 30:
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

    ger_test = [i for i in range(50, 100)]
    te_s = get_img_id_df(ger_test, inds)
    te_df = rep_all.loc[te_s, sample_units]
    te_df.to_csv(os.path.join(model_save_path, 'ger_test_df.csv'), header=True, index=True)
    ## data
    te_fl = dataset_for_comparison_exlowf_ie(te_df, if_pos=(3, 5), compare_window=5)
    te_data = torch.utils.data.DataLoader(te_fl, batch_size=tr_batch_size, shuffle=True, pin_memory=True,
                                          num_workers=16)
    te_ac = train_func.validate(model_cp, te_data)
    print('generalised test accuracy:', str(te_ac))

    save_dict['generalised test accuracy'] = te_ac
    with open(sp, 'wb') as f:
        pickle.dump(save_dict, f)
    sample_accuracy.append(te_ac)

print(sample_accuracy)
print(np.mean(sample_accuracy))


