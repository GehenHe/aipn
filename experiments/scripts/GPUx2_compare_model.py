import torch
import torch.nn as nn
from pytorchtools import EarlyStopping
import pandas as pd
import help_api
import datetime as dt
from torch.utils.data import Dataset
import train_func
import os
from comparison_dataset_lowf_exclude import dataset_for_comparison_exlowf_ie
import numpy as np
import pickle
torch.cuda.set_device(0)

class arg(object):
    def __init__(self):
        self.tr_batch_size = 8192
        self.te_batch_size = 8192
        self.workers = 16
        self.epoches = 30
        self.l_rate = 0.01
        self.lr_update_step = 10
        self.lr_decay = 0.2

args = arg()

use_img_num = 50
first_hidden_num = 64
second_hidden_num = 16
para_names = '2022_AP_'+str(use_img_num)+'img_'+str(first_hidden_num)+'x'+str(second_hidden_num)+'_units'

model_names = ['acc_55','acc_20']
exp_name = 'alex_init25_100'

fsp = './resp_output/'+exp_name
compare_list_save_path = './temp_result/'+para_names+'.pkl'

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
def get_img_id_df(imgs, inds):
    subs = []
    for i in inds:
        img = int(i[-3:])
        if img in imgs:
            subs.append(i)
    return subs

comp_result = {}

## comp 64 == 2022_ip_100img_64x64_units 72 -7174- 717 7167 7168
## comp scrip 0 process 2022_ip_150img_64x16_units
for model_name in model_names:
    torch.manual_seed(15)
    print('--------------------processing',model_name,'---------------------------------------------------------------')
    feature_path = os.path.join(fsp,model_name)
    model_save_path = help_api.make_dir(feature_path,para_names)
    df_path = os.path.join(feature_path,'199df.csv')
    print(df_path)
    rep_all = pd.read_csv(df_path, index_col=0, header=0)
    pn_units = list(rep_all.columns)

    c = [i for i in range(40)]
    t = [ i for i in range(40,50)]
    tr_id = []
    te_id = []
    if use_img_num == 150:
        tr_id.extend([50+x for x in c])
        tr_id.extend([100+x for x in c])
        tr_id.extend([150+x for x in c])
        te_id.extend([50+x for x in t])
        te_id.extend([100+x for x in t])
        te_id.extend([150+x for x in t])
    elif use_img_num == 100:
        tr_id.extend([100+x for x in c])
        tr_id.extend([150+x for x in c])
        te_id.extend([100+x for x in t])
        te_id.extend([150+x for x in t])
    else:
        tr_id.extend([100+x for x in c])
        te_id.extend([100+x for x in t])

    inds = rep_all.index
    # folds_df = []
    # third one half old half new
    # tu = five_fold[2]
    # for tu in five_fold:
    tr_s1 = get_img_id_df(tr_id, inds)
    te_s1 = get_img_id_df(te_id, inds)
    s1tr_df = rep_all.loc[tr_s1, :]
    s1te_df = rep_all.loc[te_s1, :]
    print('sample train img length:',s1tr_df.shape)
    print('sample test img length:',s1te_df.shape)
    ## data
    args.gpu_id = "0,1"
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    device_ids = range(torch.cuda.device_count())

    tr_fl = dataset_for_comparison_exlowf_ie(s1tr_df, if_pos=(3, 5), compare_window=5)
    train_data = torch.utils.data.DataLoader(tr_fl, batch_size=args.tr_batch_size, shuffle=True, pin_memory=True, num_workers=16)
    val_fl = dataset_for_comparison_exlowf_ie(s1te_df, if_pos=(3, 5), compare_window=5)
    validate_data = torch.utils.data.DataLoader(val_fl, batch_size=args.te_batch_size, shuffle=False, pin_memory=True, num_workers=16)
    input_dimension = len(pn_units) * 2
    model_cp = classifier(input_dimension,output_dim=2)
    model_cp.cuda()
    model_cp = nn.DataParallel(model_cp, device_ids=[0, 1])
    criterion = torch.nn.CrossEntropyLoss().cuda()
    # model_cp.criterion = torch.nn.BCELoss()
    optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
    # model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), momentum=0.8,lr=args.l_rate,weight_decay=args.lr_decay)
    # model_cp.optimizer = torch.optim.AdamW(model_cp.parameters(), lr=args.l_rate,weight_decay=args.lr_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_update_step,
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
    auto_decay = False
    best_acc = 0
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
        for num_epoch in range(args.epoches):
            print('epoch:', str(num_epoch), '----------------------')

            cell_num = 0
            correct = 0  # cal the accuracy
            mpt1 = []  # store loss
            c = 0
            k = [i for i in range(0, 100, 5)]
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
                loss = criterion(out, cl)
                print_loss = loss.data.item()
                train_losses.append(loss.item())
                print_loss = float(print_loss)
                # print(print_loss)
                mpt1.append(print_loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
            loss = sum(mpt1)
            tr_acc = round(correct.item() / cell_num, 3)
            loss_list.append(loss)
            tr_acc_list.append(tr_acc)
            print('train_acc:', tr_acc,'loss', loss)
            ######################
            # validate the model #
            ######################
            with torch.no_grad():
                model_cp.eval()  # prep model for evaluation
                # val_ac
                test_total = 0
                correct = 0
                # eval_number = 0
                for cell, cl in validate_data:
                    cell = cell.cuda()
                    cl = cl.cuda()
                    outputs = model_cp.forward(cell)
                    loss = criterion(outputs, cl)
                    valid_losses.append(loss.item())
                    _, predicted = torch.max(outputs.data, 1)
                    test_total += cl.size(0)
                    correct += (predicted == cl.data).sum()
                    # eval_number += correct.item()
                k = correct.item()
                # print("correct_item", correct.item())
                # print("eval_number",eval_number)
                accuracy = k / test_total
                val_list.append(accuracy)
                print(accuracy, 'validation_accuracy')
                if accuracy > best_acc:
                    torch.save(model_cp.module.state_dict(), os.path.join(model_save_path, 'a_best.pkl'))

            # update
            t_ep = dt.datetime.now()
            print('epoch' + str(num_epoch) + 'consume time:')
            print(t_ep - t_start)

            torch.save(model_cp.module.state_dict(), os.path.join(model_save_path, str(num_epoch) + '_epoch.pkl'))
            lr_list.append(scheduler.get_last_lr()[0])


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
                torch.save(model_cp.module.state_dict(), os.path.join(model_save_path, 'selected'+str(num_epoch) + '.pkl'))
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
            # if num_epoch>30:
            #     # for i in range(5):
            #     model_cp.scheduler.step()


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

    ger_test = [ i for i in range(0,50)]
    te_s = get_img_id_df(ger_test, inds)
    te_df = rep_all.loc[te_s, :]
    te_df.to_csv(os.path.join(model_save_path,'ger_test_df.csv'),header=True,index=True)
    ## data
    te_fl = dataset_for_comparison_exlowf_ie(te_df, if_pos=(3, 5), compare_window=5)
    te_data = torch.utils.data.DataLoader(te_fl, batch_size=args.tr_batch_size, shuffle=False, pin_memory=True, num_workers=16)
    te_ac = train_func.validate(model_cp, te_data)
    print('generalised test accuracy:',str(te_ac))

    save_dict['generalised test accuracy'] = te_ac
    with open(sp, 'wb') as f:
        pickle.dump(save_dict, f)
    comp_result[model_name] = [te_ac,val_list]
print(comp_result)
# comp_save_path = os.path.join(model_save_path,para_names+'.pkl')
with open(compare_list_save_path, 'wb') as f:
    pickle.dump(comp_result, f)
