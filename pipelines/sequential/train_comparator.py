import torch
import torch.nn as nn
from pytorchtools import EarlyStopping
import pandas as pd
import help_api
import datetime as dt
from torch.utils.data import Dataset
import train_func
import os
import help_analysis_api as ha_api
from comparison_dataset_lowf_exclude import dataset_for_comparison_exlowf_ie
import numpy as np
import pickle
from torch.autograd import Variable

# 导入配置系统
try:
    from utils.path_manager import get_path_manager
    from config import get_config
    USE_CONFIG_SYSTEM = True
except ImportError:
    # 向后兼容：如果配置系统不可用
    USE_CONFIG_SYSTEM = False


class arg(object):
    def __init__(self):
        self.tr_batch_size = 8192
        self.te_batch_size = 8192
        self.workers = 16
        self.l_rate = 0.01
        self.lr_update_step = 15
        self.lr_decay = 0.1
        self.init_epoch = 30
def train_num_comparator(exp_name,use_acc_models=None,auto_continue=True,auto_pre_trained=True,use_cuda_set=True,
                         dir_pre='./'):
    process_models = []

    args = arg()
    use_img_num = 50
    first_hidden_num = 64
    second_hidden_num = 16
    para_names = '2022_AP_'+str(use_img_num)+'img_'+str(first_hidden_num)+'x'+str(second_hidden_num)+'_units'
    auto_transfer=True    # allow other worker to taken its jobs
    print(exp_name)
    fsp = os.path.join(dir_pre,'resp_output/'+exp_name)
    if use_acc_models is None:
        use_acc_models = os.listdir(fsp)
    else:
        use_acc_models = use_acc_models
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
    comp_val = {}
    ## comp 64 == 2022_ip_100img_64x64_units 72 -7174- 717 7167 7168
    ## comp scrip 0 process 2022_ip_150img_64x16_units
    for model_name in use_acc_models:
        print('--------------------processing',model_name,'---------------------------------------------------------------')
        feature_path = os.path.join(fsp,model_name)
        df_path = os.path.join(feature_path, '50img_df.csv')
        print(df_path)
        if not os.path.exists(df_path):
            print('last step has not finished yet, wait',feature_path)
            continue
        model_save_path = os.path.join(feature_path,para_names)
        if os.path.exists(model_save_path):
            if not auto_continue:
                continue # model had been run, jump this model name
        else:
            model_save_path = help_api.make_dir(feature_path, para_names)
        process_models.append(model_name)
        save_path_for_transfer = os.path.join(model_save_path,'results_for_transfer.pkl')


        # used_50img
        # df_path = os.path.join(feature_path,'199df.csv')

        rep_all = pd.read_csv(df_path, index_col=0, header=0)
        pn_units = list(rep_all.columns)

        tr_id = [i for i in range(40)]
        te_id = [ i for i in range(40,50)]
        # c = [i for i in range(40)]
        # t = [ i for i in range(40,50)]
        # tr_id = []
        # te_id = []
        # if use_img_num == 150:
        #     tr_id.extend([50+x for x in c])
        #     tr_id.extend([100+x for x in c])
        #     tr_id.extend([150+x for x in c])
        #     te_id.extend([50+x for x in t])
        #     te_id.extend([100+x for x in t])
        #     te_id.extend([150+x for x in t])
        # elif use_img_num == 100:
        #     tr_id.extend([100+x for x in c])
        #     tr_id.extend([150+x for x in c])
        #     te_id.extend([100+x for x in t])
        #     te_id.extend([150+x for x in t])
        # else:
        #     tr_id.extend([100+x for x in c])
        #     te_id.extend([100+x for x in t])
        inds = rep_all.index
        tr_s1 = get_img_id_df(tr_id, inds)
        te_s1 = get_img_id_df(te_id, inds)
        s1tr_df = rep_all.loc[tr_s1, :]
        s1te_df = rep_all.loc[te_s1, :]
        print('sample train img length:',s1tr_df.shape)
        print('sample test img length:',s1te_df.shape)
        ## data
        tr_fl = dataset_for_comparison_exlowf_ie(s1tr_df, if_pos=(3, 5), compare_window=5)
        train_data = torch.utils.data.DataLoader(tr_fl, batch_size=args.tr_batch_size, shuffle=True, pin_memory=True, num_workers=16)
        val_fl = dataset_for_comparison_exlowf_ie(s1te_df, if_pos=(3, 5), compare_window=5)
        validate_data = torch.utils.data.DataLoader(val_fl, batch_size=args.te_batch_size, shuffle=False, pin_memory=True, num_workers=16)
        input_dimension = len(pn_units) * 2
        model_cp = classifier(input_dimension,output_dim=2)
        use_trained = False
        if os.path.exists(save_path_for_transfer):
            if auto_pre_trained:
                use_trained = True
        if use_trained:
            print('---------------use trained model----------------------')
            epochs = 36
            args.lr_update_step = 8
            args.lr_decay = 0.25
            args.l_rate = 0.008
            model_cp.load_state_dict(torch.load(model_save_path+'/a_best.pkl',map_location='cpu'))
            with open(save_path_for_transfer, 'rb') as f:
                temp = pickle.load(f)
                best_acc = temp['best_acc']
                val_list = temp['val_list']
                lr_list = temp['lr_list']
                avg_train_losses = temp['avg_train_losses']
                avg_valid_losses = temp['avg_valid_losses']
                transfer_count = temp['transfer_count']
                tr_acc_list = temp['tr_acc_list']
                next_start = temp['next_start']
                used_pn_num = temp['used_pn_num']
        else:
            next_start = 0
            epochs = args.init_epoch
            best_acc = 0
            val_list = []
            lr_list = []
            avg_train_losses = []
            avg_valid_losses = []
            tr_acc_list = []
            transfer_count = 0
            used_pn_num = len(pn_units)


        model_cp.criterion = torch.nn.CrossEntropyLoss()
        # model_cp.criterion = torch.nn.BCELoss()
        model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
        # model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), momentum=0.8,lr=args.l_rate,weight_decay=args.lr_decay)
        # model_cp.optimizer = torch.optim.AdamW(model_cp.parameters(), lr=args.l_rate,weight_decay=args.lr_decay)
        model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step,  gamma=args.lr_decay)
        early_stopping = EarlyStopping(patience=5, verbose=True,delta=0.001)

        to_store = []
        tm = -1
        loss_list = []
        auto_decay = False
        if torch.cuda.is_available() and use_cuda_set:
            model_cp.cuda()
            print('using_cuda')

            t_start = dt.datetime.now()
            print(t_start)
            print(len(tr_fl))
            batch_num = len(train_data)
            bs = train_data.batch_size
            print('batch-size:', bs, '  batch-num:', batch_num)


            for num_epoch in range(next_start,next_start+epochs):
                # to track the training loss as the model trains
                train_losses = []
                # to track the validation loss as the model trains
                valid_losses = []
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
                    loss = model_cp.criterion(out, cl)
                    train_losses.append(loss.item())
                    model_cp.optimizer.zero_grad()
                    loss.backward()
                    model_cp.optimizer.step()
                model_cp.scheduler.step()
                tr_acc = round(correct.item() / cell_num, 3)
                tr_acc_list.append(tr_acc)
                averaged_batch_loss = np.average(train_losses)
                print('train_acc:', tr_acc,'averaged_batch_loss', averaged_batch_loss)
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
                        loss = model_cp.criterion(outputs, cl)
                        valid_losses.append(loss.item())
                        _, predicted = torch.max(outputs.data, 1)
                        test_total += cl.size(0)
                        correct += (predicted == cl.data).sum()
                    k = correct.item()
                    accuracy = k / test_total
                    val_list.append(accuracy)
                    print(accuracy, 'validation_accuracy')
                    if accuracy > best_acc:
                        best_acc = accuracy
                        torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'a_best.pkl'))
                # update
                t_ep = dt.datetime.now()
                print('epoch' + str(num_epoch) + 'consume time:')
                print(t_ep - t_start)

                torch.save(model_cp.state_dict(), os.path.join(model_save_path, str(num_epoch) + '_epoch.pkl'))
                lr_list.append(model_cp.scheduler.get_last_lr()[0])

                avg_train_losses.append(averaged_batch_loss)
                avg_valid_losses.append(np.average(valid_losses))
                epoch_len = len(str(epochs))

                print_msg = (f'[{num_epoch:>{epoch_len}}/{next_start+epochs:>{epoch_len}}] ' +
                             f'train_loss: {avg_train_losses[-1]:.5f} ' +
                             f'valid_loss: {avg_valid_losses[-1]:.5f}')

                print(print_msg)
                # clear lists to track next epoch
                print('validation accuracy',val_list)
                # early_stopping needs the validation loss to check if it has decresed,
                # and if it has, it will make a checkpoint of the current model
                # early_stopping(valid_loss, model_cp)
                if early_stopping.early_stop:
                    print("Early stopping",num_epoch)
                    torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'selected'+str(num_epoch) + '.pkl'))
                result = {'transfer_count': transfer_count,
                          'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                          'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                          # use update
                          'next_start': num_epoch + 1,
                          'best_acc': best_acc,
                          'used_pn_num':used_pn_num,
                          }
                with open(save_path_for_transfer, 'wb') as f:
                    pickle.dump(result, f)

                    # break
        else:
            print('use_cpu')

            t_start = dt.datetime.now()
            print(t_start)
            print(len(tr_fl))
            batch_num = len(train_data)
            bs = train_data.batch_size
            print('batch-size:', bs, '  batch-num:', batch_num)

            for num_epoch in range(next_start, next_start + epochs):
                # to track the training loss as the model trains
                train_losses = []
                # to track the validation loss as the model trains
                valid_losses = []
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

                    # cell = cell.cuda()
                    # cl = cl.cuda()
                    cell = Variable(cell)
                    cl = Variable(cl)
                    out = model_cp.forward(cell)
                    _, predicted = torch.max(out.data, 1)
                    cell_num += cl.size(0)
                    correct += (predicted == cl.data).sum()
                    # ou = model.forward(cell)
                    loss = model_cp.criterion(out, cl)
                    train_losses.append(loss.item())
                    model_cp.optimizer.zero_grad()
                    loss.backward()
                    model_cp.optimizer.step()
                model_cp.scheduler.step()
                tr_acc = round(correct.item() / cell_num, 3)
                tr_acc_list.append(tr_acc)
                averaged_batch_loss = np.average(train_losses)
                print('train_acc:', tr_acc, 'averaged_batch_loss', averaged_batch_loss)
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
                        # cell = cell.cuda()
                        # cl = cl.cuda()
                        cell = Variable(cell)
                        cl = Variable(cl)
                        outputs = model_cp.forward(cell)
                        loss = model_cp.criterion(outputs, cl)
                        valid_losses.append(loss.item())
                        _, predicted = torch.max(outputs.data, 1)
                        test_total += cl.size(0)
                        correct += (predicted == cl.data).sum()
                    k = correct.item()
                    accuracy = k / test_total
                    val_list.append(accuracy)
                    print(accuracy, 'validation_accuracy')
                    if accuracy > best_acc:
                        best_acc = accuracy
                        torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'a_best.pkl'))
                # update
                t_ep = dt.datetime.now()
                print('epoch' + str(num_epoch) + 'consume time:')
                print(t_ep - t_start)

                torch.save(model_cp.state_dict(), os.path.join(model_save_path, str(num_epoch) + '_epoch.pkl'))
                lr_list.append(model_cp.scheduler.get_last_lr()[0])

                avg_train_losses.append(averaged_batch_loss)
                avg_valid_losses.append(np.average(valid_losses))
                epoch_len = len(str(epochs))

                print_msg = (f'[{num_epoch:>{epoch_len}}/{next_start + epochs:>{epoch_len}}] ' +
                             f'train_loss: {avg_train_losses[-1]:.5f} ' +
                             f'valid_loss: {avg_valid_losses[-1]:.5f}')

                print(print_msg)
                # clear lists to track next epoch
                print('validation accuracy', val_list)
                # early_stopping needs the validation loss to check if it has decresed,
                # and if it has, it will make a checkpoint of the current model
                # early_stopping(valid_loss, model_cp)
                if early_stopping.early_stop:
                    print("Early stopping", num_epoch)
                    torch.save(model_cp.state_dict(),
                               os.path.join(model_save_path, 'selected' + str(num_epoch) + '.pkl'))
                result = {'transfer_count': transfer_count,
                          'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                          'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                          # use update
                          'next_start': num_epoch + 1,
                          'best_acc': best_acc,
                          'used_pn_num':used_pn_num,
                          }
                with open(save_path_for_transfer, 'wb') as f:
                    pickle.dump(result, f)

                    # break


        ger_test = [ i for i in range(0,50)]
        te_s = get_img_id_df(ger_test, inds)
        te_df = rep_all.loc[te_s, :]
        if not use_trained:
            te_df.to_csv(os.path.join(model_save_path,'ger_test_df.csv'),header=True,index=True)
        ## data
        te_fl = dataset_for_comparison_exlowf_ie(te_df, if_pos=(3, 5), compare_window=5)
        te_data = torch.utils.data.DataLoader(te_fl, batch_size=args.tr_batch_size, shuffle=False, pin_memory=True, num_workers=16)
        te_ac = train_func.validate(model_cp, te_data)
        print('generalised test accuracy:',str(te_ac))

        transfer_count +=1
        result = {'transfer_count': transfer_count,
                  # use append
                  'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                  'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                  # use update
                  'next_start':num_epoch+1,
                   'best_acc': best_acc,
                  'generalised_test_accuracy':str(te_ac),'used_pn_num':used_pn_num,}
        print(result)
        with open(save_path_for_transfer, 'wb') as f:
            pickle.dump(result, f)
        comp_val[model_name] = val_list
    print(comp_val)
    return process_models

# class arg(object):
#     def __init__(self):
#         self.tr_batch_size = 8192
#         self.te_batch_size = 8192
#         self.workers = 16
#         self.l_rate = 0.01
#         self.lr_update_step = 15
#         self.lr_decay = 0.1
#         self.init_epoch = 30
def train_sampled_num_comparator(exp_name,use_acc_models=None,auto_continue=True,auto_pre_trained=True):
    process_models = []

    args = arg()
    use_img_num = 50
    first_hidden_num = 64
    second_hidden_num = 16
    pre_para_names = '2022_SU_'
    sample_unit_num = 512
    auto_transfer=True    # allow other worker to taken its jobs
    print(exp_name)
    fsp = os.path.join(os.getcwd(),'resp_output/'+exp_name)
    if use_acc_models is None:
        use_acc_models = os.listdir(fsp)
    else:
        use_acc_models = use_acc_models
        # use_acc_models = ['stds0.01', 'stds0.02', 'stds0.03', 'stds0.035', 'stds0.04', 'stds0.05', 'stds0.06', 'stds0.08',
        #                   'stds0.1', 'stds0.2', 'stds0.3', 'stds0.4', 'stds0.5', 'stds1'][:2]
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

    comp_val = {}
    ## comp 64 == 2022_ip_100img_64x64_units 72 -7174- 717 7167 7168
    ## comp scrip 0 process 2022_ip_150img_64x16_units
    sampled_ids = [1,2]
    for model_name in use_acc_models:
        print('--------------------processing', model_name,
              '---------------------------------------------------------------')
        feature_path = os.path.join(fsp, model_name)
        df_path = os.path.join(feature_path, '50img_df.csv')
        print(df_path)
        if not os.path.exists(df_path):
            print('last step has not finished yet, wait', feature_path)
            continue
        nasr_50df = pd.read_csv(os.path.join(feature_path, 'nasr_50df.csv'), header=0, index_col=0)
        pn_units = list(nasr_50df.columns)
        m1_df = ha_api.mean_df(df=nasr_50df, dim=1, ind_end=5)
        m1_total = ha_api.mean_df(df=m1_df, dim=1, ind_start=4, ind_end=5)
        pn_dict = ha_api.find_pn(m1_total)
        pn_list = list(pn_dict.keys())
        lastunits = []
        for sampled_id in sampled_ids:
            sampled_units = []
            para_names = pre_para_names+'_U' + str(sample_unit_num)+'_id'+str(sampled_id)
            model_save_path = os.path.join(feature_path,para_names)
            if os.path.exists(model_save_path):
                if not auto_continue:
                    break # model had been run, jump this model name
            else:
                model_save_path = help_api.make_dir(feature_path, para_names)

            process_models.append(model_name)
            save_path_for_transfer = os.path.join(model_save_path,'results_for_transfer.pkl')
            use_trained = False
            if os.path.exists(save_path_for_transfer):
                if auto_pre_trained:
                    use_trained = True
            if use_trained:
                print('---------------use trained model----------------------')
                epochs = 36
                args.lr_update_step = 8
                args.lr_decay = 0.25
                args.l_rate = 0.008
                model_cp.load_state_dict(torch.load(model_save_path+'/a_best.pkl',map_location='cpu'))
                with open(save_path_for_transfer, 'rb') as f:
                    temp = pickle.load(f)
                    best_acc = temp['best_acc']
                    val_list = temp['val_list']
                    lr_list = temp['lr_list']
                    avg_train_losses = temp['avg_train_losses']
                    avg_valid_losses = temp['avg_valid_losses']
                    transfer_count = temp['transfer_count']
                    tr_acc_list = temp['tr_acc_list']
                    next_start = temp['next_start']
                    used_pn_num = temp['used_pn_num']
                    sampled_units = temp['sampled_units']
            else:
                next_start = 0
                epochs = args.init_epoch
                best_acc = 0
                val_list = []
                lr_list = []
                avg_train_losses = []
                avg_valid_losses = []
                tr_acc_list = []
                transfer_count = 0
                used_pn_num = sample_unit_num

            if sampled_units==[]:
                tag = True
                # sub sample units
                while tag:
                    use_num = 512
                    mr_each_pn = use_num / 16
                    finished_pn = []
                    finished_pn_num = []
                    sel_num = 0
                    for pn in pn_list[15:0:-1]:
                        ri = len(pn_dict[pn]) / len(pn_units)
                        pn_sel_num = round(use_num * ri)
                        finished_pn.append(pn)
                        finished_pn_num.append(pn_sel_num)
                    finished_pn.append(pn_list[0])
                    finished_pn_num.append(use_num - sum(finished_pn_num))
                    import random

                    sampled_units = []
                    for i in range(len(finished_pn)):
                        sp = random.sample(pn_dict[finished_pn[i]], finished_pn_num[i])
                        sampled_units.extend(sp)
                    sampled_units.sort()
                    count_repeat = 0
                    for unit in sampled_units:
                        if unit in lastunits:
                            count_repeat += 1
                    if count_repeat < 64:
                        tag = False
                    else:
                        print('sample too many repeat units')

            rep_all = pd.read_csv(df_path, index_col=0, header=0)
            tr_id = [i for i in range(40)]
            te_id = [ i for i in range(40,50)]
            inds = rep_all.index
            tr_s1 = get_img_id_df(tr_id, inds)
            te_s1 = get_img_id_df(te_id, inds)
            s1tr_df = rep_all.loc[tr_s1, sampled_units]
            s1tr_df.to_csv(os.path.join(model_save_path, 'tr_data.csv'), header=True, index=True)
            s1te_df = rep_all.loc[te_s1, sampled_units]
            s1te_df.to_csv(os.path.join(model_save_path, 'te_data.csv'), header=True, index=True)
            print('sample train img length:', s1tr_df.shape)
            print('sample test img length:', s1te_df.shape)


            ## data
            tr_fl = dataset_for_comparison_exlowf_ie(s1tr_df, if_pos=(3, 5), compare_window=5)
            train_data = torch.utils.data.DataLoader(tr_fl, batch_size=args.tr_batch_size, shuffle=True, pin_memory=True, num_workers=16)
            val_fl = dataset_for_comparison_exlowf_ie(s1te_df, if_pos=(3, 5), compare_window=5)
            validate_data = torch.utils.data.DataLoader(val_fl, batch_size=args.te_batch_size, shuffle=False, pin_memory=True, num_workers=16)
            input_dimension = len(sampled_units) * 2
            model_cp = classifier(input_dimension,output_dim=2)

            model_cp.criterion = torch.nn.CrossEntropyLoss()
            # model_cp.criterion = torch.nn.BCELoss()
            model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
            # model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), momentum=0.8,lr=args.l_rate,weight_decay=args.lr_decay)
            # model_cp.optimizer = torch.optim.AdamW(model_cp.parameters(), lr=args.l_rate,weight_decay=args.lr_decay)
            model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step,  gamma=args.lr_decay)
            early_stopping = EarlyStopping(patience=5, verbose=True,delta=0.001)


            if torch.cuda.is_available():
                model_cp.cuda()
                print('using_cuda')

                t_start = dt.datetime.now()
                print(t_start)
                print(len(tr_fl))
                batch_num = len(train_data)
                bs = train_data.batch_size
                print('batch-size:', bs, '  batch-num:', batch_num)


                for num_epoch in range(next_start,next_start+epochs):
                    # to track the training loss as the model trains
                    train_losses = []
                    # to track the validation loss as the model trains
                    valid_losses = []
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
                        loss = model_cp.criterion(out, cl)
                        train_losses.append(loss.item())
                        model_cp.optimizer.zero_grad()
                        loss.backward()
                        model_cp.optimizer.step()
                    model_cp.scheduler.step()
                    tr_acc = round(correct.item() / cell_num, 3)
                    tr_acc_list.append(tr_acc)
                    averaged_batch_loss = np.average(train_losses)
                    print('train_acc:', tr_acc,'averaged_batch_loss', averaged_batch_loss)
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
                            loss = model_cp.criterion(outputs, cl)
                            valid_losses.append(loss.item())
                            _, predicted = torch.max(outputs.data, 1)
                            test_total += cl.size(0)
                            correct += (predicted == cl.data).sum()
                        k = correct.item()
                        accuracy = k / test_total
                        val_list.append(accuracy)
                        print(accuracy, 'validation_accuracy')
                        if accuracy > best_acc:
                            best_acc = accuracy
                            torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'a_best.pkl'))
                    # update
                    t_ep = dt.datetime.now()
                    print('epoch' + str(num_epoch) + 'consume time:')
                    print(t_ep - t_start)

                    torch.save(model_cp.state_dict(), os.path.join(model_save_path, str(num_epoch) + '_epoch.pkl'))
                    lr_list.append(model_cp.scheduler.get_last_lr()[0])

                    avg_train_losses.append(averaged_batch_loss)
                    avg_valid_losses.append(np.average(valid_losses))
                    epoch_len = len(str(epochs))

                    print_msg = (f'[{num_epoch:>{epoch_len}}/{next_start+epochs:>{epoch_len}}] ' +
                                 f'train_loss: {avg_train_losses[-1]:.5f} ' +
                                 f'valid_loss: {avg_valid_losses[-1]:.5f}')

                    print(print_msg)
                    # clear lists to track next epoch
                    print('validation accuracy',val_list)
                    # early_stopping needs the validation loss to check if it has decresed,
                    # and if it has, it will make a checkpoint of the current model
                    # early_stopping(valid_loss, model_cp)
                    if early_stopping.early_stop:
                        print("Early stopping",num_epoch)
                        torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'selected'+str(num_epoch) + '.pkl'))
                    result = {'transfer_count': transfer_count,
                              'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                              'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                              # use update
                              'next_start': num_epoch + 1,
                              'best_acc': best_acc,
                              'used_pn_num':used_pn_num,
                              }
                    with open(save_path_for_transfer, 'wb') as f:
                        pickle.dump(result, f)

                        # break
            else:
                print('use_cpu')
                t_start = dt.datetime.now()
                print(t_start)
                print(len(tr_fl))
                batch_num = len(train_data)
                bs = train_data.batch_size
                print('batch-size:', bs, '  batch-num:', batch_num)

                for num_epoch in range(next_start, next_start + epochs):
                    # to track the training loss as the model trains
                    train_losses = []
                    # to track the validation loss as the model trains
                    valid_losses = []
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

                        cell = Variable(cell)
                        cl = Variable(cl)
                        out = model_cp.forward(cell)
                        _, predicted = torch.max(out.data, 1)
                        cell_num += cl.size(0)
                        correct += (predicted == cl.data).sum()
                        # ou = model.forward(cell)
                        loss = model_cp.criterion(out, cl)
                        train_losses.append(loss.item())
                        model_cp.optimizer.zero_grad()
                        loss.backward()
                        model_cp.optimizer.step()
                    model_cp.scheduler.step()
                    tr_acc = round(correct.item() / cell_num, 3)
                    tr_acc_list.append(tr_acc)
                    averaged_batch_loss = np.average(train_losses)
                    print('train_acc:', tr_acc, 'averaged_batch_loss', averaged_batch_loss)
                    ######################
                    # validate the model #
                    ######################
                    with torch.no_grad():
                        model_cp.eval()  # prep model for evaluation
                        test_total = 0
                        correct = 0
                        for cell, cl in validate_data:
                            cell = Variable(cell)
                            cl = Variable(cl)
                            outputs = model_cp.forward(cell)
                            loss = model_cp.criterion(outputs, cl)
                            valid_losses.append(loss.item())
                            _, predicted = torch.max(outputs.data, 1)
                            test_total += cl.size(0)
                            correct += (predicted == cl.data).sum()
                        k = correct.item()
                        accuracy = k / test_total
                        val_list.append(accuracy)
                        print(accuracy, 'validation_accuracy')
                        if accuracy > best_acc:
                            best_acc = accuracy
                            torch.save(model_cp.state_dict(), os.path.join(model_save_path, 'a_best.pkl'))
                    # update
                    t_ep = dt.datetime.now()
                    print('epoch' + str(num_epoch) + 'consume time:')
                    print(t_ep - t_start)

                    torch.save(model_cp.state_dict(), os.path.join(model_save_path, str(num_epoch) + '_epoch.pkl'))
                    lr_list.append(model_cp.scheduler.get_last_lr()[0])
                    avg_train_losses.append(averaged_batch_loss)
                    avg_valid_losses.append(np.average(valid_losses))
                    epoch_len = len(str(epochs))
                    print_msg = (f'[{num_epoch:>{epoch_len}}/{next_start + epochs:>{epoch_len}}] ' +
                                 f'train_loss: {avg_train_losses[-1]:.5f} ' +
                                 f'valid_loss: {avg_valid_losses[-1]:.5f}')
                    print(print_msg)
                    # clear lists to track next epoch
                    print('validation accuracy', val_list)
                    # early_stopping needs the validation loss to check if it has decresed,
                    # and if it has, it will make a checkpoint of the current model
                    # early_stopping(valid_loss, model_cp)
                    if early_stopping.early_stop:
                        print("Early stopping", num_epoch)
                        torch.save(model_cp.state_dict(),
                                   os.path.join(model_save_path, 'selected' + str(num_epoch) + '.pkl'))
                    result = {'transfer_count': transfer_count,
                              'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                              'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                              # use update
                              'next_start': num_epoch + 1,
                              'best_acc': best_acc,
                              'used_pn_num':used_pn_num,
                              'sampled_units':sampled_units
                              }
                    with open(save_path_for_transfer, 'wb') as f:
                        pickle.dump(result, f)
                        # break
            transfer_count +=1
            result = {'transfer_count': transfer_count,
                      # use append
                      'sampled_units': sampled_units,
                      'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                      'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                      # use update
                      'next_start':num_epoch+1,
                       'best_acc': best_acc,
                      'used_pn_num':used_pn_num,}
            print(result)
            with open(save_path_for_transfer, 'wb') as f:
                pickle.dump(result, f)
            comp_val[model_name] = val_list
    print(comp_val)
    return process_models
if __name__ == '__main__':

    #0,1,2
    exp_names = ['default_init_V'+ str(i).zfill(2) for i in range(1)]
    for exp_name in exp_names:
        # 使用路径管理器获取路径（如果可用）
        # if USE_CONFIG_SYSTEM:
        #     try:
        #         path_mgr = get_path_manager()
        #         resp_output_path = path_mgr.get_output_path('resp_output')
        #         use_acc_models = os.listdir(os.path.join(resp_output_path, exp_name))
        #     except Exception as e:
        #         print(f"警告: 无法从配置获取路径，使用默认方式。错误: {e}")
        #         use_acc_models = os.listdir(dir_pre + '/resp_output/' + exp_name)
        # else:
        #     use_acc_models = os.listdir(dir_pre + '/resp_output/' + exp_name)
        # 原硬编码路径已注释: # use_acc_models = os.listdir('/data3/AI/projects/ming/resp_output'+'/'+exp_name)
        _ = train_num_comparator(exp_name,use_acc_models=None,auto_continue=False,
                                 auto_pre_trained=True,dir_pre='./run_cifar')
        # _ = train_sampled_num_comparator(exp_name, use_acc_models=None, auto_continue=False,
        #                                  auto_pre_trained=True,)