# _*_ coding:utf-8 _*_
'''
@author: Ming
@time: 12.02.2021
@target: ________
      __      __
     &&&     &&&              &&
    && $$   $$ &&            &&
   &&   $$ $$   &&          &&
  &&     $$$     &&        &&
 &&      £¤       &&      &&
&&                 &&    &&&&&&&&&&&&
'''
import help_analysis_api as ha_api
import warnings
import torch
import torch.nn as nn
import help_api
import datetime as dt
from torch.utils.data import Dataset, DataLoader
import train_func
from compare_task_dataset import dataset_for_comparison
import compare_task_api as cpti
import os
import numpy as np
import torchvision.models as models
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import pandas as pd
from model import HCNN
import framework_api
# requirement always,do not change
warnings.filterwarnings("ignore")


def gaussian(x, sigma, a):
    global pn
    return np.exp(-np.square(x - pn) / (2 * np.square(sigma))) * a

def fullflow(stds,model,model_name,set_lay_want,exp_name = 'full_flow_version_0'):
    # what kind of model we want to use?
    # pretrain alexnet,vgg net? or alexnet-vgg net with means,stds init
    # choice one, pretrain
    # stds = 'natural_std'
    model.eval()
    # model.state_dict()
    cd_name = 'conds_version_0'
    # remember to modify the model_name in last step and to modify the get_resp according to the model we select.
    # path
    current_path = os.getcwd()
    data_path = os.path.join(current_path, 'data')
    # task one conditions data
    cd_data_path = os.path.join(data_path, cd_name)
    exp_output_path = help_api.make_dir(current_path, 'resp_output')
    exp_output_path = help_api.make_dir(exp_output_path, exp_name)
    exp_output_path = help_api.make_dir(exp_output_path, model_name)
    sigma_output = help_api.make_dir(exp_output_path, str(stds))
    # resp of stage one
    groups_cd = ['cd0', 'cd1', 'cd2', 'cd3']
    cd_resp = framework_api.get_dir_response_select_layer(model=model, data_path=cd_data_path, set_lay_want=set_lay_want,
                                            groups=groups_cd)
    # cd_resp.to_csv(os.path.join(sigma_output,'stds'+str(stds)+'cd_resp.csv'), header=True, index=True)

    # ANOVA
    bt_group = [x[0:3] for x in cd_resp.index]
    inter_group = [x[3:5] for x in cd_resp.index]
    df_resp = cd_resp.copy()
    df_resp['bt_group'] = bt_group
    df_resp['inter_group'] = inter_group

    twANOVA_select = ha_api.two_way_anova(df_resp, factors=['bt_group', 'inter_group'], p_requirement=0.01)
    twANOVA_select_resp = cd_resp[twANOVA_select]

    m1_df = ha_api.mean_df(df=twANOVA_select_resp, dim=1, ind_end=5)
    m1_total = ha_api.mean_df(df=m1_df, dim=1, ind_start=4, ind_end=5)

    if True:
        pn_dict = ha_api.find_pn(m1_total)
        pn_list = list(pn_dict.keys())
        # plot pn_units distribution
        x_list = [int(x) for x in pn_list]
        pn_num_list = [len(pn_dict[i]) for i in pn_list]
        plt.bar(x_list, pn_num_list)
        plt.savefig(os.path.join(sigma_output, 'stds' + str(stds) + 'pn_dst.png'))
        plt.close()
    m1_total.index = ['tot' + x for x in m1_total.index]
    # pn_m1_norm = ha_api.normalize_all(pn_m1)
    pn_m1, se_error = ha_api.mean_df(df=m1_total, dim=0, return_std=1, pn_dict=pn_dict)  # avg for units have the same pn
    # tuning curve before normalised
    ha_api.plot_with_error_all_cols(pn_m1, se_error, save_path=sigma_output + 'nature_tuning_c_error.png')
    # tuning curve after normalised
    pn_m1 = ha_api.normalize_all(pn_m1)
    fig3_path = help_api.make_dir(sigma_output, 'fig3figs')
    ha_api.plot_with_error(pn_m1, se_error, fig3_path)
    ha_api.plot_with_error_all_cols(pn_m1, se_error, save_path=sigma_output + 'norm_tuning_c_error.png')

    tot = [x for x in pn_m1.index if x[:3] == 'tot']
    pn_tot = pn_m1.loc[tot, :]
    if True:
        plt.figure()
        for col in pn_tot.columns:
            y = pn_tot[col].values
            x = [1]
            x.extend([i for i in range(2, 31, 2)])
            x = np.array(x)
            plt.plot(x, y, label=col)
        plt.savefig(os.path.join(sigma_output, 'tuning_c' + '.png'))
        plt.close()


    sigmas = []
    sim_figs = help_api.make_dir(sigma_output, 'gas_sim')
    for col in pn_tot.columns:
        plt.figure()
        global pn   # set pn as global va, then the sigma can detect it
        pn = int(col)
        y = np.array(pn_tot[col].values.tolist())
        x = [1]
        x.extend([i for i in range(2, 31, 2)])
        x = np.array(x)
        p1, _ = curve_fit(gaussian, xdata=x, ydata=y)
        sigmas.append((pn, p1[0]))
        y_pre = gaussian(x, sigma=p1[0], a=p1[1])
        plt.scatter(x, y, marker='*')
        plt.plot(x, y_pre, c='red')
        plt.savefig(os.path.join(sim_figs, 'stds' + str(stds) + '-' + str(pn) + '.png'))
        plt.close()
        # plt.show()
    plt.figure()
    x_pn = [x[0] for x in sigmas]
    sigma_pn = [x[1] for x in sigmas]
    plt.plot(x_pn, sigma_pn)
    plt.savefig(os.path.join(sigma_output, 'all_sigmas' + '.png'))
    plt.close()
    # plt.show()

    # fig 4 ar
    if True:
        plt.figure()
        for col in pn_tot.columns:
            y = pn_tot[col].values
            x = [1]
            x.extend([i for i in range(2, 31, 2)])
            x = np.array(x)
            x = np.log2(x)
            plt.plot(x, y, label=col)
        plt.savefig(os.path.join(sigma_output, 'log_tuning_c' + '.png'))
        plt.close()
        # plt.show()

    pn_units_list = []
    for it in pn_list:
        pn_units_list.extend(pn_dict[it])
    task_df = cd_resp[pn_units_list]

    # only use cd0 for stage two's training, because other groups useless.
    ind = [x for x in task_df.index if x[:3] == 'cd0']
    task_df = task_df.loc[ind, :]
    task_df.to_csv(os.path.join(sigma_output, 'task_df.csv'), header=True, index=True)

    '''
    -----------------------------# classifier training for comparison task---------
    '''
    class classifier(nn.Module):
        def __init__(self, input_dim, output_dim):
            super(classifier, self).__init__()
            self.layers = nn.Sequential(
                nn.BatchNorm1d(input_dim),
                nn.Linear(in_features=input_dim, out_features=512, bias=True),
                nn.Dropout(0.5),
                # nn.ReLU(),
                nn.Hardtanh(min_val=-1, max_val=1, inplace=False),
                nn.Linear(in_features=512, out_features=128, bias=True),
                # nn.ReLU(),
                nn.Linear(128, output_dim),
                nn.Hardtanh(min_val=0, max_val=2, inplace=False),
                nn.Softmax(dim=-1)
            )

        def forward(self, x):
            x = self.layers(x)
            return x


    task_name = 'task_compare'
    # model_name = 'pretrain_vgg'

    save_path = help_api.make_dir(sigma_output, task_name)
    tr_data_id = []
    te_data_id = []
    for i in range(16):
        ids = task_df.index
        tr_data_id.extend(ids[i * 50:i * 50 + 40])
        te_data_id.extend(ids[i * 50 + 40:i * 50 + 50])
    tr_df = task_df.loc[tr_data_id, :]
    te_df = task_df.loc[te_data_id, :]
    tr_data_for_l = dataset_for_comparison(tr_df, repeat_num=40)
    te_data_for_l = dataset_for_comparison(te_df, repeat_num=10)
    bs = 40
    train_data = torch.utils.data.DataLoader(tr_data_for_l, batch_size=bs, shuffle=True)
    test_data = DataLoader(te_data_for_l, batch_size=bs, shuffle=True)


    class arg(object):
        def __init__(self):
            self.batch_size = 125
            self.workers = 16
            self.epoches = 40
            self.l_rate = 0.01
            self.lr_update_step = 5
            self.lr_decay = 0.2


    args = arg()
    input_dimension = task_df.shape[1]
    # model_cp = classifier(8962*2,3)
    model_cp = classifier(input_dimension * 2, 2)
    model_cp.criterion = torch.nn.CrossEntropyLoss()
    model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
    model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step,
                                                         gamma=args.lr_decay)
    model_cp.train()
    t_start = dt.datetime.now()
    print(t_start)
    val_acc_list = []
    te_acc_list = []
    tr_acc_list = []
    to_store = []
    tm = -1
    loss_list = []
    # training with new arg
    # zero predict
    best_model = None
    te_ac_zero = train_func.validate(model_cp, test_data)
    print(te_ac_zero, 'test_accuracy')
    for num_epoch in range(1, 1 + args.epoches):
        print('epoch:', str(num_epoch), '----------------------')
        model_cp, loss, tr_acc = train_func.train_model(train_data=train_data, epoch=num_epoch, model=model_cp, model_tag=1)
        loss_list.append(loss)
        tr_acc_list.append(tr_acc)
        print('loss', loss)
        help_api.draw_multiple_line(y_list=[loss_list], name=['loss'], stroe_path=os.path.join(save_path, 'loss' + '.png'))
        t_ep = dt.datetime.now()
        print('epoch' + str(num_epoch) + 'consume time:')
        print(t_ep - t_start)
        if num_epoch > 1:
            tm = max(te_acc_list)
        else:
            torch.save(model_cp.state_dict(), save_path + 'temp_classifier' + '.pkl')

        te_ac = train_func.validate(model_cp, test_data)
        te_acc_list.append(te_ac)
        print(te_ac, 'test_accuracy')
        if te_ac >= 0.4:
            if num_epoch > 1:
                ta = int(te_ac * 100)
                model_path = os.path.join(save_path, str(ta))
                if not os.path.exists(model_path):
                    os.mkdir(model_path)
                    to_store.append(ta)
                    torch.save(model_cp.state_dict(), model_path + '/' + str(ta) + '.pkl')
                else:
                    pass
                if te_ac > tm:
                    torch.save(model_cp.state_dict(), save_path + 'temp_classifier' + '.pkl')
        if num_epoch % 10 == 0:
            help_api.draw_multiple_line([te_acc_list, tr_acc_list], ['te_acc', 'tr_acc', ],
                                        stroe_path=os.path.join(save_path, 'final_accuracy.png'))
    ma = max(loss_list)
    lol = [x / ma for x in loss_list]
    help_api.draw_multiple_line([te_acc_list, tr_acc_list, lol], ['te_acc', 'tr_acc', 'normalised_loss'],
                                stroe_path=os.path.join(save_path, 'final_accuracy.png'))

    # help_api.draw_multiple_line([x-te_ac_zero for x in te_acc_list], [ 'test'],stroe_path=os.path.join(save_path,'final_acc-baseline.png'))
    best_model = classifier(input_dimension * 2, 2)
    best_model.load_state_dict(torch.load(save_path + 'temp_classifier' + '.pkl'))

    '''
    -----------------------compare task---------------------------------------
    '''
    stage_two_save = help_api.make_dir(sigma_output, 'stage_two')
    compare_model = best_model
    compare_model.eval()
    temp_un = task_df.columns

    topo_name = 'topo_pairs'
    tp_data_path = os.path.join(data_path, topo_name)
    groups_tp = ['tp0', 'tp1', 'tp2', 'tp3', 'tp4', 'tp5', 'tp6']
    tp_resp = framework_api.get_dir_response_select_layer(model=model, data_path=tp_data_path, set_lay_want=set_lay_want,
                                            groups=groups_tp)
    task_tp = tp_resp[temp_un]

    topo_name = 'topo_pairs_37'
    tp_data_path = os.path.join(data_path, topo_name)
    groups_tp = ['tp0', 'tp1', 'tp2', 'tp3', 'tp4', 'tp5', 'tp6']
    tp_resp = framework_api.get_dir_response_select_layer(model=model, data_path=tp_data_path, set_lay_want=set_lay_want,
                                            groups=groups_tp)
    task_tp_37 = tp_resp[temp_un]

    topo_name = 'topo_pairs_42'
    tp_data_path = os.path.join(data_path, topo_name)
    groups_tp = ['tp0', 'tp1', 'tp2', 'tp3', 'tp4', 'tp5', 'tp6']
    tp_resp = framework_api.get_dir_response_select_layer(model=model, data_path=tp_data_path, set_lay_want=set_lay_want,
                                            groups=groups_tp)
    task_tp_42 = tp_resp[temp_un]

    topo_name = 'topo_lines_dif_pos'
    tp_data_path = os.path.join(data_path, topo_name)
    groups_tp_line = ['tp0', 'tp1', 'tp2', 'tp3', 'tp4']
    tp_resp = framework_api.get_dir_response_select_layer(model=model, data_path=tp_data_path, set_lay_want=set_lay_want,
                                            groups=groups_tp_line)
    task_tp_line = tp_resp[temp_un]

# exam the pn_tuning change, here is the change of line
    tp_group_resp_of_dif_units_path = help_api.make_dir(sigma_output,'tp_resp_of_dif_pn')
    t1 = [task_tp_42, task_tp_37, task_tp, task_tp_line]
    t2 = ['task_tp_42', 'task_tp_37', 'task_tp', 'task_tp_line']
    for ttp in range(4):
        df_ttp = t1[ttp]
        name = t2[ttp]
        tp_mean = ha_api.mean_df(df_ttp, ind_end=5)
        # each numerosity's pn-units avg-resp:
        tp_norm_pn_av, _ = ha_api.mean_df(df=tp_mean, dim=0, pn_dict=pn_dict)
        sp = help_api.make_dir(tp_group_resp_of_dif_units_path,name)
        ha_api.plot_ig_across_group(tp_norm_pn_av,save_name=sp)
# continue compare task

    save_name = os.path.join(stage_two_save, 'template_fig.png')
    cpti.plot_s_curve(compare_model=compare_model, task_change=task_df, task_reference=task_df, bound=[8, 16],
                       groups_head=[0], save_path=save_name)
    pse_list = []
    if True:
        use_bound = [8, 16]
        tag = str(use_bound[0]) + str(use_bound[1])
        # 42
        save_name = os.path.join(stage_two_save, 'paired_dis_42' + tag + '.png')
        pse = framework_api.plot_s_curve(compare_model=compare_model, task_change=task_tp_42, task_reference=task_tp_42,
                                         bound=use_bound,
                                         save_path=save_name)
        pse_list.append(pse)
        # 37
        save_name = os.path.join(stage_two_save, 'paired_dis_37' + tag + '.png')
        pse = framework_api.plot_s_curve(compare_model=compare_model, task_change=task_tp_37, task_reference=task_tp_37,
                                         bound=use_bound,
                                         save_path=save_name)
        pse_list.append(pse)
        # 32
        save_name = os.path.join(stage_two_save, 'paired_dis_32_' + tag + '.png')
        pse = framework_api.plot_s_curve(compare_model=compare_model, task_change=task_tp, task_reference=task_tp,
                                         bound=use_bound,
                                         save_path=save_name)
        pse_list.append(pse)
    if True:
        save_name = os.path.join(stage_two_save, 'dif_pos_line' + tag + '.png')
        cpti.plot_s_curve(compare_model, task_tp_line, task_tp_line, bound=use_bound, groups_head=[0, 1, 2, 3, 4],
                          save_path=save_name)
    if True:
        use_bound = [14, 26]
        tag = str(use_bound[0]) + str(use_bound[1])

        save_name = os.path.join(stage_two_save, 'paired_dis_42' + tag + '.png')
        pse = framework_api.plot_s_curve(compare_model=compare_model, task_change=task_tp_42, task_reference=task_tp_42,
                                         bound=use_bound,
                                         save_path=save_name)
        pse_list.append(pse)

        save_name = os.path.join(stage_two_save, 'paired_dis_37' + tag + '.png')
        pse = framework_api.plot_s_curve(compare_model=compare_model, task_change=task_tp_37, task_reference=task_tp_37,
                                         bound=use_bound,
                                         save_path=save_name)
        pse_list.append(pse)

        save_name = os.path.join(stage_two_save, 'paired_dis_32_' + tag + '.png')
        pse = framework_api.plot_s_curve(compare_model=compare_model, task_change=task_tp, task_reference=task_tp,
                                         bound=use_bound,
                                         save_path=save_name)
        pse_list.append(pse)
    pse_read = pd.read_csv('pse_model.csv',header=0, index_col=0)
    for  it in range(len(pse_list)):
        kd = {x[0]:x[1] for x in pse_list[it]}
        pse_read[model_name+str(it)] = pd.Series(kd)
    pse_read.to_csv('pse_model.csv', header=True, index=True)

    pse_self = pd.DataFrame(index=pse_read.index)
    for  it in range(len(pse_list)):
        kd = {x[0]:x[1] for x in pse_list[it]}
        pse_self[model_name+str(it)] = pd.Series(kd)
    pse_self.to_csv(os.path.join(stage_two_save,'pse_data.csv'),header=True,index=True)

def init_flow(task):
    model_name = task[0]+'_' + task[1]+'_' + task[2]+'_' +task[3]
    set_layer_want = int(task[-1][2:])
    if task[1]=='pre':
        pretrain = True
    else:
        pretrain =False
    if task[0] == 'vgg11':
        model = models.vgg11(pretrained=pretrain)
    elif task[0] == 'vgg13':
        model = models.vgg13(pretrained=pretrain)
    elif task[0] == 'vgg16':
        model = models.vgg16(pretrained=pretrain)
    elif task[0] == 'vgg19':
        model = models.vgg19(pretrained=pretrain)
    elif task[0]=='hcnn':
        model = HCNN()
    elif task[0]=='alex':
        model = models.alexnet(pretrained=pretrain)
    else:
    # elif task[0]=='dense':
        model = models.densenet121(pretrained=True)
    #  init HCNN model
    if pretrain == False:
        means = 0
        stds = int(task[2])
        for ly in model.features:
            if isinstance(ly, nn.Conv2d):
                ly.weight.data.normal_(means, stds)
                ly.weight.requires_grad_(requires_grad=False)
                ly.bias.data.normal_(means, stds)
                ly.bias.requires_grad_(requires_grad=False)
    else:
        stds = 'training_std'
    fullflow(stds=stds,model=model,model_name=model_name,set_lay_want=set_layer_want)

if __name__ == '__main__':
    task = ['vgg' ,'init' ,'0.01' , 'lyx'] # ly + x . for example x : 01,02 ,11,23 .etc
    init_flow(task)