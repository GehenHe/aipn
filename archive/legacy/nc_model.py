import torch
import torch.nn as nn
import help_api
import datetime as dt
# from torch.utils.data import dataset,dataloader
from torch.utils.data import Dataset, DataLoader
# import args
from histry import train_func
import os
from comparison_dataset_lowf_exclude import dataset_for_comparison_exlowf_ie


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
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        x = self.layers(x)
        return x


class arg(object):
    def __init__(self):
        self.batch_size = 125
        self.workers = 16
        self.epoches = 50
        self.l_rate = 0.0025
        self.lr_update_step = 10
        self.lr_decay = 0.8


# load data
def nc_training(save_path,drop_out_rate=0.5 ,task_df=None):
    args = arg()
    # from compare_task_dataset import dataset_for_comparison,dataset_for_comparison_ignore_equal,dataset_for_comparison_random_equal
    model_save_path = help_api.make_dir(save_path, 'model_path')
    if task_df is None:
        task_df = pd.read_csv(os.path.join(save_path, 'task_df.csv'), index_col=0, header=0)
    data_all = dataset_for_comparison_exlowf_ie(task_df, if_pos=(3, 5), compare_window=4)
    data_length = len(data_all)
    tr_length = int(0.7 * data_length)
    te_length = int(data_length - tr_length)
    tr_data_for_l, te_data_for_l = torch.utils.data.random_split(dataset=data_all, lengths=[tr_length, te_length])
    bs = args.batch_size
    train_data = torch.utils.data.DataLoader(tr_data_for_l, batch_size=bs, shuffle=True)
    test_data = DataLoader(te_data_for_l, batch_size=bs, shuffle=True)


    input_dimension = task_df.shape[1]
    # model_cp = classifier(8962*2,3)
    model_cp = classifier(input_dimension * 2, 2,drop_out_rate)
    model_cp.criterion = torch.nn.CrossEntropyLoss()
    model_cp.optimizer = torch.optim.SGD(model_cp.parameters(), lr=args.l_rate)
    model_cp.scheduler = torch.optim.lr_scheduler.StepLR(model_cp.optimizer, step_size=args.lr_update_step,
                                                         gamma=args.lr_decay)
    model_cp.train()

    t_start = dt.datetime.now()
    print(t_start)
    te_acc_list = []
    tr_acc_list = []
    to_store = []
    tm = -1
    loss_list = []
    # training with new arg
    # zero predict
    # te_ac_zero = train_func.validate(model_cp, test_data)
    # print(te_ac_zero, 'test_accuracy')
    for num_epoch in range(1, 1 + args.epoches):
        print('epoch:', str(num_epoch), '----------------------')
        model_cp, loss, tr_acc = train_func.train_model(train_data=train_data, epoch=num_epoch, model=model_cp,
                                                        model_tag=1)
        loss_list.append(loss)
        tr_acc_list.append(tr_acc)
        print('loss', loss)
        help_api.draw_multiple_line(y_list=[loss_list], name=['loss'],
                                    stroe_path=os.path.join(save_path, 'loss' + '.png'))
        t_ep = dt.datetime.now()
        print('epoch' + str(num_epoch) + 'consume time:')
        print(t_ep - t_start)
        if num_epoch > 1:
            tm = max(te_acc_list)
        # else:
        #     torch.save(model_cp.state_dict(), os.path.join(save_path, 'temp_classifier' + '.pkl'))

        te_ac = train_func.validate(model_cp, test_data)
        te_acc_list.append(te_ac)
        print(te_ac, 'test_accuracy')
        if te_ac >= 0.4:
            if num_epoch > 1:
                ta = int(te_ac * 100)
                model_path = os.path.join(model_save_path, str(ta))
                if not os.path.exists(model_path):
                    os.mkdir(model_path)
                    to_store.append(ta)
                    torch.save(model_cp.state_dict(), os.path.join(model_path, str(ta) + '.pkl'))
                else:
                    ta = int(te_ac * 1000)
                    model_path = os.path.join(model_save_path, str(ta))
                    if not os.path.exists(model_path):
                        os.mkdir(model_path)
                        to_store.append(ta)
                        torch.save(model_cp.state_dict(), os.path.join(model_path, str(ta) + '.pkl'))
                if te_ac > tm:
                    torch.save(model_cp.state_dict(), os.path.join(save_path, 'temp_classifier' + '.pkl'))
        if num_epoch % 10 == 0:
            help_api.draw_multiple_line([te_acc_list, tr_acc_list], ['te_acc', 'tr_acc', ],
                                        stroe_path=os.path.join(save_path, 'final_accuracy.png'))

    ma = max(loss_list)
    lol = [x / ma for x in loss_list]
    help_api.jp_draw_multiple_line([te_acc_list, tr_acc_list, lol], ['te_acc', 'tr_acc', 'normalised_loss'],
                                   stroe_path=os.path.join(save_path, 'final_accuracy.png'))
    # help_api.draw_multiple_line([x-te_ac_zero for x in te_acc_list],
    # [ 'test'],stroe_path=os.path.join(save_path,'final_acc-baseline.png'))
    print('max_validata_accuracy:', tm, 'max_train_accuracy:', max(tr_acc_list))
    import pickle
    di_p = os.path.join(save_path, 'exp_training_log' + '.pkl')
    if os.path.exists(di_p):
        with open(di_p, 'rb') as di:
            #         save_list = []
            save_list = pickle.load(di)
    else:
        with open(di_p, mode='a', encoding='utf-8') as di:
            save_list = []
    save_list.append([te_acc_list,tr_acc_list,loss_list])
    with open(di_p, 'wb') as di:
        pickle.dump(save_list, di)


import framework_api
import seaborn as sns
import matplotlib.pyplot as plt


def test_model_cm(model, task_axis, task_exp, axis_factors,axis_group_head, exp_num_list, exp_group_head, gap=2,
                  prefer=1,y_label='ori_data',x_label='new_data',save_name=None,save_path=None):
    # prefer 1

    test_all_m1 = framework_api.confused_matrix_df(model,task_axis= task_axis, task_exp=task_exp, axis_factors=axis_factors,
                                                  axis_group_head= axis_group_head,exp_num_list=exp_num_list,
                                                 exp_group_head=  exp_group_head, gap= gap, prefer=prefer)
    test_all = test_all_m1
    sns.heatmap(data=test_all, cmap=plt.cm.hot)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend()
    plt.savefig(os.path.join( save_path,save_name+'.png'), dpi=300,face_color='white')
    plt.show()
    # sns.heatmap(data=test_all,cmap=sns.light_palette("#2ecc71", as_cmap=True)code)
    # plt.show()



if __name__ =='__main__':
    import pandas as pd
    nc_model_data_path = '/data3/AI/projects/AUG/resp_output/final_run/alex0pt_ly12_r39/nc_model_data'
    # task_df = pd.read_csv(os.path.join(nc_model_data_path, 'task_df.csv'), index_col=0, header=0)
    # task_all.to_csv(os.path.join(nc_model_data_path, 'task_all.csv'), index=True, header=True)
    nc_training(save_path=nc_model_data_path)