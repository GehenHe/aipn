import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import help_api
import datetime as dt
# from torch.utils.data import dataset,dataloader
from torch.utils.data import Dataset,DataLoader
import args
import train_func
import os
from compare_task_dataset import dataset_for_comparison
class classifier(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(classifier,self).__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(in_features=input_dim,out_features=512,bias=True),
            nn.Dropout(0.5),
            # nn.ReLU(),
            nn.Hardtanh(min_val=-1,max_val=1,inplace=False),
            nn.Linear(in_features=512, out_features=128, bias=True),
            # nn.ReLU(),
            nn.Linear(128,output_dim),
            nn.Hardtanh(min_val=0, max_val=2, inplace=False),
            nn.Softmax(dim=-1)
        )
    def forward(self,x):
        x = self.layers(x)
        return x

if __name__ == '__main__':

    df_path = '/data/home/mlzhang/PycharmProjects/cognitive_exp_temp/resp_output/same_pos_acg/pretrained_vgg11/0.1'
    task_name = 'task_compare'
    model_name = 'pretrain_vgg'
    save_path = help_api.make_dir(os.getcwd(),task_name)
    save_path = help_api.make_dir(save_path,model_name)
    tr_data_id = []
    te_data_id = []
    task_df = pd.read_csv(os.path.join(df_path,'task_df.csv'), header=0, index_col=0)
    for i in range(16):
        ids = task_df.index
        tr_data_id.extend(ids[i*50:i*50+40])
        te_data_id.extend(ids[i*50+40:i*50+50])
    tr_df = task_df.loc[tr_data_id,:]
    te_df = task_df.loc[te_data_id,:]
    tr_data_for_l = dataset_for_comparison(tr_df,repeat_num=40)
    te_data_for_l = dataset_for_comparison(te_df,repeat_num=10)
    bs = 40
    train_data = torch.utils.data.DataLoader(tr_data_for_l,batch_size=bs,shuffle=True)
    test_data = DataLoader(te_data_for_l,batch_size=bs,shuffle=True)

    # model = classifier(8962*2,3)
    model = classifier(764*2,2)
    model.criterion = torch.nn.CrossEntropyLoss()
    model.optimizer = torch.optim.SGD(model.parameters(), lr=args.l_rate)
    model.scheduler = torch.optim.lr_scheduler.StepLR(model.optimizer, step_size=args.lr_update_step, gamma=args.lr_decay)
    model.train()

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
    te_ac_zero = train_func.validate(model, test_data)
    print(te_ac_zero, 'test_accuracy')

    for num_epoch in range(1,1+args.epoches):
        print('epoch:', str(num_epoch), '----------------------')
        model, loss,tr_acc = train_func.train_model(train_data=train_data, epoch=num_epoch, model=model, model_tag=1)
        loss_list.append(loss)
        tr_acc_list.append(tr_acc)
        print('loss',loss)
        help_api.draw_multiple_line(y_list=[loss_list],name=['loss'],stroe_path=os.path.join(save_path,'loss'+'.png'))
        t_ep = dt.datetime.now()
        print('epoch' + str(num_epoch) + 'consume time:')
        print(t_ep - t_start)
        if num_epoch > 1:
            tm = max(te_acc_list)
        te_ac = train_func.validate(model, test_data)
        te_acc_list.append(te_ac)
        print(te_ac,'test_accuracy')
        if te_ac >= 0.4:
            if num_epoch > 1:
                ta = int(te_ac * 100)
                model_path = os.path.join(save_path, str(ta))
                if not os.path.exists(model_path):
                    os.mkdir(model_path)
                    to_store.append(ta)
                    torch.save(model.state_dict(), model_path + '/' + str(ta) + '.pkl')
                else:
                    pass
        if num_epoch%10==0:
            help_api.draw_multiple_line([te_acc_list,tr_acc_list], ['te_acc','tr_acc',], stroe_path=os.path.join(save_path, 'final_accuracy.png'))
    ma = max(loss_list)
    lol = [x/ma for x in loss_list]
    help_api.draw_multiple_line([te_acc_list,tr_acc_list,lol], ['te_acc','tr_acc','normalised_loss'], stroe_path=os.path.join(save_path, 'final_accuracy.png'))

    help_api.draw_multiple_line([x-te_ac_zero for x in te_acc_list], [ 'test'],stroe_path=os.path.join(save_path,'final_acc-baseline.png'))


