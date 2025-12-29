import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import datetime as dt
# from torch.utils.data import dataset,dataloader
from torch.utils.data import Dataset,DataLoader
import args
import train_func
import os
class tsk_data(Dataset):
    def __init__(self):
        task_df = pd.read_csv('task_df.csv', header=0, index_col=0)
        self.x_data = torch.from_numpy(task_df.values).float()
        id = task_df.index
        id = [x[3:5] for x in id]
        names,labels = np.unique(id,return_inverse=True)
        self.y_data = torch.tensor(labels,dtype=torch.float32)
        self.len=self.x_data.shape[0]
    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len

class classifier(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(classifier,self).__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(in_features=input_dim,out_features=512,bias=True),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=128, bias=True),
            nn.ReLU(),
            nn.Linear(128,output_dim),
            nn.Softmax(dim=-1)
        )
    def forward(self,x):
        x = self.layers(x)
        return x
import help_api
task_name = 'task_classify'
save_path = help_api.make_dir(os.getcwd(),task_name)
data = tsk_data()
l = len(data)
bs = 50
train_l,test_l = torch.utils.data.random_split(data,[int(0.8*l),l-int(0.8*l)])
train_data = torch.utils.data.DataLoader(train_l,batch_size=bs,shuffle=True)
test_data = DataLoader(test_l,batch_size=bs,shuffle=True)


model = classifier(8962,16)
model.criterion = torch.nn.CrossEntropyLoss()
model.optimizer = torch.optim.SGD(model.parameters(), lr=args.l_rate)
model.scheduler = torch.optim.lr_scheduler.StepLR(model.optimizer, step_size=args.lr_update_step, gamma=args.lr_decay)
model.train()

t_start = dt.datetime.now()
print(t_start)
val_acc_list = []
te_acc_list = []
to_store = []
tm = -1
loss_list = []

# training with new arg

for num_epoch in range(1,1+args.epoches):
    print('epoch:', str(num_epoch), '----------------------')
    model, loss = train_func.train_model(train_data=train_data, epoch=num_epoch, model=model, model_tag=1)
    loss_list.append(loss)
    print('loss',loss)
    help_api.draw_multiple_line(y_list=[loss_list],name=['loss'],stroe_path=os.path.join(save_path,str(num_epoch)+'.png'))
    t_ep = dt.datetime.now()
    print('epoch' + str(num_epoch) + 'consume time:')
    print(t_ep - t_start)
    if num_epoch > 1:
        tm = max(te_acc_list)
    te_ac = train_func.validate(model, test_data)
    te_acc_list.append(te_ac)
    print(te_ac,'test_accuracy')
    if te_ac >= 0.4:
        if num_epoch > 2:
            ta = int(te_ac * 100)
            model_path = os.path.join(save_path, str(ta))
            if not os.path.exists(model_path):
                os.mkdir(model_path)
                to_store.append(ta)
                torch.save(model.state_dict(), model_path + '/' + str(ta) + '.pkl')
            else:
                pass


help_api.draw_multiple_line([ te_acc_list], [ 'test'],stroe_path=os.path.join(args.figure_path,'accuracy.png'))