import torch
import torch.nn as nn
import torchvision.models
import torch.utils
import pandas as pd
from torchvision import transforms
from torch.autograd import Variable
import os
import help_api

# module one, contact pretrain models
class alexnet_p16(nn.Module):
    def __init__(self,out_dim):
        super(alexnet_p16, self).__init__()
        model = torchvision.models.alexnet(pretrained=True)
        model.load_state_dict(torch.load('/data3/AI/projects/oct/feature_models/alexnetpt.pkl'))
        self.features = model.features
        self.classifier = nn.Sequential(
            nn.Linear(in_features=9216, out_features=1024, bias=True)
            , nn.ReLU()
            , nn.Dropout(p=0.5)
            , nn.Linear(in_features=1024, out_features=1024, bias=True)
            , nn.ReLU()
            , nn.Dropout(p=0.5)
            , nn.Linear(in_features=1024, out_features=out_dim, bias=True)
        )
    def forward(self,x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    # methods fix feature layers,using pn-units
    max_ac = 0
    dp = '/data3/AI/projects/oct/data/numerosity_sets_nasr'
    model_path = help_api.make_dir('/data3/AI/projects/oct/visualization', 'alex_pre_1024_units')

    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.035904627, 0.035904627, 0.035904627), (0.17522791, 0.17522791, 0.17522791))])
    tr_data_fl = torchvision.datasets.ImageFolder('/data3/AI/projects/oct/data/numerosity_sets_nasr_split/tr_data',
                                                  transform=transform)
    te_data_fl = torchvision.datasets.ImageFolder('/data3/AI/projects/oct/data/numerosity_sets_nasr_split/te_data',
                                                  transform=transform)
    print(tr_data_fl.classes)
    print(tr_data_fl.class_to_idx)
    print(te_data_fl.classes)
    print(te_data_fl.class_to_idx)
    tr_data = torch.utils.data.DataLoader(tr_data_fl, batch_size=32, shuffle=True, pin_memory=True, num_workers=16)
    te_data = torch.utils.data.DataLoader(te_data_fl, batch_size=16, shuffle=False, pin_memory=False, num_workers=16)

    est_model = alexnet_p16(out_dim=len(tr_data_fl.classes))
    # est_model.load_state_dict(torch.load('/data3/AI/projects/oct/visualization/alex_pre_4096_units/45.pkl'))
    est_model.criterion = torch.nn.CrossEntropyLoss()
    est_model.optimizer = torch.optim.SGD(est_model.parameters(), lr=0.001)
    # est_model.optimizer = torch.optim.Adam(est_model.parameters(), lr=0.001)
    est_model.scheduler = torch.optim.lr_scheduler.StepLR(est_model.optimizer, step_size=40,
                                                          gamma=0.1)
    est_model.cuda()
    # early_stopping = EarlyStopping(patience=5, verbose=True, delta=0.0001)

    n_epochs = 160
    val_list = []
    tr_acc_list = []
    to_store = []
    tm = -1
    loss_list = []
    lr_list = []

    batch_num = len(tr_data)  # how many batches
    bs = tr_data.batch_size
    print('batch-size:', bs, '  batch-num:', batch_num)
    for num_epoch in range(1, 1 + n_epochs):
        print('epoch:', str(num_epoch), '----------------------')

        cell_num = 0
        correct = 0  # cal the accuracy
        mpt1 = []  # store loss
        c = 0
        k = [i for i in range(0, 100, 2)]
        train_losses = []
        # to track the validation loss as the model trains
        valid_losses = []
        # to track the average training loss per epoch as the model trains
        avg_train_losses = []
        # to track the average validation loss per epoch as the model trains
        avg_valid_losses = []
        # model_cp, loss, tr_acc = train_func.train_model(train_data=tr_data, epoch=num_epoch+1, model=model_cp,model_tag=1)
        ###################
        # train the model #
        ###################
        est_model.train()
        for cell, cl in tr_data:
            c += 1
            it = int(c / batch_num * 100)
            if it in k:
                k.remove(it)
                lft = '-' * it
                lrt = ' ' * (100 - it)
                lt = lft + lrt
                print('epoch-execution' + str(it).zfill(2) + '%:' + lt)

            cell = cell.cuda()
            # cell = Variable(cell)
            cl = cl.cuda()
            # cl = Variable(cl)
            out = est_model.forward(cell)
            _, predicted = torch.max(out.data, 1)
            # print('prediction:',predicted,'actual',cl.cpu().detach().numpy())
            cell_num += cl.size(0)
            correct += (predicted == cl.data).sum()
            # ou = model.forward(cell)
            loss = est_model.criterion(out, cl)
            print_loss = loss.data.item()
            train_losses.append(loss.item())
            print_loss = float(print_loss)
            # print(print_loss)
            mpt1.append(print_loss)
            est_model.optimizer.zero_grad()
            loss.backward()
            est_model.optimizer.step()
        est_model.scheduler.step()
        loss = sum(mpt1)
        tr_acc = round(correct.item() / cell_num, 3)
        print('train_acc:', tr_acc)
        # print(loss)
        # return model, loss, tr_acc
        loss_list.append(loss)
        tr_acc_list.append(tr_acc)
        print('loss', loss)

        # val_ac
        est_model.eval()
        test_total = 0
        correct = 0
        # eval_number = 0
        for cell, cl in te_data:
            cell = cell.cuda()
            cl = cl.cuda()
            outputs = est_model.forward(cell)
            loss = est_model.criterion(outputs, cl)
            valid_losses.append(loss.item())
            _, predicted = torch.max(outputs.data, 1)
            test_total += cl.size(0)
            correct += (predicted == cl.data).sum()
            # eval_number += correct.item()
        k = correct.item()
        print("correct_item", correct.item())
        # print("eval_number",eval_number)
        accuracy = k / test_total
        accuracy = round(accuracy, 3)
        val_list.append(accuracy)
        print(accuracy, 'validation_accuracy')
        ak = str(accuracy * 100)[:2]
        if accuracy > max_ac:
            max_ac = accuracy
            pt = os.path.join(model_path, ak + '.pkl')
            if not os.path.exists(pt):
                torch.save(est_model.state_dict(), pt)
        if num_epoch > 20:
            est_model.scheduler.step()
        print('train_accuracy', tr_acc_list)
        print('test_accuracy', val_list)

    # module two
import pickle

save_dict = {}
save_dict['tr_acc'] = tr_acc_list
save_dict['loss'] = loss_list
save_dict['val_acc'] = val_list
save_dict['lr'] = lr_list
save_dict['tr_loss'] = avg_train_losses
save_dict['vl_loss'] = avg_valid_losses
sp = model_path + '/train_feature_alex.pkl'
with open(sp, 'wb') as f:
    pickle.dump(save_dict, f)