# coding=utf-8
import os
# import args
# import train_func
import help_api
import torch.nn as nn
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import datetime as dt
import numpy as np
from torchvision.models import alexnet
import NN_train_help as nth
import pickle

trsd = 111
a_best_or_not = True  # else epoch
for rd_seed in range(10,11):
    model_base_name = 'KM_epac_V' + str(rd_seed)
    torch.cuda.set_device(0)
    # torch.manual_seed(trsd + 9999 + rd_seed)  # 1515
    torch.manual_seed(9999)  # 1515
    model_save_path = './feature_models'
    print(os.getcwd())


    # pre args
    class pre_args(object):
        def __init__(self):
            # self.batch_size = 60
            self.batch_size = 2048
            self.workers = 16
            # self.epoches = 350
            # self.epoch_start = 0
            # self.epoch_end = 50
            self.num_epochs = 150
            self.l_rate = 0.01
            self.lr_update_step = 50
            self.lr_decay = 0.1
    args = pre_args()

    # load model
    # 2 GPUs
    args.gpu_id = "0,1"
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    device_ids = range(torch.cuda.device_count())
    canum = 1000
    model = alexnet(pretrained=False, num_classes=canum)

    feature_model_save_path = help_api.make_dir(model_save_path, model_base_name)
    save_path_for_transfer = os.path.join(feature_model_save_path, 'transfer_records.pkl')
    if os.path.exists(save_path_for_transfer):
        use_a_best = True
    else:
        use_a_best = False

    # load data
    if True:
        # imagenet = '/data3/AI/imagenet'+str(canum)+'_split'
        imagenet = '/data3/AI/projects/p2022/data/imagenet'
        ######### split data
        # imagenet = '/data3/AI/imagenet1000/'
        tr_imagenet = os.path.join(imagenet, 'train')
        te_imagenet = os.path.join(imagenet, 'test')
        normalize_tr = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        normalize_te = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        tr_load_data = datasets.ImageFolder(tr_imagenet, transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.ToTensor(),
            normalize_tr,
        ]))
        te_load_data = datasets.ImageFolder(te_imagenet, transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize_te,
        ]))
        label_class = tr_load_data.class_to_idx
        # print(tr_load_data.class_to_idx)
        print('the number of cats:', len(tr_load_data.classes))
        # ################### non split data
        # imagenet = '/data3/AI/imagenet1000/'
        # normalizer = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # imgf = datasets.ImageFolder(imagenet, transforms.Compose([
        #     transforms.RandomHorizontalFlip(),
        #     transforms.Resize(256),
        #     transforms.RandomCrop(224),
        #     transforms.ToTensor(),
        #     normalizer,
        # ]))
        # all_data = len(imgf)
        # trl = int(all_data * 0.8)
        # tr_load_data, te_load_data = torch.utils.data.random_split(imgf, [trl, all_data - trl])
        # label_class = imgf.class_to_idx
        # # print(tr_load_data.class_to_idx)
        # print('the number of cats:', len(imgf.classes))

        train_data = torch.utils.data.DataLoader(tr_load_data, batch_size=args.batch_size, shuffle=True,
                                                 num_workers=args.workers, pin_memory=True)
        val_data = torch.utils.data.DataLoader(te_load_data, batch_size=args.batch_size, shuffle=False,
                                               num_workers=args.workers, pin_memory=True)
    if not use_a_best:
        model_file_path = os.path.join(feature_model_save_path, 'acc_00.pkl')
        total_epochs = 1
        save_model_dict = {}
        val_list = []
        lr_list = []
        avg_train_losses = []
        avg_valid_losses = []
        tr_acc_list = []
        transfer_count = 0
    else:
        model_file_path = os.path.join(feature_model_save_path, 'a_best.pkl')
        args.l_rate = 0.008
        args.lr_decay = 0.1
        args.num_epochs = 30
        args.lr_update_step = 18
        with open(save_path_for_transfer, 'rb') as f:
            temp = pickle.load(f)
            save_model_dict = temp['save_model_dict']
            best_acc = temp['best_acc']
            total_epochs = temp['total_epochs']
            val_list = temp['val_list']
            lr_list = temp['lr_list']
            avg_train_losses = temp['avg_train_losses']
            avg_valid_losses = temp['avg_valid_losses']
            transfer_count = temp['transfer_count']
            tr_acc_list = temp['tr_acc_list']
        if transfer_count == 2:
            args.l_rate = 0.001
            args.lr_decay = 0.1
            args.num_epochs = 30
            args.lr_update_step = 20
        if a_best_or_not:
            # use_epoch recording
            fs = os.listdir(feature_model_save_path)
            for xit in fs:
                # 'ep00x_iiidk.pkl'
                if xit[:5] == 'ep' + str(total_epochs).zfill(3):
                    model_file_path = os.path.join(feature_model_save_path, xit)

        print('-------------------pretrained-------------------')
    start_epoch = int(total_epochs)

    print(model_file_path)
    model.load_state_dict(torch.load(model_file_path, map_location='cpu'))
    model.cuda()
    model = nn.DataParallel(model, device_ids=[0, 1])

    criterion = torch.nn.CrossEntropyLoss().cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.l_rate, momentum=0.9)
    # optimizer = torch.optim.AdamW(model.parameters(),lr=args.l_rate,weight_decay=args.lr_decay)
    # model.optimizer = torch.optim.AdamW(model.parameters(),lr=args.l_rate)
    # # model.scheduler = torch.optim.lr_scheduler.StepLR(model.optimizer, )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_update_step, gamma=args.lr_decay)

    if not use_a_best:
        accuracy = nth.easy_validate(model, val_data)
        print('original accuracy:', accuracy)
        ac_words = str(round(1000 * accuracy)).zfill(3)
        torch.save(model.module.state_dict(), os.path.join(feature_model_save_path, 'EP000_' + ac_words + 'dk.pkl'))
        best_acc = accuracy

    save_model_id = [i for i in range(1, 101)]

    # init training
    t_start = dt.datetime.now()
    print(t_start)
    batch_num = len(train_data)
    bs = train_data.batch_size
    print('batch-size:', bs, '  batch-num:', batch_num)
    frequency = 5
    show_steps = [int(batch_num * frequency / 100) * i for i in range(int(100 / frequency))]

    for num_epoch in range(start_epoch, start_epoch + args.num_epochs):
        print('epoch:', str(num_epoch), '----------------------')
        # to track the training loss as the model trains
        train_losses = []
        # to track the validation loss as the model trains
        valid_losses = []

        cell_num = 0
        correct = 0  # cal the accuracy
        ###################
        # train the model #
        ###################
        model.train()
        for c, (data, label) in enumerate(train_data):
            if c in show_steps:
                it = int(c / batch_num * 100)
                nth.visual_progross(it)
            data = data.cuda()
            label = label.cuda()
            out = model.forward(data)
            _, predicted = torch.max(out.data, 1)
            cell_num += label.size(0)
            correct += (predicted == label.data).sum()
            # ou = model.forward(cell)
            loss = criterion(out, label)
            print_loss = loss.data.item()
            train_losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # if num_epoch<50:
        #     scheduler.step()
        #     scheduler.step()
        # else:
        scheduler.step()
        tr_acc = round(correct.item() / cell_num, 3)
        averaged_batch_loss = np.average(train_losses)
        print('**********train_acc:', tr_acc, 'averaged batch loss', averaged_batch_loss)

        tr_acc_list.append(tr_acc)
        t_ep = dt.datetime.now()
        print('***********epoch' + str(num_epoch) + 'consume time:', t_ep - t_start)
        ######################
        # validate the model #
        ######################
        accuracy = nth.validate(model, val_data, criterion, valid_losses)
        val_list.append(accuracy)
        # save_epochs
        ac_words = str(round(1000 * accuracy)).zfill(3)
        torch.save(model.module.state_dict(),
                   os.path.join(feature_model_save_path, 'EP' + str(num_epoch).zfill(3) + '_' + ac_words + 'dk.pkl'))

        # save models
        if accuracy > best_acc:
            best_acc = accuracy
            torch.save(model.module.state_dict(), os.path.join(feature_model_save_path, 'a_best.pkl'))
        ac_id = str(accuracy)[2:4]
        if int(ac_id) in save_model_id:
            temp_model_path = os.path.join(feature_model_save_path, 'acc_' + ac_id + '.pkl')
            if not os.path.exists(temp_model_path):
                print('saving model:', ac_id)
                torch.save(model.module.state_dict(), temp_model_path)
                save_model_dict[ac_id] = accuracy
            else:
                if accuracy > save_model_dict[ac_id]:
                    torch.save(model.module.state_dict(), temp_model_path)
                    save_model_dict[ac_id] = accuracy
        if True:
            # update
            lr_list.append(scheduler.get_last_lr()[0])
            avg_train_losses.append(averaged_batch_loss)
            avg_valid_losses.append(np.average(valid_losses))
            epoch_len = len(str(start_epoch + args.num_epochs))
            print_msg = (f'[{num_epoch:>{epoch_len}}/{start_epoch + args.num_epochs:>{epoch_len}}] ' +
                         f'train_loss: {avg_train_losses[-1]:.5f} ' +
                         f'valid_loss: {avg_valid_losses[-1]:.5f}')
            print(print_msg, '/n', 'validation accuracies', val_list)
        total_epochs += 1
        result = {'transfer_count': transfer_count,
                  # use append
                  'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
                  'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
                  # use update
                  'save_model_dict': save_model_dict, 'best_acc': best_acc, 'total_epochs': total_epochs}
        with open(save_path_for_transfer, 'wb') as f:
            pickle.dump(result, f)
            f.close()
        if best_acc > 0.50:
            tag = True
            for taccx in val_list[-3:]:
                if taccx < 0.45:
                    tag = False
            if tag:
                print(val_list[-3:], 'stable 0.5, finished')
                break

    transfer_count += 1
    # #'val accuracy':val_list,'learning rate':lr_list,'train loss':avg_train_losses,'val loss':avg_valid_losses,
    result = {'transfer_count': transfer_count,
              # use append
              'val_list': val_list, 'lr_list': lr_list, 'avg_train_losses': avg_train_losses,
              'avg_valid_losses': avg_valid_losses, 'tr_acc_list': tr_acc_list,
              # use update
              'save_model_dict': save_model_dict, 'best_acc': best_acc, 'total_epochs': total_epochs}

    with open(save_path_for_transfer, 'wb') as f:
        pickle.dump(result, f)
    print(result)


