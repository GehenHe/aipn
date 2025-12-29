#coding=utf-8
import os
# import args
import train_func
import help_api
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import datetime as dt
torch.cuda.set_device(0)

#pre args
class pre_args(object):
    def __init__(self):
        # self.batch_size = 60
        self.batch_size = 80
        self.workers = 16
        self.epoches = 40
        self.l_rate = 0.001
        self.lr_update_step = 4
        self.lr_decay = 0.5
        self.model_path = '/data/home/mlzhang/PycharmProjects/for1xtorch/cognitive_cuda/model_pre'
        self.figure_path = '/data/home/mlzhang/PycharmProjects/for1xtorch/cognitive_cuda/model_pre/picture'
        self.pathtr = '/data/home/mlzhang/PycharmProjects/reorganise_data/new_train/'
        self.pathte = '/data3/AI/data_fine_tuned/'
args = pre_args()
if not os.path.exists(args.model_path):
    os.mkdir(args.model_path)
if not os.path.exists(args.figure_path):
    os.mkdir(args.figure_path)

def device_on():
    global device
    device = torch.cuda.device('cuda:0')
t_start = dt.datetime.now()
if torch.cuda.is_available():
    device_on()
print(t_start)

normalize_tr = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
normalize_te = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

tr_load_data = datasets.ImageFolder(args.pathtr, transforms.Compose([
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    normalize_tr,
]))
te_load_data = datasets.ImageFolder(args.pathte, transforms.Compose([
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    normalize_te,
    ]))
label_class = tr_load_data.class_to_idx
print(tr_load_data.class_to_idx)
train_loader = torch.utils.data.DataLoader(
    tr_load_data,
    batch_size=args.batch_size, shuffle=True,
    num_workers=args.workers, pin_memory=False)
te_loader = torch.utils.data.DataLoader(
    te_load_data,
    batch_size=args.batch_size, shuffle=False,
    num_workers=args.workers, pin_memory=False)
#finish load data
#load model
from pretrained import pre_alexnet_ML
model = pre_alexnet_ML(number_output=64).cuda()
model.criterion = torch.nn.CrossEntropyLoss().cuda()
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
    model, loss = train_func.train_model(train_data=train_loader, epoch=num_epoch, model=model, model_tag=1)
    loss_list.append(loss)
    print('loss',loss)
    help_api.draw_multiple_line(y_list=[loss_list],name=['loss'],stroe_path=os.path.join(args.figure_path,str(num_epoch)+'.png'))
    t_ep = dt.datetime.now()
    print('epoch' + str(num_epoch) + 'consume time:')
    print(t_ep - t_start)
    if num_epoch > 1:
        tm = max(te_acc_list)
    te_ac = train_func.validate(model, te_loader)
    te_acc_list.append(te_ac)
    print(te_ac,'test_accuracy')
    if te_ac >= 0.4:
        if num_epoch > 2:
            ta = int(te_ac * 100)
            model_path = os.path.join(args.model_path, str(ta))
            if not os.path.exists(model_path):
                os.mkdir(model_path)
                to_store.append(ta)
                torch.save(model.state_dict(), model_path + '/' + str(ta) + '.pkl')
            else:
                pass


help_api.draw_multiple_line([ te_acc_list], [ 'test'],stroe_path=os.path.join(args.figure_path,'accuracy.png'))
# help_api.draw_multiple_line([val_acc_list, te_acc_list], ['validate', 'test'],stroe_path=os.path.join(figure_path,'accuracy.png'))