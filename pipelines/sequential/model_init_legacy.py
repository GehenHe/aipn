import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torchvision.models import alexnet
import torch.nn as nn
import pandas as pd
import help_api
def count_num(arr, steps):
    vamin = max(arr)
    vamax = min(arr)
    d = (vamax - vamin) / steps
    count = np.zeros(shape=steps)
    t = arr - vamin
    for num in t:
        ind = int(num / d) - 1
        count[ind] += 1
    plt.plot(count)
    plt.show()

def plot_model_para(model,bias=True):
    weightlist = []
    biaslist = []
    for ly in model.features:
        if isinstance(ly, nn.Conv2d):
            dap = ly.weight.data.numpy().reshape(-1)
            weightlist.append(dap)
            bap = ly.bias.data.numpy().reshape(-1)
            biaslist.append(bap)
    wi = []
    ba = []
    for i in range(5):
        fig = plt.figure(figsize=(12,4))
        ax1 = fig.add_subplot(121)
        s = pd.DataFrame(weightlist[i],columns = ['value'])
        s.hist(bins=30,alpha = 0.5,ax=ax1)
        s.plot(kind = 'kde', secondary_y=True,ax=ax1)
        plt.grid()
        print('mean:'+str(s.mean().values)+'-std:'+str(s.std().values))
        wi.append((s.mean().values[0],s.std().values[0]))
        if bias:
            ax2 = fig.add_subplot(122)
            s = pd.DataFrame(biaslist[i],columns = ['value'])
            s.hist(bins=30,alpha = 0.5,ax=ax2)
            s.plot(kind = 'kde', secondary_y=True,ax=ax2)
            plt.grid()
            print('mean:'+str(s.mean().values)+'-std:'+str(s.std().values))
            ba.append((s.mean().values[0],s.std().values[0]))
        plt.show()
    return wi,ba
torch.manual_seed(9999)

pre_dir = './run_cifar/'
canum=10
for rept in range(5,10):
    torch.manual_seed(9999+rept)
    print(rept)
    exp_init_para = 'default_init_V'+str(rept).zfill(2)
    model = alexnet(pretrained=False,num_classes=canum)
#     wi,ba = plot_model_para(model)
#     sp_id = 0
#     for ly in model.features:
#         if isinstance(ly, nn.Conv2d):
#             sp = ly.weight.data.shape
#             spk = sp[1]*sp[2]*sp[3]
#             fng = np.sqrt(2/spk)
#             print(fng)
#             ly.weight.data.normal_(0,fng)
#             ly.weight.requires_grad_(requires_grad=True)
#             ly.bias.data.zero_()
#             ly.bias.requires_grad_(requires_grad=True)
#             sp_id += 1
    print(model.features[0].weight[0][0][0],model.features[0].bias[0])
    epp = help_api.make_dir(pre_dir+'feature_models/',exp_init_para)
    torch.save(model.state_dict(),os.path.join(epp,'acc_00.pkl'))
# plot_model_para(model,False)