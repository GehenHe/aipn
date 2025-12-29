import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torchvision.models import alexnet
model_name = 'catgory_10_vgg_na_model'  # 10 category, norm_all, 64 accuracy
# path
current_path = os.getcwd()
model_path = os.path.join(current_path, model_name)

# change according to model name
# from pretrained import pre_alexnet_ML_with_norm_all, pretrained_vgg16_with_norm

# model = pretrained_vgg16_with_norm(10)

# model_acc_list = os.listdir(model_path)

# model_list = []

# for pkl_name in model_acc_list[:1]:
# pkl_path = os.path.join(model_path,pkl_name)
# model_pkl = os.path.join(pkl_path,pkl_name+'.pkl')
model =alexnet(num_classes=1000)
model_pkl = '/data3/AI/projects/p2022/feature_model_path/Alex_py_1000/0.0011433030923812312_acc_001.pkl'
if torch.cuda.is_available():
    model.load_state_dict(torch.load(model_pkl))
else:
    model.load_state_dict(torch.load(model_pkl, map_location='cpu'))
# model.state_dict()
layer_weight_list = []
layer_bias_list = []
for name in model.state_dict().keys():
    if name[:7] == 'feature':
        if '0.bias' in name:
            values = model.state_dict()[name]
            x = values.numpy().reshape(-1)
            layer_bias_list.append(x)
            # print(name)
            # print('max-min', max(x)-min(x))
        elif '0.weight' in name:
            values = model.state_dict()[name]
            x = values.numpy().reshape(-1)
            layer_weight_list.append(x)
            print(name, '-----', len(x))
            print('max-min', max(x) - min(x))
# for x in layer_bias_list:
#     print('max',max(x),'min',min(x))
# for x in layer_weight_list:
#     print('max',max(x),'min',min(x))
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
count_num(layer_weight_list[1], 100)
