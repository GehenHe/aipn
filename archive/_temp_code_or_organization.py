'''
# count para meters
'''




import os
dp = './data/remake/ctp_lineremake'
for i in range(5):
    di = dp+str(i)
    dgs = ['normal','colored',]
    for dg in dgs:
        if dg =='colored':
            pre = 'cl'
        elif dg == 'curve':
            pre ='sc'
        elif dg == 'dash':
            pre ='dl'
        elif dg == 'dash_curve':
            pre ='dc'
        elif dg == 'curve':
            pre ='sc'


k = input()



if True:
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    model_name = 'catgory_10_vgg_na_model'  # 10 category, norm_all, 64 accuracy
    # path
    current_path = os.getcwd()
    model_path = os.path.join(current_path, model_name)

    # change according to model name
    from histry.pretrained import pretrained_vgg16_with_norm

    model = pretrained_vgg16_with_norm(10)

    model_acc_list = os.listdir(model_path)

    model_list = []
    for pkl_name in model_acc_list[:1]:
        pkl_path = os.path.join(model_path, pkl_name)
        model_pkl = os.path.join(pkl_path, pkl_name + '.pkl')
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

'''
# estimate_human_error
'''
if True:
    import numpy as np
    def estimate_human_error(window=5):
        x = np.array([i for i in range(1, 31)])
        x = np.log2(x)
        cf = []
        count = 0
        for i in range(1, 31):
            for j in range(i - window, i):
                if j > 0:
                    ref = np.log2(i) - np.log2(i * 0.8)
                    dis = np.log2(i) - np.log2(j)
                    acc = dis * 0.75 / ref
                    if acc >= 1:
                        err = 0
                    else:
                        err = 1 - acc
                    cf.append(err)
                    count += 1
            for j in range(i + 1, i + window + 1):
                if j < 31:
                    ref = np.log2(i / 0.8) - np.log2(i)
                    dis = np.log2(j) - np.log2(i)
                    acc = dis * 0.75 / ref
                    if acc >= 1:
                        err = 0
                    else:
                        err = 1 - acc
                    cf.append(err)
                    count += 1
        print(cf)
        total_error = sum(cf)
        print(count)
        print('simulation human error:', total_error / count)

'''
# simulate_human_error
'''
if True:
    import numpy as np

    # wbf 0.9 == ac 86.2%
    # 0.85 == ac 0.75
    # 0.8 == ac 0.645
    # 0.6 == ac 0.378

    wbf = 0.85
    x = np.array([i for i in range(1, 31)])
    x = np.log2(x)
    window = 5
    count = 0
    cf = []
    for i in range(1, 31):
        for j in range(i - window, i):
            if j > 0:
                ref = np.log2(i) - np.log2(i * wbf)
                dis = np.log2(i) - np.log2(j)
                acc = dis * 0.75 / ref
                if acc >= 1:
                    err = 0
                else:
                    err = 1 - acc
                cf.append(err)
                count += 1
        for j in range(i + 1, i + window + 1):
            if j < 31:
                ref = np.log2(i / wbf) - np.log2(i)
                dis = np.log2(j) - np.log2(i)
                acc = dis * 0.75 / ref
                if acc >= 1:
                    err = 0
                else:
                    err = 1 - acc
                cf.append(err)
                count += 1
    print(cf)
    total_error = sum(cf)
    print(count)
    print('simulation human error:', total_error / count)
    print('simulation human acc:', 1 - total_error / count)

'''
# re organise nasco data
'''
if True:
    import os
    import cv2
    import help_api


    path = '/data3/AI/projects/AUG/data/isNASCO'
    files = os.listdir(path)
    npath = '/data3/AI/projects/AUG/data/nasco_is_remake'
    os.makedirs(npath)
    for i in files:
        src = os.path.join(path,i)
        img = cv2.imread(src)
        n_img = cv2.resize(img,(224,224))
        # cv2.imshow('ori',img)
        # cv2.imshow('new',n_img)

        nfs = i.split('-')
        factor = int(nfs[0][1:])
        factor = str(factor).zfill(2)
        group = str(int(nfs[1])).zfill(3)
        imgid = nfs[-1][1:]
        gp = help_api.make_dir(npath,group)
        fp = help_api.make_dir(gp,factor)
        tp = os.path.join(fp,imgid)
        cv2.imwrite(tp,n_img)

# 计算pytorch dataset 里面要求的数据集参数。数据集的均值方差。
'''import os
import cv2
import numpy as np
# 计算pytorch dataset 里面要求的数据集参数。数据集的均值方差。
def cal_mean_std(target,ttv):
    k_dict = {}
    for i in range(len(ttv)):

        R_means = []
        G_means = []
        B_means = []
        R_stds = []
        G_stds = []
        B_stds = []

        pa = os.path.join(target, ttv[i])
        class_label = os.listdir(pa)
        for j in range(len(class_label)):
            class_pa = os.path.join(pa, class_label[j])
            img_pa = os.listdir(class_pa)
            for k in range(len(img_pa)):
                img = os.path.join(class_pa, img_pa[k])

                im = cv2.imread(img)

                im_R = im[:, :, 0] / 255
                im_G = im[:, :, 1] / 255
                im_B = im[:, :, 2] / 255
                im_R_mean = np.mean(im_R)
                im_G_mean = np.mean(im_G)
                im_B_mean = np.mean(im_B)
                im_R_std = np.std(im_R)
                im_G_std = np.std(im_G)
                im_B_std = np.std(im_B)
                R_means.append(im_R_mean)
                G_means.append(im_G_mean)
                B_means.append(im_B_mean)
                R_stds.append(im_R_std)
                G_stds.append(im_G_std)
                B_stds.append(im_B_std)
        a = [R_means, G_means, B_means]
        b = [R_stds, G_stds, B_stds]
        mean = [0, 0, 0]
        std = [0, 0, 0]
        mean[0] = np.mean(a[0])
        mean[1] = np.mean(a[1])
        mean[2] = np.mean(a[2])
        std[0] = np.mean(b[0])
        std[1] = np.mean(b[1])
        std[2] = np.mean(b[2])
        k_dict[ttv[i]] = [mean, std]
    print(k_dict)
    return k_dict

if __name__ =="__main__":
    target = '/data/home/mlzhang/PycharmProjects/reorganise_data'
    #ttv 子文件夹
    # ttv = ['new_train', 'new_test', 'val_data']
    ttv = ['new_train', 'new_test']
    input_dict = cal_mean_std(target, ttv)
'''
