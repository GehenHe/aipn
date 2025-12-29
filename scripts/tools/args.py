# _*_ coding:utf-8 _*_
# 放训练的超参数
data = r'/data3/AI'
batch_size = 80
workers = 16
epoches = 140
l_rate = 0.01
lr_update_step = 10
lr_decay = 0.5
concise_factors_name = []


import numpy as np
import os
import help_api
import shutil
imagenet = '/data3/AI/data_fine_tuned/'
new_pa = help_api.make_dir('/data3/AI/projects/p2022/data/','imagenet')
tr = help_api.make_dir(new_pa,'train')
te = help_api.make_dir(new_pa,'val')

cat = os.listdir(imagenet)
i = 0
for ic in cat:
    i+=1
    print('process cat',i)
    sc = os.path.join(imagenet,ic)
    tr_c = help_api.make_dir(tr,ic)
    te_c = help_api.make_dir(te,ic)

    imgs = os.listdir(sc)
    np.random.shuffle(imgs)
    print(len(imgs))
    ml = int(len(imgs)*0.8)
    for img in imgs[:ml]:
        src = os.path.join(sc,img)
        tar = os.path.join(tr_c,img)
        shutil.copy(src,tar)
    for img in imgs[ml:]:
        src = os.path.join(sc,img)
        tar = os.path.join(te_c,img)
        shutil.copy(src,tar)