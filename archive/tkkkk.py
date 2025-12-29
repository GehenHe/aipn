import torchvision.models as models
import torch.nn as nn
model = models.vgg19(pretrained=True)
lyl = []
for ly in model.features:
    if isinstance(ly, nn.Conv2d):
        lyl.append(2)
    elif isinstance(ly,nn.MaxPool2d):
        lyl.append(1)
    else:
        lyl.append(0)


# print(lyl)
lyl = [2, 0, 2, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 2, 0, 1]
# lyl = [2, 0, 2, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 1]
def cal(lyl,n):
    x = 1
    for i in range(0,n+1):
        fun = lyl[n-i]
        if fun==2:
            x = 2+x
        elif fun ==1:
            x = 2*x
        else:
            continue
    print(x)
# cal(lyl,15)
cal(lyl,16)
cal(lyl,17)
cal(lyl,20)
cal(lyl,21)
cal(lyl,23)
cal(lyl,25)
cal(lyl,26)
cal(lyl,28)
cal(lyl,30)
cal(lyl,32)
cal(lyl,34)

# model = models.densenet121(pretrained=True)
# model.forward()
# def t1():
#     global px
#     print(px)
#
# def tk():
#
#     global px
#     px = 5
#     t1()

# if __name__ == '__main__':
#     tk()