import torch
import torch.nn as nn
class a(object):
    def __init__(self):
        self.k = 0

class vgg19_local(nn.Module):
    def __init__(self):
        super(vgg19_local,self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            , nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            )
        self.classfier = nn.Sequential(
                nn.Linear(in_features=25088, out_features=4096, bias=True)
                ,nn.ReLU()
                ,nn.Dropout(p=0.5)
                ,nn.Linear(in_features=4096, out_features=4096, bias=True)
                ,nn.ReLU()
                ,nn.Dropout(p=0.5)
                ,nn.Linear(in_features=4096, out_features=1000, bias=True)
              )
    def forward(self,x):
        x = self.features(x)
        x = self.classfier(x)
        return x
class vgg19_momdify(nn.Module):
    def __init__(self):
        super(vgg19_momdify,self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(64, 128, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(128, 256, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            # ,nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            # ,nn.ReLU()
            ,nn.Conv2d(256, 256, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            # ,nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            # ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(256, 512, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            # ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            # ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            # ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            # ,nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            ,nn.Conv2d(512, 512, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            # ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            # ,nn.ReLU()
            ,nn.Conv2d(512, 512, kernel_size=(5,5), stride=(1, 1), padding=(2,2))
            ,nn.ReLU()
            # ,nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            # , nn.ReLU()
            ,nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
            )
        self.classfier = nn.Sequential(
                nn.Linear(in_features=25088, out_features=4096, bias=True)
                ,nn.ReLU()
                ,nn.Dropout(p=0.5)
                ,nn.Linear(in_features=4096, out_features=4096, bias=True)
                ,nn.ReLU()
                ,nn.Dropout(p=0.5)
                ,nn.Linear(in_features=4096, out_features=1000, bias=True)
              )
    def forward(self,x):
        x = self.features(x)
        x = self.classfier(x)
        return x
class HCNN(nn.Module):
    def __init__(self,output_dim):
        super(HCNN, self).__init__()
        # if we want the unit output
        self.unit_out_tag = False
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 48, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(48, 96, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(96, 192, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(384),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(384, 768, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(768),
            nn.ReLU(),
            nn.Conv2d(768, 768, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(768),
            nn.ReLU(),
            nn.Conv2d(768, 768, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(768),
            nn.ReLU(),
        )

        # self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.avgpool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1),))

        self.classifier = nn.Sequential(nn.Linear(768, output_dim), nn.ReLU(), nn.Softmax(dim=1))
        # self.out_layer = nn.Sequential(nn.Linear(1000,5),nn.Softmax())
    def forward(self, x):
        if self.unit_out_tag:
            pass
        out = self.features(x)
        out = self.avgpool(out)
        out = out.view(out.shape[0], 768)
        out = self.classifier(out)
        return out
class HCNN_old(nn.Module):
    def __init__(self):
        super(HCNN_old, self).__init__()
        # if we want the unit output
        self.unit_out_tag = False
        self.feature_layers_1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.feature_layers_2 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.feature_layers_3 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.feature_layers_4 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.feature_layers_5 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(384),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.feature_layers_6 = nn.Sequential(
            nn.Conv2d(384, 768, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(768),nn.ReLU()
        )
        self.feature_layers_7 = nn.Sequential(
            nn.Conv2d(768, 768, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(768),nn.ReLU())
        self.feature_layers_8 = nn.Sequential(
            nn.Conv2d(768, 768, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(768),nn.ReLU())
        # self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.avgpool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)))

        self.classifier = nn.Sequential(nn.Linear(768, 64), nn.ReLU(), nn.Softmax(dim=1))
        # self.out_layer = nn.Sequential(nn.Linear(1000,5),nn.Softmax())
        self.layer_list = [self.feature_layers_1, self.feature_layers_2, self.feature_layers_3, self.feature_layers_4,
                           self.feature_layers_5, self.feature_layers_6, self.feature_layers_7, self.feature_layers_8]

    def forward(self, x):
        if self.unit_out_tag:
            pass
        out = self.feature_layers_1(x)
        out = self.feature_layers_2(out)
        out = self.feature_layers_3(out)
        out = self.feature_layers_4(out)
        out = self.feature_layers_5(out)
        out = self.feature_layers_6(out)
        out = self.feature_layers_7(out)
        out = self.feature_layers_8(out)
        out = self.avgpool(out)
        out = out.view(out.shape[0], 768)
        out = self.classifier(out)
        return out

    def get_layer_x(self, x):
        # 第 num 层的输出，按照原格式组织，需要自己按需要改格式和组成向量，参照get_response 函数
        for layer in self.layer_list:
            x = layer(x)
        x = x.view(x.size(0), -1)
        return x

    def get_response(self, x):
        # 提取 特征抽取网络的最终输出，并平滑成一位数组。
        for layer in self.layer_list:
            x = layer(x)
        x = x.view(x.size(0), -1)
        x = x.cpu().detach().numpy()
        return x
