import torch.nn as nn
from torchvision import models
import torch
import torch.optim as topt
import numpy as np

class vgg16_with_norm_init(nn.Module):
    def __init__(self, number_output, use_pretrain=True,means=None,stds=None):
        super(vgg16_with_norm_init, self).__init__()
        self.feature_1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
        )
        self.feature_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
        )
        self.feature_3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
        )
        self.feature_4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False))
        self.feature_5 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
        )
        self.feature_6 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
        )
        self.feature_7 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
        )
        self.feature_8 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
        )
        self.feature_9 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
        )
        self.feature_10 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
        )
        self.feature_11 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
        )
        self.feature_12 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
        )
        self.feature_13 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
        )

        # for p in self.parameters():
        #     p.requires_grad = False
        self.classifier = nn.Sequential(
            nn.Linear(25088, 4096, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096, bias=True),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, number_output, bias=True),
            nn.Softmax(dim=-1)
        )
        self.layer_list = [self.feature_1, self.feature_2, self.feature_3, self.feature_4, self.feature_5,
                           self.feature_6, self.feature_7, self.feature_8, self.feature_9, self.feature_10,
                           self.feature_11, self.feature_12, self.feature_13]
        if use_pretrain:
            model = models.vgg16()
            feature_extract_layers = list(model.children())[0]
            self.feature_1[0] = feature_extract_layers[0]
            self.feature_2[0] = feature_extract_layers[2]
            self.feature_3[0] = feature_extract_layers[5]
            self.feature_4[0] = feature_extract_layers[7]
            self.feature_5[0] = feature_extract_layers[10]
            self.feature_6[0] = feature_extract_layers[12]
            self.feature_7[0] = feature_extract_layers[14]
            self.feature_8[0] = feature_extract_layers[17]
            self.feature_9[0] = feature_extract_layers[19]
            self.feature_10[0] = feature_extract_layers[21]
            self.feature_11[0] = feature_extract_layers[24]
            self.feature_12[0] = feature_extract_layers[26]
            self.feature_13[0] = feature_extract_layers[28]
        else:
            for ly in self.layer_list:
                ly[0].weight.data.normal_(means, stds)
                ly[0].weight.requires_grad_(requires_grad=False)
                ly[0].bias.data.normal_(means, stds)
                ly[0].bias.requires_grad_(requires_grad=False)


    def forward(self, x):
        for layer in self.layer_list:
            x = layer(x)
        x = x.view(x.size(0),-1)
        x = self.classifier(x)
        return x

    def get_layer_x_resp(self, x,layer_num):
        # input the layer you want and then it will calculate the layer index by itself
        ly = layer_num-1
        for layer in self.layer_list[:ly]:
            x = layer(x)
        x = self.layer_list[ly][0](x)
        x = self.layer_list[ly][1](x)
        x = x.view(x.size(0), -1)
        x = x.cpu().detach().numpy()
        return x

    def get_response(self, x):
        # ?? ?????????????????????
        for layer in self.layer_list[:-1]:
            x = layer(x)
        x = self.layer_list[-1][0](x)
        x = self.layer_list[-1][1](x)
        x = x.view(x.size(0), -1)
        x = x.cpu().detach().numpy()
        return x
    def construct_number_select_classifier(self,feature_dim,output_dim):
        for ly in self.layer_list:
            for l in ly:
                l.weight.requires_grad_(requires_grad=False)
                l.bias.requires_grad_(requires_grad=False)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim,128),
            nn.ReLU(),
            nn.Dropout(0.75),
            nn.Linear(128,output_dim),
            nn.Softmax(dim=-1)
        )
class alexnet_with_norm_init(nn.Module):
    def __init__(self, number_output, use_pretrain=True,means=None,stds=None):
        super(alexnet_with_norm_init, self).__init__()
        self.feature_extract_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2), #0
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2), #4
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(192),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1), #8
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(384),
            nn.Conv2d(384, 256, kernel_size=3, padding=1), #11
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), #14
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(9216, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, number_output),
            nn.Softmax(dim=-1)
            #        self.layer_10_output_probality should add [0] to reference a layer
        )
        # self.layer_number = len(self.features)+len(self.features_to_classifier)+len(self.classifier)
        self.marked_neurons = []
        # self.features = None # too tired to write
        if use_pretrain:
            model = models.alexnet(pretrained=True)
            if torch.cuda.is_available():
                model.cuda()
            # init by hand
            self.feature_extract_layers[0].weight = model.features[0].weight
            self.feature_extract_layers[0].bias = model.features[0].bias
            self.feature_extract_layers[4].weight = model.features[3].weight
            self.feature_extract_layers[4].bias = model.features[3].bias
            self.feature_extract_layers[8].weight = model.features[6].weight
            self.feature_extract_layers[8].bias = model.features[6].bias
            self.feature_extract_layers[11].weight = model.features[8].weight
            self.feature_extract_layers[11].bias = model.features[8].bias
            self.feature_extract_layers[13].weight = model.features[10].weight
            self.feature_extract_layers[13].bias = model.features[10].bias

            self.classifier[1].bias = model.classifier[1].bias
            self.classifier[1].weight = model.classifier[1].weight
            self.classifier[4].bias = model.classifier[4].bias
            self.classifier[4].weight = model.classifier[4].weight
        else:
            self.feature_extract_layers[0].weight.data.normal_(means,stds)
            self.feature_extract_layers[0].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[0].bias.data.normal_(means,stds)
            self.feature_extract_layers[0].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[4].weight.data.normal_(means, stds)
            self.feature_extract_layers[4].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[4].bias.data.normal_(means, stds)
            self.feature_extract_layers[4].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[8].weight.data.normal_(means, stds)
            self.feature_extract_layers[8].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[8].bias.data.normal_(means, stds)
            self.feature_extract_layers[8].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[11].weight.data.normal_(means, stds)
            self.feature_extract_layers[11].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[11].bias.data.normal_(means, stds)
            self.feature_extract_layers[11].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[14].weight.data.normal_(means, stds)
            self.feature_extract_layers[14].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[14].bias.data.normal_(means, stds)
            self.feature_extract_layers[14].bias.requires_grad_(requires_grad=False)

            self.classifier[1].bias.data.normal_(means, stds)
            self.classifier[1].weight.data.normal_(means, stds)
            self.classifier[4].bias.data.normal_(means, stds)
            self.classifier[4].weight.data.normal_(means, stds)
        self.layer_list = [self.feature_extract_layers[0],self.feature_extract_layers[4],self.feature_extract_layers[8],self.feature_extract_layers[11],self.feature_extract_layers[14]]
        # self.construct_neuron_layer()
    def construct_number_select_classifier(self,feature_dim,output_dim):
        for ly in self.feature_extract_layers:
            ly.weight.requires_grad_(requires_grad=False)
            ly.bias.requires_grad_(requires_grad=False)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim,128),
            nn.ReLU(),
            nn.Dropout(0.75),
            nn.Linear(128,output_dim),
            nn.Softmax(dim=-1)
        )
    def flatten(self, x):
        x = x.view(x.size(0), -1)
        return x

    def forward(self, x):
        x = self.feature_extract_layers(x)
        x = self.flatten(x)
        out = self.classifier(x)
        return out

    def get_layer_x(self, x, num):
        # ? num ???????????????????????????????get_response ??
        for i in range(num):
            x = self.feature_extract_layers[i](x)
        return x

    def get_response(self, x):
        # ?? ?????????????????????
        for i in range(16):
            x = self.feature_extract_layers[i](x)
        # x = self.feature_extract_layers(x)
        x = x.view(x.size(0), -1)
        x = x.cpu().detach().numpy()
        return x

    def mark_neurons(self, k):
        # id from 0-n, all analysis should use index rather than id number
        for i in k:
            self.marked_neurons.append(i)

    def watch_dog_simgle(self, input_data, neurons=None, layers=None):
        # layer is truth layer id, starts from 1-n, the get_layer_output will calculate the index for layer id
        # this func only take single layer's output
        # exact neurons from different-layers will be design future
        # return [neuron response , type np.float]
        if layers == None:
            layers = [5]
        if neurons == None:
            neurons = self.marked_neurons
        layer_out = self.get_layer_output(input_data=input_data, layer_want=layers)
        # neuron = [i for i in neurons]
        neuron_response = []
        for i in neurons:
            neuron_response.append(layer_out[i])
        return neuron_response

class alexnet_without_norm_init(nn.Module):
    def __init__(self, number_output, use_pretrain=True,means=None,stds=None):
        super(alexnet_without_norm_init, self).__init__()
        self.feature_extract_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            # nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            # nn.BatchNorm2d(192),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # nn.BatchNorm2d(384),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(9216, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, number_output),
            nn.Softmax(dim=-1)
            #        self.layer_10_output_probality should add [0] to reference a layer
        )
        # self.layer_number = len(self.features)+len(self.features_to_classifier)+len(self.classifier)
        self.marked_neurons = []
        # self.features = None # too tired to write
        if use_pretrain:
            model = models.alexnet(pretrained=True)
            if torch.cuda.is_available():
                model.cuda()
            # init by hand
            self.feature_extract_layers[0].weight = model.features[0].weight
            self.feature_extract_layers[0].bias = model.features[0].bias
            self.feature_extract_layers[4].weight = model.features[3].weight
            self.feature_extract_layers[4].bias = model.features[3].bias
            self.feature_extract_layers[8].weight = model.features[6].weight
            self.feature_extract_layers[8].bias = model.features[6].bias
            self.feature_extract_layers[11].weight = model.features[8].weight
            self.feature_extract_layers[11].bias = model.features[8].bias
            self.feature_extract_layers[13].weight = model.features[10].weight
            self.feature_extract_layers[13].bias = model.features[10].bias

            self.classifier[1].bias = model.classifier[1].bias
            self.classifier[1].weight = model.classifier[1].weight
            self.classifier[4].bias = model.classifier[4].bias
            self.classifier[4].weight = model.classifier[4].weight
        else:
            self.feature_extract_layers[0].weight.data.normal_(means,stds)
            self.feature_extract_layers[0].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[0].bias.data.normal_(means,stds)
            self.feature_extract_layers[0].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[3].weight.data.normal_(means, stds)
            self.feature_extract_layers[3].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[3].bias.data.normal_(means, stds)
            self.feature_extract_layers[3].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[6].weight.data.normal_(means, stds)
            self.feature_extract_layers[6].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[6].bias.data.normal_(means, stds)
            self.feature_extract_layers[6].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[8].weight.data.normal_(means, stds)
            self.feature_extract_layers[8].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[8].bias.data.normal_(means, stds)
            self.feature_extract_layers[8].bias.requires_grad_(requires_grad=False)

            self.feature_extract_layers[10].weight.data.normal_(means, stds)
            self.feature_extract_layers[10].weight.requires_grad_(requires_grad=False)
            self.feature_extract_layers[10].bias.data.normal_(means, stds)
            self.feature_extract_layers[10].bias.requires_grad_(requires_grad=False)

            self.classifier[1].bias.data.normal_(means, stds)
            self.classifier[1].weight.data.normal_(means, stds)
            self.classifier[4].bias.data.normal_(means, stds)
            self.classifier[4].weight.data.normal_(means, stds)
        self.layer_list = [self.feature_extract_layers[0],self.feature_extract_layers[3],self.feature_extract_layers[6],self.feature_extract_layers[8],self.feature_extract_layers[10]]

        # self.construct_neuron_layer()
    def construct_number_select_classifier(self,feature_dim,output_dim):
        for ly in self.feature_extract_layers:
            ly.weight.requires_grad_(requires_grad=False)
            ly.bias.requires_grad_(requires_grad=False)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim,128),
            nn.ReLU(),
            nn.Dropout(0.75),
            nn.Linear(128,output_dim),
            nn.Softmax(dim=-1)
        )
    def flatten(self, x):
        x = x.view(x.size(0), -1)
        return x

    def forward(self, x):
        x = self.feature_extract_layers(x)
        x = self.flatten(x)
        out = self.classifier(x)
        return out

    def get_layer_x(self, x, num):
        # ? num ???????????????????????????????get_response ??
        for i in range(num):
            x = self.feature_extract_layers[i](x)
        return x

    def get_response(self, x):
        # ?? ?????????????????????
        # for i in range(12):
        #     x = self.feature_extract_layers[i](x)
        x = self.feature_extract_layers(x)
        x = x.view(x.size(0), -1)
        x = x.cpu().detach().numpy()
        return x

    def mark_neurons(self, k):
        # id from 0-n, all analysis should use index rather than id number
        for i in k:
            self.marked_neurons.append(i)

    def watch_dog_simgle(self, input_data, neurons=None, layers=None):
        # layer is truth layer id, starts from 1-n, the get_layer_output will calculate the index for layer id
        # this func only take single layer's output
        # exact neurons from different-layers will be design future
        # return [neuron response , type np.float]
        if layers == None:
            layers = [5]
        if neurons == None:
            neurons = self.marked_neurons
        layer_out = self.get_layer_output(input_data=input_data, layer_want=layers)
        # neuron = [i for i in neurons]
        neuron_response = []
        for i in neurons:
            neuron_response.append(layer_out[i])
        return neuron_response

if __name__ =='__main__':
    model = vgg16_with_norm_init(10,False)
    model.feature_1[0].weight.data.zero_()
    model.feature_1[0].bias.requires_grad_()