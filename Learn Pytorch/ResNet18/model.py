import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary
import torchvision
class ResidualNet(nn.Module):
    def __init__(self,input_channels,output_channels,strides=1,USE_1X1_CONV=False):
        super(ResidualNet, self).__init__()
        self.ReLu=nn.ReLU()
        self.Conv1=nn.Conv2d(in_channels=input_channels,out_channels=output_channels,kernel_size=3,padding=1,stride=strides)
        self.BatchNorm1=nn.BatchNorm2d(output_channels)
        self.Conv2=nn.Conv2d(in_channels=output_channels,out_channels=output_channels,kernel_size=3,padding=1,stride=1)
        self.BatchNorm2=nn.BatchNorm2d(output_channels)
        if USE_1X1_CONV:
            self.Conv3=nn.Conv2d(in_channels=input_channels,out_channels=output_channels,kernel_size=1,stride=strides)
        else:
            self.Conv3=None
    def forward(self,x):
        res=self.Conv1(x)
        res=self.BatchNorm1(res)
        res=self.ReLu(res)
        res=self.Conv2(res)
        res=self.BatchNorm2(res)
        if self.Conv3 is not None:
            x=self.Conv3(x)
        res=self.ReLu(res+x)
        return res
class ResNet18(nn.Module):
    def __init__(self,ResidualNet):
        super(ResNet18, self).__init__()
        self.block1=nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=64,kernel_size=7,stride=2,padding=3),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3,stride=2,padding=1),
        )
        self.block2=nn.Sequential(
            ResidualNet(input_channels=64,output_channels=64,strides=1,USE_1X1_CONV=False),
            ResidualNet(input_channels=64,output_channels=64,strides=1,USE_1X1_CONV=False),
        )
        self.block3=nn.Sequential(
            ResidualNet(input_channels=64,output_channels=128,strides=2,USE_1X1_CONV=True),
            ResidualNet(input_channels=128,output_channels=128,strides=1,USE_1X1_CONV=False),
        )
        self.block4=nn.Sequential(
            ResidualNet(input_channels=128,output_channels=256,strides=2,USE_1X1_CONV=True),
            ResidualNet(input_channels=256,output_channels=256,strides=1,USE_1X1_CONV=False),
        )
        self.block5=nn.Sequential(
            ResidualNet(input_channels=256,output_channels=512,strides=2,USE_1X1_CONV=True),
            ResidualNet(input_channels=512,output_channels=512,strides=1,USE_1X1_CONV=False),
        )
        self.block6=nn.Sequential(
         nn.AdaptiveAvgPool2d((1,1)),
         nn.Flatten(),
         nn.Linear(512,10),
        )
    def forward(self,x):
        x=self.block1(x)
        x=self.block2(x)
        x=self.block3(x)
        x=self.block4(x)
        x=self.block5(x)
        x=self.block6(x)
        return x
if __name__ == '__main__':
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ResNet18(ResidualNet).to(device)
    summary(model,(1,224,224))
