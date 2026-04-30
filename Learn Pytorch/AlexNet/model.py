import torch
import torch.nn as nn
from torchsummary import summary
import torch.nn.functional as F
class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        #定义激活函数
        self.ReLU = nn.ReLU()
        #第一层 定义卷积层1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=96, kernel_size=11, stride=4)
        #第二层 定义池化层1
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        #第三层 定义卷积层2
        self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, stride=1, padding=2)
        #第四层 定义池化层2
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        #第五层 定义卷积层3
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, stride=1,padding=1)
        #第六层 定义卷积层4 
        self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, stride=1,padding=1)
        #第七层 定义卷积层5     
        self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, stride=1,padding=1)
        #第八层 定义最大池化层3
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2)
        #第九层 定义平展层
        self.flatten = nn.Flatten()
        #第十层 定义全连接层1
        self.fc1 = nn.Linear(in_features=6*6*256, out_features=4096)
        #第十一层 定义全连接层2
        self.fc2 = nn.Linear(in_features=4096, out_features=4096)
        #第十二层 定义全连接层3
        self.fc3 = nn.Linear(in_features=4096, out_features=10)
    def forward(self, x):
        #第一层 卷积层1
        x = self.conv1(x)
        #Relu激活
        x = self.ReLU(x)
        #第二层 池化层1
        x = self.pool1(x)
        #第三层 卷积层2
        x = self.conv2(x)
        #Relu激活
        x = self.ReLU(x)
        #第四层 池化层2
        x = self.pool2(x)
        #第五层 卷积层3
        x = self.conv3(x)
        #Relu激活
        x = self.ReLU(x)
        #第六层 卷积层4
        x = self.conv4(x)
        #Relu激活
        x = self.ReLU(x)
        #第七层 卷积层5
        x=self.conv5(x)
        #Relu激活
        x = self.ReLU(x)
        #第八层 最大池化层3
        x = self.pool3(x)
        #第九层 平展层
        x = self.flatten(x)
        #第十层 全连接层1
        x = self.fc1(x)
        #Relu激活
        x = self.ReLU(x)
        #Dropout操作
        x=F.dropout(x, p=0.5)
        #第十一层 全连接层2
        x = self.fc2(x)
        #Relu激活
        x = self.ReLU(x)
        #Dropout操作
        x=F.dropout(x, p=0.5)
        #第十二层 全连接层3
        x = self.fc3(x)
        return x
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlexNet().to(device)
    print(summary(model, (1, 227, 227)))
