import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchsummary import summary
"""
    LeNet-5 模型
    该模型由 1 个卷积层、2 个全连接层组成。
    每个卷积层后跟一个 ReLU 激活函数，每个全连接层后跟一个 ReLU 激活函数。
    最后一个全连接层输出 10 个类别，每个类别对应一个概率。
"""
class LeNet5(nn.Module):
    def __init__(self):
        # super() 调用父类 nn.Module 的构造函数，初始化 PyTorch 模块的基础功能
        super(LeNet5, self).__init__()
        # 定义模型的层
        # 卷积层 1
        # 输入通道 1，输出通道 6，卷积核大小 5
        # 5x5 卷积核，步长 1，填充 2
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5,padding=2)
        #激活函数 Sigmoid
        self.sig=nn.Sigmoid()
        # 池化层 1
        # 2x2 池化核，步长 2
        # 平均池化
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        # 卷积层 2
        # 输入通道 6，输出通道 16，卷积核大小 5
        # 5x5 卷积核，步长 1，填充 2
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, padding=0)
        # 池化层 2
        # 2x2 池化核，步长 2
        # 平均池化
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 展平层
        # 将 16x5x5 的输出展平为 16*5*5 个元素的向量
        self.flatten = nn.Flatten()
        # 全连接层 1
        # 输入 16*5*5 个元素的向量，输出 120 个元素的向量
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        # 全连接层 2
        # 输入 120 个元素的向量，输出 84 个元素的向量
        self.fc2 = nn.Linear(120, 84)
        # 全连接层 3
        # 输入 84 个元素的向量，输出 10 个元素的向量
        self.fc3 = nn.Linear(84, 10)
    def forward(self, x):
        # 前向传播
        # 输入 1x28x28 的图像，输出 10 个类别
        x=self.conv1(x)
        x=self.sig(x)
        x=self.pool(x)
        x=self.conv2(x)
        x=self.sig(x)
        x=self.pool2(x)
        x=self.flatten(x)
        x=self.fc1(x)
        x=self.fc2(x)
        x=self.fc3(x)
        return x
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeNet5().to(device)
    print(summary(model, (1, 28, 28)))
