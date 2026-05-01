from torch.utils.data import random_split
from torchvision.datasets import FashionMNIST
import numpy as np
from torchvision import transforms
import torch.utils.data as Data
import matplotlib.pyplot as plt
from model import GoogLeNet,Inception
from torchsummary import summary
import torch
import torch.nn as nn
import copy
import time
import pandas as pd
from tqdm import tqdm
#加载数据集
def train_val_data_process():
    train_data = FashionMNIST(root='./data',
                    train=True, download=True,
                    transform=transforms.Compose([transforms.Resize(size=224),transforms.ToTensor()]))
    train_data,val_data =Data.random_split(train_data, [round(0.8*len(train_data)),round(0.2*len(train_data))])
    train_loader = Data.DataLoader(dataset=train_data, batch_size=32, shuffle=True,num_workers=2)
    val_loader = Data.DataLoader(dataset=val_data, batch_size=32, shuffle=False,num_workers=2)
    return train_loader,val_loader  
#训练模型
def train_model_process(model,train_loader,val_loader,num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 定义优化器 这里使用 Adam 优化器，学习率为 0.001
    #Adam 优化器是一种基于梯度的优化器，它同时考虑了当前梯度和历史梯度，以实现更快的收敛速度
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 定义损失函数 这里使用交叉熵损失函数
    criterion = nn.CrossEntropyLoss()
    # 将模型移动到指定设备
    model=model.to(device)
    # 定义最佳模型参数
    best_model_wts=copy.deepcopy(model.state_dict())
    # 定义最佳验证准确率
    best_acc=0.0
    # 定义训练损失列表
    train_loss_all=[]
    # 定义验证损失列表
    val_loss_all=[]
    # 定义验证准确率列表
    val_acc_all=[]
    # 定义训练准确率列表
    train_acc_all=[]
    # 定义训练开始时间
    since=time.time()
    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch,num_epochs-1))
        print("-"*10)
        #模型参数初始化
        train_loss=0.0
        train_acc=0.0
        val_loss=0.0
        val_acc=0.0
        # 定义训练样本数
        train_num=0
        # 定义验证样本数
        val_num=0   
        # 遍历训练数据加载器，获取批次数据和标签
        for step,(b_x,b_y) in enumerate(tqdm(train_loader, desc="Training", leave=False)):
            # 将输入移动到指定设备
            b_x=b_x.to(device)
            b_y=b_y.to(device)
            # 训练模式
            model.train()
            output=model(b_x)
            #查找输出中概率最大的类别索引
            pre_lab=torch.argmax(output,dim=1)
            #计算每一个batch的损失
            loss=criterion(output,b_y)
            #梯度初始化为0
            optimizer.zero_grad()
            #反向传播
            loss.backward()
            #更新参数
            optimizer.step()
            #累加训练损失
            train_loss+=loss.item()*b_x.size(0)
            #累加训练准确率
            train_acc+=torch.sum(pre_lab==b_y).item()
            #累加训练样本数
            train_num+=b_x.size(0)
        for step,(b_x,b_y) in enumerate(tqdm(val_loader, desc="Validating", leave=False)):
            b_x=b_x.to(device)
            b_y=b_y.to(device)
            model.eval()
            output=model(b_x)
            #查找输出中概率最大的类别索引
            pre_lab=torch.argmax(output,dim=1)
            #计算每一个batch的损失
            loss=criterion(output,b_y)
            #累加验证损失
            val_loss+=loss.item()*b_x.size(0)
            #累加验证准确率
            val_acc+=torch.sum(pre_lab==b_y).item()
            #累加验证样本数
            val_num+=b_x.size(0)
        # 计算训练损失和准确率
        train_loss_avg=train_loss/train_num
        # 计算训练准确率
        # 因为准确率是整数，所以需要转换为双精度浮点数
        train_acc_avg=train_acc/train_num
        # 计算验证损失和准确率
        val_loss_avg=val_loss/val_num
        # 计算验证准确率
        val_acc_avg=val_acc/val_num
        train_loss_all.append(train_loss_avg)
        train_acc_all.append(train_acc_avg)
        val_loss_all.append(val_loss_avg)
        val_acc_all.append(val_acc_avg)
        print("{}Train Loss: {:.4f}, Train Acc: {:.4f}".format(epoch,train_loss_avg,train_acc_avg))
        print("{}Val Loss: {:.4f}, Val Acc: {:.4f}".format(epoch,val_loss_avg,val_acc_avg))
        if val_acc_avg>best_acc:
            best_acc=val_acc_avg
            best_model_wts=copy.deepcopy(model.state_dict())
        time_use=time.time()-since
        print("训练与验证时间: {:.0f}m{:.0f}s".format(time_use//60,time_use%60))
        print("-"*10)
    torch.save(best_model_wts,"./best_model/best_model.pth")
    train_process=pd.DataFrame({"Epoch":range(num_epochs),
                "Train Loss":train_loss_all,
                "Train Acc":train_acc_all,
                "Val Loss":val_loss_all,
                "Val Acc":val_acc_all})
    return train_process
def matplot_acc_loss(train_process):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(train_process["Epoch"],train_process["Train Loss"],'ro-',label="Train Loss")
    plt.plot(train_process["Epoch"],train_process["Val Loss"],'bs-',label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(train_process["Epoch"],train_process["Train Acc"],'ro-',label="Train Acc")
    plt.plot(train_process["Epoch"],train_process["Val Acc"],'bs-',label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Acc")
    plt.legend()
    plt.show()
    
if __name__=="__main__":    
    GoogLeNet=GoogLeNet(Inception)
    train_dataloader,val_dataloader=train_val_data_process()
    train_process=train_model_process(GoogLeNet,train_dataloader,val_dataloader,4)
    matplot_acc_loss(train_process)


    
 
