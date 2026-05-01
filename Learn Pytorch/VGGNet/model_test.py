import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import FashionMNIST
import torch.utils.data as Data
from model import GoogLeNet,Inception
# 测试数据集加载函数
def test_val_data_process():
    test_data = FashionMNIST(root='./data',
                 train=False, download=True,
                 transform=transforms.Compose([transforms.Resize(size=224),transforms.ToTensor()]))
    test_dataloader = Data.DataLoader(dataset=test_data, 
                    batch_size=10, 
                    shuffle=True,
                    num_workers=0)
    return test_dataloader  
#测试函数
def test_model_process(model,test_dataloader): 
    # 测试模型,有gpu则使用gpu,否则使用cpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    test_correct = 0.0
    total_test_num = 0
    with torch.no_grad():#测试时候,不计算梯度，只进行前向传播,计算准确率和损失值,不进行反向传播和参数更新
        for test_data_x, test_data_y in test_dataloader:#test_data_x是测试数据的特征, test_data_y是测试数据的标签, 每个batch的大小是10
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)
            model.eval()
            outputs = model(test_data_x)
            pre_label = torch.argmax(outputs, dim=1)
            total_test_num += pre_label.size(0)
            test_correct += torch.sum(pre_label == test_data_y)
    accuracy = test_correct.item() / total_test_num
    return accuracy 
            
if __name__ == '__main__':
    model = GoogLeNet(Inception)    
    model.load_state_dict(torch.load('./best_model/best_model.pth', weights_only=True))
    test_dataloader = test_val_data_process()
    #accuracy = test_model_process(model,test_dataloader)
    #print('测试准确率:',accuracy)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=model.to(device)
    classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    with torch.no_grad():
        for b_x,b_y in test_dataloader:
            b_x=b_x.to(device)
            b_y=b_y.to(device)
            #设置为验证模式
            model.eval()
            #进行推理
            outputs = model(b_x)
            pre_label = torch.argmax(outputs, dim=1)
            for i in range(len(pre_label)):
                result=pre_label[i].item()
                label=b_y[i].item()
                print(f'推理结果:{classes[result]},标签:{classes[label]}')
    
