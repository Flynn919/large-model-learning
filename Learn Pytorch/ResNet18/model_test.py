import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import FashionMNIST
import torch.utils.data as Data
from model import ResNet18
from torchvision.datasets import ImageFolder
from model_train import compute_dataset_mean_std
from PIL import Image
# 测试数据集加载函数
def test_val_data_process():
    #定义数据集路径 测试集
    ROOT_TEST = './data/test'
    # 自动计算归一化参数（使用前500张图片采样）
    dataset_mean, dataset_std = compute_dataset_mean_std(ROOT_TEST, sample_size=500)
    normalize = transforms.Normalize(mean=dataset_mean, std=dataset_std)
    #定义数据集转换格式
    test_transform = transforms.Compose([transforms.Resize(size=(224,224)),transforms.ToTensor(),normalize])
    #定义测试集数据加载器
    test_data=ImageFolder(root=ROOT_TEST,transform=test_transform)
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
            
from model import ResNet18
if __name__ == '__main__':
    model = ResNet18(num_classes=2)    
    model.load_state_dict(torch.load('./best_model/best_model.pth', weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=model.to(device)
    image=Image.open('./cat.0.jpg')
    ROOT_TEST = './data/test'
    dataset_mean, dataset_std = compute_dataset_mean_std(ROOT_TEST, sample_size=500)
    normalize = transforms.Normalize(mean=dataset_mean, std=dataset_std)
    #定义数据集转换格式
    test_transform = transforms.Compose([transforms.Resize(size=(224,224)),transforms.ToTensor(),normalize])
    image=test_transform(image)
    image=image.unsqueeze(0)
    classes = ['Cat','Dog']
    #print(image.shape)
    with torch.no_grad():
        model.eval()
        # 进行推理
        image=image.to(device)
        # 进行推理
        outputs = model(image)
        pre_label = torch.argmax(outputs, dim=1)
        result=pre_label.item()
        print(f'推理结果:{classes[result]}')