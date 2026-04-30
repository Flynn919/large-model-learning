from torchvision.datasets import FashionMNIST
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
train_dataset = FashionMNIST(root='./LeNet/data', train=True, download=True, transform=transforms.Compose([transforms.Resize(size=28),transforms.ToTensor()]))
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
for step,(b_x,b_y) in enumerate(train_loader):
  if step>0:
    break
#将张量转换为 numpy 数组
batch_x=b_x.squeeze().numpy()
#将张量转换为 numpy 数组
batch_y=b_y.numpy()
#获取类别标签
class_label=train_dataset.classes
#打印类别标签
#print(class_label)
print(batch_x.shape)
#可视化一个批次的图像和类别标签
plt.figure(figsize=(12,5))
for i in np.arange(len(batch_y)):
  plt.subplot(4,16,i+1)
  plt.imshow(batch_x[i,:,:],cmap=plt.cm.gray)
  plt.title(class_label[batch_y[i]],size=10)
  plt.axis('off')
  plt.subplots_adjust(wspace=0.05)
plt.show()
