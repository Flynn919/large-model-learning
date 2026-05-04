import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
import torch
import torch.nn as nn
import seaborn as sns
sns.set_style("whitegrid")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'

class BatchNormVisualizer:
    def __init__(self):
        # 模拟一个小的神经网络层
        self.weights = np.random.randn(2, 3) * 0.5
        self.bias = np.random.randn(3) * 0.1
        
        # 创建两个可训练的BN层
        self.bn_layer = nn.BatchNorm1d(3, affine=True)  # 有γ和β
        self.bn_no_affine = nn.BatchNorm1d(3, affine=False)  # 无γ和β
        
        # 保存历史数据用于可视化
        self.history = {
            'raw_inputs': [],
            'bn_outputs': [],
            'bn_no_affine_outputs': [],
            'gamma': [],
            'beta': [],
            'mean': [],
            'var': []
        }
        
    def forward_pass(self, input_data):
        """前向传播"""
        # 模拟线性层
        linear_output = np.dot(input_data, self.weights) + self.bias
        
        # 转换为torch tensor
        linear_tensor = torch.FloatTensor(linear_output)
        
        # BN前向传播
        bn_output = self.bn_layer(linear_tensor)
        bn_no_affine_output = self.bn_no_affine(linear_tensor)
        
        # 保存数据
        self.history['raw_inputs'].append(linear_output.copy())
        self.history['bn_outputs'].append(bn_output.detach().numpy().copy())
        self.history['bn_no_affine_outputs'].append(bn_no_affine_output.detach().numpy().copy())
        self.history['gamma'].append(self.bn_layer.weight.detach().numpy().copy())
        self.history['beta'].append(self.bn_layer.bias.detach().numpy().copy())
        
        # 获取当前batch的统计量
        if self.bn_layer.training:
            self.history['mean'].append(self.bn_layer.running_mean.numpy().copy())
            self.history['var'].append(self.bn_layer.running_var.numpy().copy())
        
        return bn_output.detach().numpy()
    
    def generate_data(self, batch_size=32, distribution_type='normal'):
        """生成不同分布的数据"""
        if distribution_type == 'normal':
            return np.random.randn(batch_size, 2)
        elif distribution_type == 'shifted':
            return np.random.randn(batch_size, 2) + 2.0
        elif distribution_type == 'scaled':
            return np.random.randn(batch_size, 2) * 2.0
        elif distribution_type == 'exp':
            return np.random.exponential(1.0, (batch_size, 2))
    
    def animate_bn_process(self, num_batches=30):
        """创建BN过程动画"""
        fig = plt.figure(figsize=(18, 10))
        
        # 创建子图
        ax1 = plt.subplot(2, 3, 1)
        ax2 = plt.subplot(2, 3, 2)
        ax3 = plt.subplot(2, 3, 3)
        ax4 = plt.subplot(2, 3, 4)
        ax5 = plt.subplot(2, 3, 5)
        ax6 = plt.subplot(2, 3, 6)
        
        # 清空历史
        self.history = {k: [] for k in self.history}
        
        def update(frame):
            # 每5个batch改变一次数据分布
            if frame % 5 == 0:
                dist_type = ['normal', 'shifted', 'scaled', 'exp'][(frame//5) % 4]
            else:
                dist_type = ['normal', 'shifted', 'scaled', 'exp'][(frame//5) % 4]
            
            # 生成数据并前向传播
            input_data = self.generate_data(distribution_type=dist_type)
            self.forward_pass(input_data)
            
            # 获取最新数据
            latest_idx = len(self.history['raw_inputs']) - 1
            
            if latest_idx < 1:
                return
            
            # 清空所有子图
            for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
                ax.clear()
            
            # 1. 原始输入分布
            ax1.hist(self.history['raw_inputs'][latest_idx].flatten(), 
                    bins=30, alpha=0.7, color='blue', density=True)
            ax1.set_title(f'原始输入分布 (Batch {frame+1})')
            ax1.set_xlabel('值')
            ax1.set_ylabel('频率')
            ax1.set_xlim(-8, 8)
            
            # 计算并显示统计量
            raw_data = self.history['raw_inputs'][latest_idx].flatten()
            raw_mean = np.mean(raw_data)
            raw_std = np.std(raw_data)
            ax1.axvline(raw_mean, color='red', linestyle='--', label=f'均值={raw_mean:.2f}')
            ax1.legend()
            
            # 2. BN后分布（无γβ）
            bn_no_affine_data = self.history['bn_no_affine_outputs'][latest_idx].flatten()
            ax2.hist(bn_no_affine_data, bins=30, alpha=0.7, color='green', density=True)
            ax2.set_title('BN后分布（无γβ）')
            ax2.set_xlabel('值')
            ax2.set_ylabel('频率')
            ax2.set_xlim(-4, 4)
            
            bn_mean = np.mean(bn_no_affine_data)
            bn_std = np.std(bn_no_affine_data)
            ax2.axvline(bn_mean, color='red', linestyle='--', label=f'均值={bn_mean:.2f}\n标准差={bn_std:.2f}')
            ax2.legend()
            
            # 3. BN后分布（有γβ）
            bn_data = self.history['bn_outputs'][latest_idx].flatten()
            ax3.hist(bn_data, bins=30, alpha=0.7, color='orange', density=True)
            ax3.set_title('BN后分布（有γβ）')
            ax3.set_xlabel('值')
            ax3.set_ylabel('频率')
            ax3.set_xlim(-4, 4)
            
            bn_full_mean = np.mean(bn_data)
            bn_full_std = np.std(bn_data)
            ax3.axvline(bn_full_mean, color='red', linestyle='--', 
                       label=f'均值={bn_full_mean:.2f}\n标准差={bn_full_std:.2f}')
            ax3.legend()
            
            # 4. γ和β的变化
            if len(self.history['gamma']) > 0:
                gamma_history = np.array(self.history['gamma'])
                beta_history = np.array(self.history['beta'])
                
                ax4.plot(range(len(gamma_history)), gamma_history[:, 0], 'b-', label=r'$\gamma_1$', linewidth=2)
                ax4.plot(range(len(gamma_history)), gamma_history[:, 1], 'g-', label=r'$\gamma_2$', linewidth=2)
                ax4.plot(range(len(gamma_history)), gamma_history[:, 2], 'r-', label=r'$\gamma_3$', linewidth=2)
                ax4.set_title('γ参数变化')
                ax4.set_xlabel('Batch')
                ax4.set_ylabel('γ值')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
                
                ax5.plot(range(len(beta_history)), beta_history[:, 0], 'b-', label=r'$\beta_1$', linewidth=2)
                ax5.plot(range(len(beta_history)), beta_history[:, 1], 'g-', label=r'$\beta_2$', linewidth=2)
                ax5.plot(range(len(beta_history)), beta_history[:, 2], 'r-', label=r'$\beta_3$', linewidth=2)
                ax5.set_title('β参数变化')
                ax5.set_xlabel('Batch')
                ax5.set_ylabel('β值')
                ax5.legend()
                ax5.grid(True, alpha=0.3)
            
            # 6. 三个分布对比
            bins = np.linspace(-5, 5, 50)
            ax6.hist(raw_data, bins=bins, alpha=0.5, label='原始', density=True, color='blue')
            ax6.hist(bn_no_affine_data, bins=bins, alpha=0.5, label='BN(无γβ)', density=True, color='green')
            ax6.hist(bn_data, bins=bins, alpha=0.5, label='BN(有γβ)', density=True, color='orange')
            ax6.set_title('分布对比')
            ax6.set_xlabel('值')
            ax6.set_ylabel('密度')
            ax6.legend()
            
            plt.tight_layout()
        
        # 创建动画
        anim = FuncAnimation(fig, update, frames=num_batches, interval=800, repeat=False)
        plt.close()
        
        return HTML(anim.to_jshtml())
    
    def compare_training_effect(self, num_epochs=100):
        """比较有BN和无BN的训练效果"""
        # 重置模型
        class SimpleNet(nn.Module):
            def __init__(self, with_bn=True):
                super().__init__()
                self.with_bn = with_bn
                self.fc1 = nn.Linear(2, 10)
                self.fc2 = nn.Linear(10, 1)
                if with_bn:
                    self.bn = nn.BatchNorm1d(10)
                self.relu = nn.ReLU()
                self.sigmoid = nn.Sigmoid()
                
            def forward(self, x):
                x = self.fc1(x)
                if self.with_bn:
                    x = self.bn(x)
                x = self.relu(x)
                x = self.fc2(x)
                return x
        
        # 创建两个网络
        net_with_bn = SimpleNet(with_bn=True)
        net_without_bn = SimpleNet(with_bn=False)
        
        # 相同的优化器
        optimizer1 = torch.optim.SGD(net_with_bn.parameters(), lr=0.01)
        optimizer2 = torch.optim.SGD(net_without_bn.parameters(), lr=0.01)
        criterion = nn.MSELoss()
        
        # 训练记录
        losses_with_bn = []
        losses_without_bn = []
        
        # 生成训练数据
        X = torch.randn(1000, 2)
        y = (X[:, 0] + X[:, 1]).unsqueeze(1)  # 简单线性关系
        
        for epoch in range(num_epochs):
            # 有BN的训练
            optimizer1.zero_grad()
            pred1 = net_with_bn(X)
            loss1 = criterion(pred1, y)
            loss1.backward()
            optimizer1.step()
            losses_with_bn.append(loss1.item())
            
            # 无BN的训练
            optimizer2.zero_grad()
            pred2 = net_without_bn(X)
            loss2 = criterion(pred2, y)
            loss2.backward()
            optimizer2.step()
            losses_without_bn.append(loss2.item())
        
        # 绘制训练曲线
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 训练损失对比
        axes[0].plot(losses_with_bn, 'b-', label='BN(有BN)', linewidth=2)
        axes[0].plot(losses_without_bn, 'r-', label='无BN', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('训练损失对比')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 梯度分布对比
        def get_grad_dist(net):
            grads = []
            for param in net.parameters():
                if param.grad is not None:
                    grads.append(param.grad.flatten().detach().numpy())
            return np.concatenate(grads) if grads else np.array([])
        
        grads_bn = get_grad_dist(net_with_bn)
        grads_no_bn = get_grad_dist(net_without_bn)
        
        axes[1].hist(grads_bn, bins=50, alpha=0.5, label='有BN', density=True, color='blue')
        axes[1].hist(grads_no_bn, bins=50, alpha=0.5, label='无BN', density=True, color='red')
        axes[1].set_xlabel('梯度值')
        axes[1].set_ylabel('密度')
        axes[1].set_title('梯度分布对比')
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()
        
        return losses_with_bn, losses_without_bn

# 使用示例
if __name__ == "__main__":
    # 创建可视化器
    visualizer = BatchNormVisualizer()
    
    print("=" * 60)
    print("Batch Normalization 可视化演示")
    print("=" * 60)
    print("\n1. 首先展示BN的动态过程（数据分布会变化）...")
    
    # 运行动画
    anim_html = visualizer.animate_bn_process(num_batches=20)
    print("动画生成中...")
    
    # 在Jupyter中可以直接显示
    # display(anim_html)
    
    # 如果不在Jupyter中，可以保存为视频
    # anim.save('batch_norm_visualization.mp4', writer='ffmpeg')
    
    print("\n2. 比较有BN和无BN的训练效果...")
    losses_bn, losses_no_bn = visualizer.compare_training_effect(num_epochs=50)
    
    print("\n3. 解释说明：")
    print("""
    观察结果：
    1. 原始输入的分布会发生变化（模拟内部协变量偏移）
    2. 无γβ的BN强制将分布标准化为N(0,1)
    3. 有γβ的BN允许网络自己调整分布的均值和方差
    4. γ和β参数会随着训练而学习
    5. 有BN的网络通常训练更快、更稳定
    """)