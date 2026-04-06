import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.animation as animation
import tensorflow as tf
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')
# 创建输出目录
OUTPUT_DIR = "Linear_Regression"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"输出目录: {OUTPUT_DIR}")
# 修复字体问题
import matplotlib
matplotlib.rcParams['axes.unicode_minus'] = False  
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  
plt.rcParams['font.family'] = 'sans-serif'

# 固定随机种子，保证结果可复现
np.random.seed(42)
tf.random.set_seed(42)

# 预测函数
def predict(weight, bias, X):
    """线性预测"""
    X_np = np.asarray(X, dtype=np.float32)
    y_hat = weight * X_np + bias
    return y_hat
# 损失函数 (MSE)
def cost_function(X, y, w, b):
    """计算均方误差损失"""
    X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
    y_tf = tf.convert_to_tensor(y, dtype=tf.float32)
    y_hat = w * X_tf + b
    cost = tf.reduce_mean(tf.square(y_hat - y_tf))
    return float(cost.numpy())
# 归一化函数
def scaler(train, test):
    """Min-Max归一化"""
    min_ = train.min(axis=0)
    max_ = train.max(axis=0)
    gap = max_ - min_
    gap[gap == 0] = 1
    train_scaled = (train - min_) / gap
    test_scaled = (test - min_) / gap
    return train_scaled, test_scaled

# 梯度下降实现
def gradient_descent(X, y, w, b, lr, iterations):
    """使用 TensorFlow 自动求导的梯度下降优化"""
    X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
    y_tf = tf.convert_to_tensor(y, dtype=tf.float32)

    w_var = tf.Variable(float(w), dtype=tf.float32)
    b_var = tf.Variable(float(b), dtype=tf.float32)
    optimizer = tf.keras.optimizers.SGD(learning_rate=lr)

    l_history = np.zeros(iterations)
    w_history = np.zeros(iterations)
    b_history = np.zeros(iterations)
    
    for i in range(iterations):
        with tf.GradientTape() as tape:
            y_hat = w_var * X_tf + b_var
            loss = tf.reduce_mean(tf.square(y_hat - y_tf))

        grad_w, grad_b = tape.gradient(loss, [w_var, b_var])
        optimizer.apply_gradients([(grad_w, w_var), (grad_b, b_var)])

        l_history[i] = cost_function(X_tf, y_tf, w_var, b_var)
        w_history[i] = float(w_var.numpy())
        b_history[i] = float(b_var.numpy())
    
    return l_history, w_history, b_history

# 调用梯度下降的线性回归
def linear_regression(X, y, weight, bias, alpha, iterations_):
    """线性回归训练"""
    loss_history, weight_history, bias_history = gradient_descent(
        X, y, weight, bias, alpha, iterations_
    )
    print(f"训练最终损失: {loss_history[-1]:.6f}")
    y_pred = predict(weight_history[-1], bias_history[-1], X)
    training_acc = 100 - np.mean(np.abs((y_pred - y) / (y + 1e-8))) * 100
    print(f"线性回归训练准确率: {training_acc:.2f}%")
    return loss_history, weight_history, bias_history

def save_animation(fig, anim, filename='animation.gif', fps=10):
    """保存动画的辅助函数"""
    try:
        from matplotlib.animation import PillowWriter
        writer = PillowWriter(fps=fps)
        filepath = os.path.join(OUTPUT_DIR, filename)
        anim.save(filepath, writer=writer)
        print(f"动画已保存为 {filepath}")
        return True
    except ImportError:
        print("Pillow 未安装，跳过动画保存...")
        return False
    except Exception as e:
        print(f"保存动画时出错: {e}")
        return False

def main():
    print("=" * 50)
    print("线性回归脚本")
    print("=" * 50)
    print(f"输出文件将保存到: {OUTPUT_DIR}/")
    
    # 1. 加载数据
    try:
        # 尝试不同的路径
        data_paths = [
            'Linear Regression‌/advertising.csv',
            'advertising.csv',
            './advertising.csv',
            '../advertising.csv',
            os.path.join(OUTPUT_DIR, 'advertising.csv')
        ]
        
        df_ads = None
        for path in data_paths:
            try:
                df_ads = pd.read_csv(path)
                print(f"成功加载数据: {path}")
                break
            except Exception as e:
                continue
        
        if df_ads is None:
            print("错误: 无法找到数据文件!")
            print("请确保广告数据文件存在。")
            print("尝试从以下位置之一加载:")
            for path in data_paths:
                print(f"  - {path}")
            
            # 如果找不到数据，创建示例数据
            print("\n创建示例数据...")
            np.random.seed(42)
            n_samples = 200
            wechat_ads = np.random.uniform(0, 100, n_samples)
            sales = 2.5 * wechat_ads + 10 + np.random.normal(0, 15, n_samples)
            df_ads = pd.DataFrame({'wechat': wechat_ads, 'sales': sales})
            
            # 保存示例数据
            example_path = os.path.join(OUTPUT_DIR, 'advertising_example.csv')
            df_ads.to_csv(example_path, index=False)
            print(f"示例数据已保存到: {example_path}")
            
    except Exception as e:
        print(f"加载数据时出错: {e}")
        return
    
    # 检查数据
    print(f"\n数据形状: {df_ads.shape}")
    print("\n数据预览:")
    print(df_ads.head())
    print("\n数据统计信息:")
    print(df_ads.describe())
    
    # 2. 准备数据
    X = np.array(df_ads['wechat']).reshape(-1, 1)
    y = np.array(df_ads['sales']).reshape(-1, 1)
    
    # 3. 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    
    # 4. 归一化
    X_train_scaled, X_test_scaled = scaler(
        X_train.astype(float), 
        X_test.astype(float)
    )
    y_train_scaled, y_test_scaled = scaler(
        y_train.astype(float), 
        y_test.astype(float)
    )
    
    # 5. 可视化原始数据
    print("\n显示原始数据散点图...")
    plt.figure(figsize=(10, 6))
    plt.plot(X_train_scaled, y_train_scaled, 'r.', label='Training Data', markersize=8)
    plt.plot(X_test_scaled, y_test_scaled, 'gx', label='Test Data', markersize=8)
    plt.xlabel('WeChat Ads (Normalized)')
    plt.ylabel('Sales (Normalized)')
    plt.title('Relationship between Ads and Sales')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    scatter_path = os.path.join(OUTPUT_DIR, '01_data_scatter.png')
    plt.savefig(scatter_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {scatter_path}")
    plt.show()
    
    # 6. 初始化参数
    iterations = 500
    alpha = 0.5
    weight = -5
    bias = 3
    
    initial_cost = cost_function(X_train_scaled, y_train_scaled, weight, bias)
    print(f'\n初始参数: weight={weight}, bias={bias}')
    print(f'初始损失: {initial_cost:.6f}')
    
    # 7. 绘制初始假设
    print("\n显示初始假设函数...")
    plt.figure(figsize=(10, 6))
    plt.plot(X_train_scaled, y_train_scaled, 'r.', label='Training Data', markersize=8)
    
    line_X = np.linspace(X_train_scaled.min(), X_train_scaled.max(), 100)
    line_y = weight * line_X + bias
    plt.plot(line_X, line_y, 'b--', linewidth=2, label='Initial Hypothesis')
    
    plt.xlabel('WeChat Ads (Normalized)')
    plt.ylabel('Sales (Normalized)')
    plt.title('Initial Hypothesis Function')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    init_hyp_path = os.path.join(OUTPUT_DIR, '02_initial_hypothesis.png')
    plt.savefig(init_hyp_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {init_hyp_path}")
    plt.show()
    
    # 8. 训练模型
    print("\n开始训练...")
    loss_history, weight_history, bias_history = linear_regression(
        X_train_scaled, y_train_scaled, weight, bias, alpha, iterations
    )
    
    # 9. 绘制损失曲线
    print("\n显示损失曲线...")
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, 'g-', linewidth=2, label='Training Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss (MSE)')
    plt.title('Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # 对数坐标，更清楚显示下降
    plt.tight_layout()
    
    # 保存图片
    loss_curve_path = os.path.join(OUTPUT_DIR, '03_loss_curve.png')
    plt.savefig(loss_curve_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {loss_curve_path}")
    plt.show()
    
    # 10. 绘制最终拟合结果
    print("\n显示最终拟合结果...")
    plt.figure(figsize=(10, 6))
    plt.plot(X_train_scaled, y_train_scaled, 'r.', label='Training Data', markersize=8)
    plt.plot(X_test_scaled, y_test_scaled, 'gx', label='Test Data', markersize=8)
    
    line_X = np.linspace(X_train_scaled.min(), X_train_scaled.max(), 100)
    line_y = weight_history[-1] * line_X + bias_history[-1]
    plt.plot(line_X, line_y, 'b-', linewidth=2, label='Final Fit')
    
    plt.xlabel('WeChat Ads (Normalized)')
    plt.ylabel('Sales (Normalized)')
    plt.title('Linear Regression Fit Result')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    final_fit_path = os.path.join(OUTPUT_DIR, '04_final_fit.png')
    plt.savefig(final_fit_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {final_fit_path}")
    plt.show()
    
    # 11. 测试集性能
    test_loss = cost_function(X_test_scaled, y_test_scaled, 
                             weight_history[-1], bias_history[-1])
    print(f'\n测试集损失: {test_loss:.6f}')
    
    # 12. 训练和测试损失对比
    print("\n计算测试集损失曲线...")
    loss_test, _, _ = gradient_descent(
        X_test_scaled, y_test_scaled, weight, bias, alpha, iterations
    )
    
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, 'g-', linewidth=2, label='Training Loss')
    plt.plot(loss_test, 'r-', linewidth=2, label='Test Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss (MSE)')
    plt.title('Training vs Test Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    
    # 保存图片
    train_test_path = os.path.join(OUTPUT_DIR, '05_train_test_loss.png')
    plt.savefig(train_test_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {train_test_path}")
    plt.show()
    
    # 13. 创建动画（可选）- 修复动画错误
    print("\n创建训练过程动画...")
    try:
        # 确保有足够的数据
        n_frames = len(weight_history)
        if n_frames < 2:
            print("训练历史数据不足，跳过动画...")
        else:
            # 为动画准备数据
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 左图：数据与拟合
            ax1.plot(X_train_scaled, y_train_scaled, 'r.', markersize=6, label='Training Data')
            ax1.set_xlim(X_train_scaled.min() - 0.1, X_train_scaled.max() + 0.1)
            ax1.set_ylim(y_train_scaled.min() - 0.1, y_train_scaled.max() + 0.1)
            ax1.grid(True, alpha=0.3)
            ax1.set_xlabel("WeChat Ads (Normalized)")
            ax1.set_ylabel("Sales (Normalized)")
            ax1.set_title("Linear Regression Fitting Process")
            ax1.legend()
            
            # 初始化线条对象
            line, = ax1.plot([], [], 'b-', linewidth=2, label='Current Fit')
            annotation = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, 
                                 fontsize=10, color='green', va='top')
            
            # 右图：参数轨迹
            # 计算损失等高线
            theta0_vals = np.linspace(-2, 3, 100)
            theta1_vals = np.linspace(-3, 3, 100)
            J_vals = np.zeros((theta0_vals.size, theta1_vals.size))
            
            for i, bias_val in enumerate(theta0_vals):
                for j, weight_val in enumerate(theta1_vals):
                    J_vals[i, j] = cost_function(X_train_scaled, y_train_scaled, 
                                                 weight_val, bias_val)
            
            J_vals = J_vals.T
            B, W = np.meshgrid(theta0_vals, theta1_vals)
            
            contour = ax2.contourf(B, W, J_vals, levels=50, cmap='viridis')
            plt.colorbar(contour, ax=ax2)
            ax2.set_xlabel('Bias (intercept)')
            ax2.set_ylabel('Weight (slope)')
            ax2.set_title('Loss Contour and Parameter Trajectory')
            
            # 初始化轨迹和点
            track, = ax2.plot([], [], 'r-', linewidth=1, alpha=0.7)
            point, = ax2.plot([], [], 'ro', markersize=6)
            
            plt.tight_layout()
            
            def init():
                line.set_data([], [])
                track.set_data([], [])
                point.set_data([], [])
                annotation.set_text('')
                return line, track, point, annotation
            
            def update(frame_idx):
                # 确保frame_idx在有效范围内
                idx = min(frame_idx, n_frames - 1)
                
                # 更新拟合线
                fit_X = np.linspace(X_train_scaled.min(), X_train_scaled.max(), 100)
                fit_y = bias_history[idx] + weight_history[idx] * fit_X
                line.set_data(fit_X, fit_y)
                
                # 更新参数轨迹 - 修复：确保传递列表
                track_x = bias_history[:idx+1]
                track_y = weight_history[:idx+1]
                track.set_data(track_x, track_y)
                
                # 更新当前点 - 修复：确保传递列表
                point.set_data([bias_history[idx]], [weight_history[idx]])
                
                annotation.set_text(f'Iteration: {idx}\nLoss: {loss_history[idx]:.4f}\n'
                                  f'Weight: {weight_history[idx]:.3f}\n'
                                  f'Bias: {bias_history[idx]:.3f}')
                
                return line, track, point, annotation
            
            # 创建动画 - 减少帧数以加快速度
            anim_frames = min(n_frames, 100)  # 最多100帧
            
            # 创建帧索引列表
            frames = list(range(0, anim_frames, max(1, anim_frames//100)))
            
            anim = animation.FuncAnimation(
                fig, update, init_func=init,
                frames=frames,
                interval=100,  # 100毫秒每帧
                blit=False,
                repeat=False
            )
            
            # 保存动画
            anim_path = os.path.join(OUTPUT_DIR, '06_linear_regression_training.gif')
            saved = save_animation(fig, anim, '06_linear_regression_training.gif', fps=10)
            
            if saved:
                print(f"动画已保存: {anim_path}")
                
                # 在 Windows 上尝试打开
                try:
                    if os.name == 'nt' and os.path.exists(anim_path):
                        os.startfile(anim_path)
                except:
                    pass
            
            # 显示动画
            plt.show()
            
    except Exception as e:
        print(f"创建动画时出错: {e}")
        import traceback
        traceback.print_exc()
        print("跳过动画部分...")
    
    # 14. 参数轨迹图
    print("\n显示参数轨迹图...")
    plt.figure(figsize=(10, 6))
    plt.plot(bias_history, weight_history, 'b-', linewidth=1, alpha=0.7, label='Parameter Trajectory')
    plt.plot([bias_history[0]], [weight_history[0]], 'go', markersize=10, label='Start')
    plt.plot([bias_history[-1]], [weight_history[-1]], 'r*', markersize=15, label='End')
    plt.xlabel('Bias (intercept)')
    plt.ylabel('Weight (slope)')
    plt.title('Parameter Optimization Trajectory')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    param_path = os.path.join(OUTPUT_DIR, '07_parameter_trajectory.png')
    plt.savefig(param_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {param_path}")
    plt.show()
    
    # 15. 损失和参数变化图
    print("\n显示损失和参数变化图...")
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    
    # 损失曲线
    axes[0].plot(loss_history, 'b-', linewidth=2)
    axes[0].set_xlabel('Iterations')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curve')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    # 权重变化
    axes[1].plot(weight_history, 'g-', linewidth=2)
    axes[1].set_xlabel('Iterations')
    axes[1].set_ylabel('Weight')
    axes[1].set_title('Weight Convergence')
    axes[1].grid(True, alpha=0.3)
    
    # 偏置变化
    axes[2].plot(bias_history, 'r-', linewidth=2)
    axes[2].set_xlabel('Iterations')
    axes[2].set_ylabel('Bias')
    axes[2].set_title('Bias Convergence')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    convergence_path = os.path.join(OUTPUT_DIR, '08_convergence_plots.png')
    plt.savefig(convergence_path, dpi=100, bbox_inches='tight')
    print(f"图表已保存: {convergence_path}")
    plt.show()
    
    # 16. 保存训练结果
    print("\n保存训练结果...")
    
    # 保存模型参数
    params_df = pd.DataFrame({
        'iteration': range(len(weight_history)),
        'weight': weight_history.flatten(),
        'bias': bias_history.flatten(),
        'loss': loss_history.flatten()
    })
    params_path = os.path.join(OUTPUT_DIR, '09_parameters_history.csv')
    params_df.to_csv(params_path, index=False)
    print(f"参数历史已保存: {params_path}")
    
    # 保存最终模型
    final_params = pd.DataFrame({
        'parameter': ['weight', 'bias', 'final_train_loss', 'final_test_loss'],
        'value': [weight_history[-1], bias_history[-1], loss_history[-1], test_loss]
    })
    model_path = os.path.join(OUTPUT_DIR, '10_final_model.csv')
    final_params.to_csv(model_path, index=False)
    print(f"最终模型已保存: {model_path}")
    
    # 生成训练结果报告
    report = f"""Linear Regression Training Report
{'='*50}

Dataset Information:
- Total samples: {len(df_ads)}
- Training set size: {X_train.shape[0]}
- Test set size: {X_test.shape[0]}

Training Parameters:
- Iterations: {iterations}
- Learning rate: {alpha}
- Initial weight: {weight}
- Initial bias: {bias}

Training Results:
- Final weight: {weight_history[-1]:.6f}
- Final bias: {bias_history[-1]:.6f}
- Final training loss: {loss_history[-1]:.6f}
- Final test loss: {test_loss:.6f}
- Training accuracy: {100 - np.mean(np.abs((predict(weight_history[-1], bias_history[-1], X_train_scaled) - y_train_scaled) / (y_train_scaled + 1e-8))) * 100:.2f}%

Loss Reduction:
- Initial loss: {loss_history[0]:.6f}
- Final loss: {loss_history[-1]:.6f}
- Reduction: {((loss_history[0] - loss_history[-1]) / (loss_history[0] + 1e-12) * 100):.2f}%

Generated Files:
1. 01_data_scatter.png - Data scatter plot
2. 02_initial_hypothesis.png - Initial hypothesis
3. 03_loss_curve.png - Loss curve
4. 04_final_fit.png - Final fitting result
5. 05_train_test_loss.png - Training vs test loss
6. 06_linear_regression_training.gif - Training animation
7. 07_parameter_trajectory.png - Parameter trajectory
8. 08_convergence_plots.png - Convergence plots
9. 09_parameters_history.csv - Parameter history
10. 10_final_model.csv - Final model parameters

All files saved to: {OUTPUT_DIR}/
{'='*50}
Training Completed!
{'='*50}
"""
    
    # 保存报告
    report_path = os.path.join(OUTPUT_DIR, '11_training_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"训练报告已保存: {report_path}")
    
    # 打印报告
    print(report)
    
    # 打印生成的文件列表
    print("\nGenerated Files List:")
    print("-" * 40)
    files = os.listdir(OUTPUT_DIR)
    for i, file in enumerate(sorted(files), 1):
        file_path = os.path.join(OUTPUT_DIR, file)
        if os.path.isfile(file_path):
            file_size = os.path.getsize(file_path) / 1024  # KB
            print(f"{i:2d}. {file:<35} {file_size:.1f} KB")

if __name__ == '__main__':
    main()