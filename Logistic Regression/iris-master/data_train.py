from data_preprocess import data_process
import numpy as np
import matplotlib.pyplot as plt


def h_theta(X, w):
    # w -> (5,1), X -> (90,5), result -> (90,1)
    temp_res = X @ w
    res = 1 / (1 + np.exp(-temp_res))
    return res


def plot_decision_boundary(wt, X, y, feature_idx=(1, 2)):
    """绘制二维决策边界,X需要包含偏置列。"""
    f1, f2 = feature_idx

    x1_min, x1_max = X[:, f1].min() - 0.5, X[:, f1].max() + 0.5
    x2_min, x2_max = X[:, f2].min() - 0.5, X[:, f2].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x1_min, x1_max, 300),
        np.linspace(x2_min, x2_max, 300),
    )

    grid = np.zeros((xx.size, X.shape[1]))
    grid[:, 0] = 1.0  # 偏置项
    grid[:, f1] = xx.ravel()
    grid[:, f2] = yy.ravel()

    scores = grid @ wt.T
    z = np.argmax(scores, axis=1).reshape(xx.shape)

    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, z, alpha=0.25, cmap='viridis')
    scatter = plt.scatter(
        X[:, f1],
        X[:, f2],
        c=y.reshape(-1),
        cmap='viridis',
        edgecolors='k',
        s=45,
    )
    plt.xlabel('Petal Length (standardized)')
    plt.ylabel('Petal Width (standardized)')
    plt.title('Iris Decision Boundary (Petal Length vs Petal Width)')
    plt.grid(alpha=0.3)
    plt.legend(*scatter.legend_elements(), title='Class')
    plt.tight_layout()
    plt.savefig('Logistic Regression/iris-master/decision_boundary_petal.png', dpi=150)
    print('决策边界图已保存: Logistic Regression/iris-master/decision_boundary_petal.png')
    plt.show()


def train():
    X1, y1, X2, y2, X3, y3 = data_process()  # 读取相关矩阵

    # 仅使用花瓣长度(第3列)和花瓣宽度(第4列)做分类
    X1 = X1[:, 2:4]
    X3 = X3[:, 2:4]

    sp1 = X1.shape
    m1 = sp1[0]  # 训练集样本数
    n1 = sp1[1]  # 特征维度
    y_l = len(y1)

    # 初始化权重矩阵: (3, 5)
    wt = np.random.rand(3, n1 + 1)

    # 增广特征矩阵，加偏置项
    X1 = np.insert(X1, 0, 1, axis=1)

    # 训练参数
    iteration = 100000
    K = 3
    alpha = 0.1
    lamb = 1

    # 转化为 one-vs-rest 的标签矩阵
    y1 = np.asarray(y1).reshape(-1, 1)
    Yk = np.zeros((y_l, 3))
    Yk[:, [0]] = y1 == 0
    Yk[:, [1]] = y1 == 1
    Yk[:, [2]] = y1 == 2

    for i in range(K):
        for _ in range(iteration):
            w_temp = wt[[i], :].T  # (5,1)
            res = h_theta(X1, w_temp)  # (90,1)
            temp_Yk = Yk[:, [i]]  # (90,1)
            delta = res - temp_Yk

            # 更新偏置
            wt[i, 0] = wt[i, 0] - alpha / m1 * np.sum(delta)

            # 更新其余权重
            Xt = X1[:, 1:].T
            damit = (Xt @ delta).T  # (1,4)
            wt[i, 1:] = wt[i, 1:] - alpha / m1 * (damit.ravel() + lamb * wt[i, 1:])

    # 处理测试集
    X3 = np.insert(X3, 0, 1, axis=1)
    y3 = np.asarray(y3).reshape(-1, 1)
    return wt, X3, y3


if __name__ == '__main__':
    weight_, Xtest, ytest = train()
    print('weight_ = ', weight_)
    print('Xtest = ', Xtest.shape)
    print('ytest = ', ytest.shape)
    plot_decision_boundary(weight_, Xtest, ytest)
