import numpy as np

from data_train import train


def predict():
    wt, Xtest, ytest = train()

    # 计算每个样本对各类别的打分
    scores = np.dot(Xtest, wt.T)

    # 取每行最大值索引作为预测类别
    y_pred = np.asarray(scores.argmax(axis=1)).reshape(-1)
    y_true = np.asarray(ytest).reshape(-1).astype(int)

    error_count = int(np.sum(y_pred != y_true))
    total_count = y_true.shape[0]
    accuracy = (total_count - error_count) / total_count

    print(f"测试集共有{total_count}个样本，分类错误的样本数目为：{error_count}")
    print(f"测试集准确率：{accuracy:.2%}")


if __name__ == '__main__':
    predict()