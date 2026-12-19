# 机器学习、深度学习与大模型学习仓库（Large Model Learning）

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-FF6F00.svg?logo=tensorflow)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%7C%20Scikit--Learn-10B981.svg)](https://xgboost.readthedocs.io/)

本仓库系统整理了从**传统机器学习、经典卷积神经网络（PyTorch 复现）、目标检测/核心论文精读**到**强化学习与计算机基础**的个人学习代码、可视化结果、手写笔记与参考书目，作为深度学习与大模型方向的持续学习沉淀。

<p align="center">
  <img src="Linear_Regression/06_linear_regression_training.gif" alt="Linear Regression Training Process" width="520" />
</p>

## 仓库目录结构

### 1. 机器学习实战代码

| 目录 | 算法 / 主题 | 主要内容 |
| --- | --- | --- |
| `Linear_Regression/` | 线性回归 | 基于 `advertising_example.csv` 的线性回归实现（`linear_regression.py`），完整输出数据分布、损失曲线、参数轨迹、收敛过程可视化图片及训练动图 |
| `Logistic Regression/iris-master/` | 逻辑回归 | 鸢尾花（Iris）数据集预处理、训练、预测全流程及花瓣特征决策边界可视化（`decision_boundary_petal.png`） |
| `XGboost/` | XGBoost | 基于 XGBoost 的鸢尾花多分类训练、评估与可视化脚本（`XGboost.py`） |

### 2. PyTorch 经典网络复现（`Learn Pytorch/`）

各网络模块均包含清晰的结构定义（`model.py`）、训练脚本（`model_train.py`）、测试脚本（`model_test.py`）及配套结构图：

| 子目录 | 内容说明 |
| --- | --- |
| `LeNet/` | LeNet 卷积神经网络复现与可视化脚本（`plot.py`） |
| `AlexNet/` | AlexNet 经典深度卷积网络复现 |
| `VGGNet/` | VGG 网络结构图与 PyTorch 复现 |
| `GoogleNet/` | GoogLeNet 与 Inception 模块结构图及参数分析 |
| `ResNet/` & `ResNet18/` | 残差块结构解析与 ResNet / ResNet-18 完整复现 |
| `BN/` | Batch Normalization 原理验证与代码实现（`BN.py`） |
| `CatAndDog/` | 猫狗图像二分类实战（含数据集划分 `split.py`、均值方差统计 `mean_std.py` 及训练/推理代码） |

### 3. 论文、书籍与个人笔记

| 目录 | 收录内容 |
| --- | --- |
| `经典论文/` | ResNet、GoogLeNet、Batch Normalization 详解，以及 **YOLO 系列论文合集**（`YOLOv1`–`YOLOv13`） |
| `相关书籍/` | 分类整理参考书目，涵盖 **ML**（西瓜书、南瓜书、统计学习方法、PRML）、**DL**（花书、动手学深度学习 d2l、Python 深度学习）、**RL**（Sutton 强化学习、EasyRL、深度强化学习实践）、**Math**（Gilbert Strang 线性代数、矩阵计算、程序员的数学）、**coding**（CSAPP、算法导论、现代操作系统、计算机网络、Effective C++ 等）、**LeetCode** 与 **LaTeX** |
| `自己的学习笔记/` | 机器学习阶段手写学习笔记整理 |

## 快速克隆与运行

> **提示**：由于本仓库包含大量参考电子书 PDF 与示例数据（总大小约 **2.1 GB**），如果只需要拉取代码部分，强烈建议使用 **稀疏检出（Sparse Checkout）** 以节省下载时间与磁盘空间：

```bash
# 方式一：仅拉取代码目录（推荐，体积小、速度快）
git clone --depth 1 --filter=blob:none --sparse https://github.com/Flynn919/large-model-learning.git
cd large-model-learning
git sparse-checkout set "Learn Pytorch" Linear_Regression "Logistic Regression" XGboost

# 方式二：完整克隆（含全部书籍与论文，约 2.1 GB）
git clone --depth 1 https://github.com/Flynn919/large-model-learning.git
```

安装机器学习基础依赖（以 `Linear_Regression/` 为例）：

```bash
pip install -r Linear_Regression/requirements.txt
```

> 仓库内收录的电子书与论文仅用于个人学术研究与技术学习交流，请勿用于商业用途。