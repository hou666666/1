import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, adjusted_rand_score, silhouette_score
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # Windows 常用
plt.rcParams['axes.unicode_minus'] = False

def load_reg_data():
    """花瓣长度回归任务"""
    X, y = load_iris(return_X_y=True)
    # 因变量：花瓣长度（第3列）
    target = X[:, 2]
    features = np.delete(X, 2, axis=1)  # 其余3个特征
    return features, target

def load_cla_data():
    """分类任务，标准化"""
    X, y = load_iris(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    return X, y

import os
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)   # 确保目录存在

def save_fig(name):
    plt.savefig(f"plots/{name}.png", dpi=300, bbox_inches='tight')
    plt.close()