import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, adjusted_rand_score, silhouette_score
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from utils import load_reg_data, save_fig
import matplotlib.pyplot as plt

def run_regression():
    X, y = load_reg_data()
    models = {
        "Linear": LinearRegression(),
        "Lasso": Lasso(alpha=0.01),
        "Ridge": Ridge(alpha=0.1)
    }
    res = []
    for name, model in models.items():
        model.fit(X, y)
        pred = model.predict(X)
        mse = mean_squared_error(y, pred)
        r2 = r2_score(y, pred)
        res.append([name, mse, r2])
        # 残差图
        plt.scatter(pred, y - pred, edgecolors='k', s=20)
        plt.axhline(0, color='k', linestyle='--')
        plt.title(f"{name} 残差图")
        plt.xlabel("预测值")
        plt.ylabel("残差")
        save_fig(f"{name}_residual")
    # 表格输出
    df = pd.DataFrame(res, columns=["Model", "MSE", "R²"])
    print("\n[回归结果]")
    print(df.to_string(index=False))
    return df