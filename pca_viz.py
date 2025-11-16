import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from utils import load_cla_data, save_fig
import seaborn as sns
import matplotlib.pyplot as plt

def run_pca():
    X, y = load_cla_data()
    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X)
    ratio = pca.explained_variance_ratio_
    # 散点
    plt.figure(figsize=(5, 4))
    sns.scatterplot(x=X2[:, 0], y=X2[:, 1], hue=y, palette='Set2', s=60, edgecolor='k')
    plt.title(f"PCA 2D 投影（{ratio[0]:.1%}+{ratio[1]:.1%}）")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    save_fig("pca_2d")
    # 载荷热力图
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    df_load = pd.DataFrame(loadings, columns=['PC1', 'PC2'], index=['SL', 'SW', 'PL', 'PW'])
    plt.figure(figsize=(3, 2))
    sns.heatmap(df_load, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("PCA 成分载荷")
    save_fig("pca_loading")
    print("\n[降维结果]")
    print("解释方差比例:", ratio)
    return ratio