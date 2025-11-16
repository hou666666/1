import pandas as pd
from sklearn.metrics import (adjusted_rand_score, silhouette_score)
from sklearn.cluster import KMeans
from utils import load_cla_data, save_fig
import matplotlib.pyplot as plt

def run_clustering():
    X, y = load_cla_data()
    ari, sil = [], []
    K_range = [2, 3, 4]
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        ari.append(adjusted_rand_score(y, labels))
        sil.append(silhouette_score(X, labels))
    # 折线
    plt.plot(K_range, ari, marker='o', label='ARI')
    plt.xlabel("K")
    plt.ylabel("Adjusted Rand Index")
    plt.title("K-means 聚类 ARI")
    plt.legend()
    save_fig("clustering_ari")
    df = pd.DataFrame({"K": K_range, "ARI": ari, "Silhouette": sil})
    print("\n[聚类结果]")
    print(df.to_string(index=False))
    return df