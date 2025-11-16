import pandas as pd
from regression import run_regression
from classification import run_classification
from clustering import run_clustering
from pca_viz import run_pca

if __name__ == "__main__":
    print("=== Iris 全任务自动化 ===")
    run_regression()
    run_classification()
    run_clustering()
    run_pca()
    print("\n全部完成！图表已保存到 plots/ 目录")
