import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import save_fig
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, adjusted_rand_score, silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from utils import load_cla_data
import seaborn as sns
import matplotlib.pyplot as plt

def run_classification():
    X, y = load_cla_data()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic": LogisticRegression(max_iter=1000),
        "Linear-SVM": SVC(kernel='linear'),
        "RBF-SVM": SVC(kernel='rbf'),
        "KNN-1": KNeighborsClassifier(n_neighbors=1),
        "KNN-3": KNeighborsClassifier(n_neighbors=3),
        "KNN-5": KNeighborsClassifier(n_neighbors=5),
        "ID3": DecisionTreeClassifier(criterion='entropy', splitter='best'),
        "C4.5": DecisionTreeClassifier(criterion='entropy', splitter='best', min_samples_split=5),
        "CART": DecisionTreeClassifier(criterion='gini'),
        "GBDT": GradientBoostingClassifier(),
        "AdaBoost": AdaBoostClassifier(),
        "RandomForest": RandomForestClassifier(n_estimators=300),
        "NaiveBayes": GaussianNB(),
        "ANN": MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000)
    }
    scores = []
    for name, model in models.items():
        acc = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        scores.append([name, acc.mean(), acc.std()])
    df = pd.DataFrame(scores, columns=["Model", "Mean", "Std"])
    print("\n[分类结果]")
    print(df.to_string(index=False))
    # 箱线图
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=[row[1] for row in scores], orient='h')
    plt.yticks(range(len(scores)), [row[0] for row in scores])
    plt.xlabel("Accuracy")
    plt.title("5折交叉验证 Accuracy 分布")
    save_fig("classification_boxplot")
    return df