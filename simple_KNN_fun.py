import numpy as np
import pandas as pd

from scipy.stats import mode

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# -----------------------

df = load_iris()

X = df.data
y = df.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.3, random_state=42)

def KNN(X_train, y_train, X_test, k=1):
    dist = np.linalg.norm(X_train - X_test, ord=2, axis=1)
    sorted_arg_dist = np.argsort(dist)
    y_nn = y_train[sorted_arg_dist[:k]]
    return mode(y_nn, keepdims=True)[0]


y_pred = np.zeros(len(X_test))

for i in range(len(X_test)):
    y_pred[i] = KNN(X_train, y_train, X_test[i], k=4)
    
print(classification_report(y_test, y_pred))
