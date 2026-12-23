import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier

def euclidean_distance(a, b):
    """Chuẩn L2 của hiệu hai vector."""
    return np.sqrt(np.sum((np.array(a) - np.array(b)) ** 2))

def knn_predict(X, y, query, k):
    """Sắp xếp ổn định, bỏ phiếu nhị phân. Hòa chọn 0. K sai gây ValueError."""
    X = np.array(X)
    y = np.array(y)
    if not 1 <= k <= len(X):
        raise ValueError("k invalid")
    
    # Tính khoảng cách từ query đến tất cả điểm trong X
    distances = [euclidean_distance(x, query) for x in X]
    
    # Lấy chỉ số sắp xếp tăng dần theo khoảng cách, giữ tính ổn định (stable sort)
    indices = np.argsort(distances, kind='mergesort')
    
    # Lấy k láng giềng gần nhất
    neighbors_y = y[indices[:k]]
    
    # Đếm phiếu bầu cho lớp nhị phân (0 và 1)
    count_1 = np.sum(neighbors_y == 1)
    count_0 = np.sum(neighbors_y == 0)
    
    # Hòa chọn 0, ngược lại chọn lớp có số phiếu nhiều hơn
    if count_1 > count_0:
        return 1
    else:
        return 0

def compute_metrics(y_true, y_pred):
    """Trả dict accuracy, precision, recall, f1. Lớp dương 1, chia 0 trả 0."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0
        
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }

def build_classifiers():
    """Trả dictionary chứa các mô hình phân loại."""
    return {
        'tree': DecisionTreeClassifier(random_state=42),
        'knn': KNeighborsClassifier(n_neighbors=5),
        'nb': GaussianNB(),
        'baseline': DummyClassifier(strategy='most_frequent')
    }
