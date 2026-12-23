import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def entropy(labels):
    """Trả về entropy theo bit. Tập rỗng trả 0."""
    if not len(labels):
        return 0
    p = pd.Series(labels).value_counts(normalize=True)
    return -np.sum(p * np.log2(p))

def gini_impurity(labels):
    """Trả 0 cho tập rỗng, còn lại dùng tổng bình phương tỷ lệ."""
    if not len(labels):
        return 0
    p = pd.Series(labels).value_counts(normalize=True)
    return 1.0 - np.sum(p**2)

def information_gain(data, feature, target):
    """Entropy cha trừ tổng entropy con có trọng số."""
    parent_entropy = entropy(data[target])
    n = len(data)
    if n == 0:
        return 0
    
    weighted_child_entropy = 0
    for _, group in data.groupby(feature):
        weight = len(group) / n
        weighted_child_entropy += weight * entropy(group[target])
        
    return parent_entropy - weighted_child_entropy

def train_decision_tree(X, y, max_depth):
    """Huấn luyện Decision Tree Classifier"""
    model = DecisionTreeClassifier(criterion='entropy', max_depth=max_depth, random_state=4112)
    model.fit(X, y)
    return model
