import numpy as np,pandas as pd
D=pd.DataFrame(dict(Date=range(10),Revenue=range(10)))
M={k:pd.DataFrame({k:[1]}) for k in ['Product_Key','Store_Key','Date_Key']}
S=pd.DataFrame(dict(Sales_Line_ID=[1],Quantity=[1],Unit_Price=[21],Discount_Rate=[.5],**{k:[1] for k in M}))
F=pd.DataFrame(dict(Year=[2025]*3,Quarter=[1,1,2],Month=[1,2,4],Store=['A','B','A'],Revenue=[2,3,4]))
from src.exercise02 import *

def test_case_0():
    actual=euclidean_distance([0,0],[3,4])
    expected=5
    assert np.allclose(actual,expected)

def test_case_1():
    actual=knn_predict([[0],[1]],[0,1],[1],1)
    expected=1
    assert np.allclose(actual,expected)

def test_case_2():
    actual=compute_metrics([1]*11+[0]*9,[1]*8+[0]*3+[1]*2+[0]*7)
    expected=dict(accuracy=.75,precision=.8,recall=8/11,f1=16/21)
    assert set(actual)==set(expected) and all(np.isclose(actual[k],v) for k,v in expected.items())

def test_case_3():
    actual=build_classifiers().keys()
    expected=['tree','knn','nb','baseline']
    assert sorted(actual)==sorted(expected)
