import numpy as np,pandas as pd
D=pd.DataFrame(dict(Date=range(10),Revenue=range(10)))
M={k:pd.DataFrame({k:[1]}) for k in ['Product_Key','Store_Key','Date_Key']}
S=pd.DataFrame(dict(Sales_Line_ID=[1],Quantity=[1],Unit_Price=[21],Discount_Rate=[.5],**{k:[1] for k in M}))
F=pd.DataFrame(dict(Year=[2025]*3,Quarter=[1,1,2],Month=[1,2,4],Store=['A','B','A'],Revenue=[2,3,4]))
from src.exercise01 import *

def test_case_0():
    actual=entropy([0,1])
    expected=1
    assert np.allclose(actual,expected)

def test_case_1():
    actual=gini_impurity([1,0])
    expected=.5
    assert np.allclose(actual,expected)

def test_case_2():
    actual=information_gain(pd.DataFrame(dict(x=[0,1],y=[0,1])),'x','y')
    expected=1
    assert np.allclose(actual,expected)

def test_case_3():
    actual=train_decision_tree([[0],[1]],[0,1],2).predict([[1]])
    expected=[1]
    assert np.allclose(actual,expected)
