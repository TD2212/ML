# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 13:56:37 2026

@author: Tirth
"""

import pandas as pd
df=pd.DataFrame({
    'Age':[20,18,19,20],
    'Study_hour':[2,3,4,5],
    'Attendance':[30,40,60,80],
    'Result':['Fail','Fail','Pass','Pass']
    })

from sklearn.model_selection import train_test_split
X = df[['Study_hour', 'Attendance']]
y=df['Result']

X_train,X_test,Y_train,Y_test = train_test_split(
   X,y,test_size=0.20, random_state=42)

print(X_train)
print(X_test)
print(Y_train)
print(Y_test)


