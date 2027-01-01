# -*- coding: utf-8 -*-
"""
Created on Fri Jan  1 13:13:20 2027

@author: Tirth
"""
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np
a = np.array([
    [1,2,3,4,5,6,7,8,9,10],
    [0,0,0,1,1,1,1,1,1,1]
])

X = a[0].reshape(-1, 1)
y = a[1]
X_train, X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model = LogisticRegression()

model.fit(X_train,y_train)
print(model.predict([[4]]))
print(model.predict_proba([[4]]))
from sklearn.metrics import confusion_matrix, accuracy_score

y_pred = model.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))