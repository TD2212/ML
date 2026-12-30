# -*- coding: utf-8 -*-
"""
Created on Wed Dec 30 13:57:06 2026

@author: Tirth
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
data = {
    'Area': [500, 800, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800],
    'Bedrooms': [1, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    'Age': [10, 5, 8, 4, 2, 3, 1, 2, 1, 1],
    'Price': [15, 25, 30, 40, 50, 60, 70, 75, 85, 95]
}

df=pd.DataFrame(data)

print(df)

X=df[['Area','Bedrooms','Age']]
y=df['Price']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print(X_train)
print(X_test)
print(y_train)
print(y_test)

model=LinearRegression()

model.fit(X, y)
new_house = pd.DataFrame({
    'Area': [1250],
    'Bedrooms': [3],
    'Age': [2]
})

p = model.predict(new_house)
print("Predicted Price:", p[0])
from sklearn.metrics import mean_absolute_error

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)