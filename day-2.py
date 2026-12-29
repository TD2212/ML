# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 19:43:51 2026

@author: Tirth
"""


from sklearn.linear_model import LinearRegression

X = [[1], [2], [3], [4]]
y = [15000, 25000, 35000, 45000]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict salary for 5 years
prediction = model.predict([[5]])

print("Predicted Salary:", prediction)

# Check model performance
print("Model Score:", model.score(X, y))