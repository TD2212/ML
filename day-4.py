# -*- coding: utf-8 -*-
"""
Created on Thu Dec 31 15:00:43 2026

@author: Tirth
"""

from sklearn.metrics import mean_absolute_error, r2_score

actual = [80, 90, 70, 60, 85]
predicted = [75, 85, 72, 65, 80]

mae = mean_absolute_error(actual, predicted)
r2 = r2_score(actual, predicted)

print("MAE:", mae)
print("R2 Score:", r2)