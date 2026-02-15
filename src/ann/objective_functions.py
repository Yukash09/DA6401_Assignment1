"""
Loss/Objective Functions and Their Derivatives
Implements: Cross-Entropy, Mean Squared Error (MSE)
"""

import numpy as np

class mse:
    def evaluate(self , y_pred , y_ground):
        arr1 = np.square(y_pred - y_ground) 
        mse_total = np.mean(arr1)
        return mse_total
    
    def derivative(self , y_pred , y_ground):
        diff = y_pred - y_ground 
        mse_dt = 2*diff / (len(diff))
        return mse_dt
    
class cross_entropy:
    def evaluate(self , y_pred , y_ground):
        pass

    def derivative(self , y_pred , y_ground):
        pass 