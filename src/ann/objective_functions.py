"""
Loss/Objective Functions and Their Derivatives
Implements: Cross-Entropy, Mean Squared Error (MSE)
"""

import numpy as np

def get_fn(fn_name):
    if fn_name == "mse":
        return mse()
    if fn_name == "cross_entropy":
        return cross_entropy() 

class mse:
    name = "mse" 
    def evaluate(self , y_pred , y_ground):
        arr1 = np.square(y_pred - y_ground) 
        mse_total = np.mean(arr1)
        return mse_total
    
    def derivative(self , y_pred , y_ground , batch_size):
        diff = y_pred - y_ground 
        # print("Inside MSE - len(diff[0]) = " , len(diff[0]))
        mse_dt = 2*diff / (len(diff[0]))
        return mse_dt
    
class cross_entropy:
    name = "cross_entropy"
    def evaluate(self , y_pred , y_ground):
        epsilon = 1e-14
        # getting NaN if we don't clip 
        y_pred_clipped = np.clip(y_pred , epsilon , 1 - epsilon)
        cross_entropy_total = -np.sum(y_ground * np.log(y_pred_clipped) , axis=1)
        result = np.mean(cross_entropy_total)
        return result 

    def derivative(self , y_pred , y_ground , batch_size):
        result = (y_pred - y_ground)
        return result 

    # def derivative(self , y_pred , y_ground):
    #     epsilon = 1e-14 
    #     y_pred_clipped = np.clip(y_pred , epsilon , 1 - epsilon)
    #     result = -(y_ground / y_pred_clipped)
    #     return result 