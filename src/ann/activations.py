"""
Activation Functions and Their Derivatives
Implements: ReLU, Sigmoid, Tanh, Softmax
"""
import numpy as np

def get_fn(fn_name):
    if fn_name == "relu":
        return ReLu() 
    elif fn_name == "sigmoid":
        return sigmoid()
    elif fn_name == "tanh":
        return tanh()
    elif fn_name == "softmax":
        return softmax()
    elif fn_name == "identity":
        return identity()
    else:
        raise ValueError("Unknown Activation function provided") # by default it should go to sigmoid, but idk how it works, need to fix

class ReLu:
    name = "relu"
    def evaluate(self , x):
        self.x = x 
        # result = 0 if x < 0 else x
        result = np.maximum(0 , x)
        return result
    
    def derivative(self , post_x):
        result = (post_x > 0).astype(float)
        return result

class sigmoid:
    name = "sigmoid"
    def evaluate(self , x):
        result = 1 / (1 + np.exp(-x))
        return result
    
    def derivative(self , post_x):
        result = post_x * (1 - post_x)
        return result

class tanh:
    name = "tanh"
    def evaluate(self , x):
        result = np.tanh(x)
        return result
    
    def derivative(self , post_x):
        result = 1 - post_x*post_x
        return result 
    
class softmax:
    name = "softmax"
    def evaluate(self , x):
        self.x = x 
        arr = np.exp(x - np.max(x, axis=1, keepdims=True)) 
        sum = np.sum(arr , axis=1 , keepdims=True)
        result = arr/sum
        return result 
    
    # def derivative(self , post_x):
    #     pass

    def derivative(self , post_x , loss_derivative):
    # For some reason the assignment wants us to calculate softmax derivative and pair it with mse for a classification problem :(
        arr = np.sum(post_x * loss_derivative , axis=1 , keepdims=True)
        result = post_x * (loss_derivative - arr) 
        return result
    
class identity:
    name = "identity"
    def evaluate(self , x):
        return x 
    
    def derivative(self , post_x , loss_derivative):
        return 1


