"""
Optimization Algorithms
Implements: SGD, Momentum, Adam, Nadam, etc.
"""

import numpy as np 

def get_optimizer(opt_name , lr):
    if opt_name == "sgd":
        return sgd(lr)
    else:
        pass

class sgd:
    def __init__(self , lr):
        self.lr = lr 

    def update_params(self , Wi , bi , dWi , dbi , alpha = 0):
        Wi -= self.lr * (dWi + alpha * Wi)
        bi -= self.lr * (dbi) # We don't do regularization for biases 

class momentum:
    def __init__(self , lr):
        self.lr = lr 
        self.gamma = 0.09 

class nag:
    pass

class rmsprop:
    pass

class adam:
    pass

class nadam:
    pass