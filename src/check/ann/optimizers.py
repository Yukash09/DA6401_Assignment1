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

    def update_params(self , Wi , bi , dWi , dbi):
        Wi -= self.lr * (dWi)
        bi -= self.lr * (dbi)

class momentum:
    pass