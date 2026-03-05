"""
Optimization Algorithms
Implements: SGD, Momentum, Adam, Nadam, etc.
"""

import numpy as np 

def get_optimizer(opt_name , lr , num_layers):
    if opt_name == "sgd":
        return sgd(lr , num_layers)
    elif opt_name == "momentum":
        return momentum(lr , num_layers)
    elif opt_name == "nag":
        return nag(lr , num_layers)

class sgd:
    def __init__(self , lr , num_layers):
        self.lr = lr 
        self.num_layers = num_layers

    def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
        Wi -= self.lr * (dWi + alpha * Wi)
        bi -= self.lr * (dbi) # We don't do regularization for biases 

class momentum:
    def __init__(self , lr , num_layers):
        self.lr = lr 
        self.gamma = 0.09 
        self.num_layers = num_layers 
        self.v_prev = np.zeros

class nag:
    pass

class rmsprop:
    pass

class adam:
    pass

class nadam:
    pass