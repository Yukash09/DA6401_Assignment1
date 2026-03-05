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
        self.vw_prev = [None] * num_layers 
        self.vb_prev = [None] * num_layers 

    def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
        if self.v_prev[layer] is None:
            self.vw_prev[layer] = np.zeros_like(Wi) 
            self.vb_prev[layer] = np.zeros_like(bi)
    
        self.vw_prev[layer] = (self.gamma * self.vw_prev[layer]) + self.lr * (dWi + alpha * Wi) 
        self.vb_prev[layer] = (self.gamma * self.vb_prev[layer]) + self.lr * dbi 

        Wi -= self.vw_prev[layer]
        bi -= self.vb_prev[layer]

class nag:
    pass

class rmsprop:
    pass

class adam:
    pass

class nadam:
    pass