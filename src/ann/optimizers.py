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
    elif opt_name == "rmsprop":
        return rmsprop(lr , num_layers)
    # elif opt_name == "adam":
    #     return adam(lr , num_layers)
    # elif opt_name == "nadam":
    #     return nadam(lr , num_layers)


class sgd:
    def __init__(self , lr , num_layers):
        self.lr = lr 
        self.num_layers = num_layers

    def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
        Wi -= (self.lr * (dWi + alpha * Wi))
        bi -= (self.lr * (dbi)) # We don't do regularization for biases 

class momentum:
    def __init__(self , lr , num_layers):
        self.lr = lr 
        self.gamma = 0.9 
        self.num_layers = num_layers 
        self.vw_prev = [None] * num_layers 
        self.vb_prev = [None] * num_layers 

    def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
        if self.vw_prev[layer] is None:
            self.vw_prev[layer] = np.zeros_like(Wi) 
            self.vb_prev[layer] = np.zeros_like(bi)
    
        # vt = gamma * vt-1 + eta * grad_w 
        # w = w - vt 
        self.vw_prev[layer] = (self.gamma * self.vw_prev[layer]) + self.lr * (dWi + alpha * Wi) 
        self.vb_prev[layer] = (self.gamma * self.vb_prev[layer]) + self.lr * dbi 

        Wi -= self.vw_prev[layer]
        bi -= self.vb_prev[layer]

class nag:
    def __init__(self , lr , num_layers):
        self.lr = lr 
        self.gamma = 0.9 
        self.num_layers = num_layers 
        self.vw_prev = [None] * num_layers
        self.vb_prev = [None] * num_layers

    def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
        if self.vw_prev[layer] is None:
            self.vw_prev[layer] = np.zeros_like(Wi)
            self.vb_prev[layer] = np.zeros_like(bi)

        self.vw_prev[layer] = (self.gamma * self.vw_prev[layer]) + self.lr * (dWi + alpha * Wi)
        self.vb_prev[layer] = (self.gamma * self.vb_prev[layer]) + self.lr * dbi 

        Wi -= (self.gamma * self.vw_prev[layer] + self.lr * (dWi + alpha * Wi)) 
        bi -= (self.gamma * self.vb_prev[layer] + self.lr * dbi)

class rmsprop:
    def __init__(self , lr , num_layers):
        self.lr = lr 
        self.beta = 0.95 
        self.eps = 1e-8 
        self.num_layers = num_layers 
        self.vw_prev = [None] * num_layers 
        self.vb_prev = [None] * num_layers

    def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
        if self.vw_prev[layer] is None:
            self.vw_prev[layer] = np.zeros_like(Wi)
            self.vb_prev[layer] = np.zeros_like(bi)
        
        self.vw_prev[layer] = self.beta * self.vw_prev[layer] + (1 - self.beta) * (dWi + alpha * Wi) * (dWi + alpha * Wi)
        self.vb_prev[layer] = self.beta * self.vb_prev[layer] + (1 - self.beta) * (dbi) * (dbi) 
        Wi -= (self.lr * (dWi + alpha * Wi)) / np.sqrt(self.vw_prev[layer] + self.eps)
        bi -= (self.lr * dbi) /  np.sqrt(self.vb_prev[layer] + self.eps)

# class adam:
#     def __init__(self , lr , num_layers):
#         self.lr = lr 
#         self.beta1 = 0.9 
#         self.beta2 = 0.999 
#         self.eps = 1e-8 
#         self.num_layers = num_layers 
#         self.mw_prev = [None] * num_layers 
#         self.mb_prev = [None] * num_layers
#         self.vw_prev = [None] * num_layers 
#         self.vb_prev = [None] * num_layers 
#         self.time = [0] * num_layers

#     def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
#         if self.vw_prev[layer] is None:
#             self.mw_prev[layer] = np.zeros_like(Wi)
#             self.mb_prev[layer] = np.zeros_like(bi)
#             self.vw_prev[layer] = np.zeros_like(Wi)
#             self.vb_prev[layer] = np.zeros_like(bi)

#         self.time[layer] += 1 

#         self.mw_prev[layer] = self.beta1 * self.mw_prev[layer] + (1 - self.beta1) * (dWi + alpha * Wi)
#         self.mb_prev[layer] = self.beta1 * self.mb_prev[layer] + (1 - self.beta1) * dbi
#         self.vw_prev[layer] = self.beta2 * self.vw_prev[layer] + (1 - self.beta2) * (dWi + alpha * Wi) * (dWi + alpha * Wi)
#         self.vb_prev[layer] = self.beta2 * self.vb_prev[layer] + (1 - self.beta2) * (dbi) * (dbi) 
#         self.mw_bias = self.mw_prev[layer] / (1 - self.beta1 ** self.time[layer])
#         self.mb_bias = self.mb_prev[layer] / (1 - self.beta1 ** self.time[layer])
#         self.vw_bias = self.vw_prev[layer] / (1 - self.beta2 ** self.time[layer])
#         self.vb_bias = self.vb_prev[layer] / (1 - self.beta2 ** self.time[layer])
#         Wi -= (self.lr * self.mw_bias) / (np.sqrt(self.vw_bias + self.eps))
#         bi -= (self.lr * self.mb_bias) / (np.sqrt(self.vb_bias + self.eps))

# class nadam:
#     def __init__(self , lr , num_layers):
#         self.lr = lr 
#         self.beta1 = 0.9 
#         self.beta2 = 0.999
#         self.eps = 1e-8 
#         self.num_layers = num_layers
#         self.mw_prev = [None] * num_layers 
#         self.mb_prev = [None] * num_layers
#         self.vw_prev = [None] * num_layers 
#         self.vb_prev = [None] * num_layers 
#         self.time = [0] * num_layers

#     def update_params(self , Wi , bi , dWi , dbi , layer , alpha = 0):
#         if self.vw_prev[layer] is None:
#             self.mw_prev[layer] = np.zeros_like(Wi)
#             self.mb_prev[layer] = np.zeros_like(bi)
#             self.vw_prev[layer] = np.zeros_like(Wi)
#             self.vb_prev[layer] = np.zeros_like(bi)

#         self.time[layer] += 1 

#         self.mw_prev[layer] = self.beta1 * self.mw_prev[layer] + (1 - self.beta1) * (dWi + alpha * Wi)
#         self.mb_prev[layer] = self.beta1 * self.mb_prev[layer] + (1 - self.beta1) * dbi
#         self.vw_prev[layer] = self.beta2 * self.vw_prev[layer] + (1 - self.beta2) * (dWi + alpha * Wi) * (dWi + alpha * Wi)
#         self.vb_prev[layer] = self.beta2 * self.vb_prev[layer] + (1 - self.beta2) * (dbi) * (dbi) 
#         self.mw_bias = self.mw_prev[layer] / (1 - self.beta1 ** self.time[layer])
#         self.mb_bias = self.mb_prev[layer] / (1 - self.beta1 ** self.time[layer])
#         self.vw_bias = self.vw_prev[layer] / (1 - self.beta2 ** self.time[layer])
#         self.vb_bias = self.vb_prev[layer] / (1 - self.beta2 ** self.time[layer])
#         self.mw_acc = self.beta1 * self.mw_bias + ((1 - self.beta1) * (dWi + alpha * Wi) / (1 - self.beta1 ** self.time[layer]))
#         self.mb_acc = self.beta1 * self.mb_bias + ((1 - self.beta1) * dbi / (1 - self.beta1 ** self.time[layer]))

#         Wi -= (self.lr * self.mw_acc) / (np.sqrt(self.vw_bias + self.eps))
#         bi -= (self.lr * self.mb_acc) / (np.sqrt(self.vb_bias + self.eps))