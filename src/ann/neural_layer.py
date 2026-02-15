"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""
import numpy as np 


class Layer:
    def __init__(self , initialization , Li , Lprev , act_fn):
        self.act_fn = act_fn 
        self.layer_size = Li
        self.layer_size_prev = Lprev
        if initialization == "random":
            self.Wi = np.random.randn(Li , Lprev)  # Li - Number of neurons in i-th layer , Lprev - Number of neurons in previous layer 
        elif initialization == "xavier":
            self.Wi = np.random.randn(Li , Lprev) * np.sqrt(1.0 / Li)
        else: # Should be caught in cli_args but yeah
            raise ValueError("Invalid argument for weight_init")
        self.bi = np.zeros((Li , 1))
        self.ai = []
        self.hi = []

    def print(self):
        print("Layer size:" , self.layer_size , "Prev Layer size:" , self.layer_size_prev)
        print("Weights:")
        print(self.Wi) 
        print("Biases:")
        print(self.bi)  
        print("Pre-activation:")
        print(self.ai)
        print("Post activation:")  
        print(self.hi)

    def forward(self , h_prev):
        self.h_prev = h_prev 
        self.ai = np.dot(self.Wi , self.h_prev) + self.bi  # a_i(x) = b_i + W_i * h_i-1(x)
        self.hi = self.act_fn.evaluate(self.ai)
        return self.hi 