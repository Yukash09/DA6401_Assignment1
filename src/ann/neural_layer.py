"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""
import sys
import numpy as np 

class Layer:
    def __init__(self , initialization , Li , Lprev , act_fn):
        self.act_fn = act_fn 
        self.layer_size = Li
        self.layer_size_prev = Lprev
        if initialization == "random":
            self._Wi = np.random.randn(Li , Lprev)  # Li - Number of neurons in i-th layer , Lprev - Number of neurons in previous layer 
        elif initialization == "xavier":
            self._Wi = np.random.randn(Li , Lprev) * np.sqrt(1.0 / Li)
        elif initialization == "zeroes":
            self._Wi = np.zeros((Li , Lprev))
        else: # Should be caught in cli_args but yeah
            raise ValueError("Invalid argument for weight_init")
        self._bi = np.zeros((Li , 1)) # In numpy 1 + arr is possible , so biases automatically gets extended for all inputs

        # dummy initializations 
        self.ai = [[]]
        self.hi = [[]]

    @property
    def bi(self):
        return np.transpose(self._bi)
    
    @property
    def Wi(self):
        return np.transpose(self._Wi)

    def print(self):
        print("Layer size:" , self.layer_size , "Prev Layer size:" , self.layer_size_prev , file=sys.stderr)
        print("Weights:" , np.shape(self.Wi) , self._Wi , file=sys.stderr)
        print("Biases:" , np.shape(self.bi) , self.bi , sys.stderr)
        print("Pre-activation:" , self.ai , sys.stderr)
        print("Post activation: hi dimensions" , len(self.hi) , len((self.hi)[0]) , file=sys.stderr)  
        print(self.hi)

    # def forward(self , h_prev , is_last_layer):
    #     self.h_prev = (h_prev)
    #     self.ai = np.dot(self.h_prev , self.Wi) + self.bi  # a_i(x) = b_i + W_i * (h_i-1(x))^T , but it seems like this is complicated and hard to visualize with multiple inputs. Inputs are indexed by rows and h_i-1(x) is indexed by columns 
    #     self.hi = self.ai 
    #     if not is_last_layer:
    #         self.hi = (self.act_fn.evaluate(self.ai))
    #     return self.hi
    
    def pre_activation(self , h_prev):
        # a_i(x) = b_i + W_i * (h_i-1(x))^T , but it seems like this is complicated and hard to visualize with multiple inputs. Inputs are indexed by rows and h_i-1(x) is indexed by columns 
        self.h_prev = h_prev 
        self.ai = np.dot(self._Wi , self.h_prev) + self._bi 
        return self.ai 
    
    def post_activation(self , act_fn):
        self.hi = act_fn.evaluate(self.ai)
        return self.hi
        
    def backward(self , grad_ai , batch_size):
        self.grad_Wi = np.dot(grad_ai , np.transpose(self.h_prev))/batch_size
        self.grad_bi = np.sum(grad_ai , axis=1 , keepdims=True)/batch_size
        return self.grad_Wi , self.grad_bi