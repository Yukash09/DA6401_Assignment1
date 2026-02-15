"""
Main Neural Network Model class
Handles forward and backward propagation loops
"""
import numpy as np 
import ann.neural_layer
import ann.activations

class NeuralNetwork:
    """
    Main model class that orchestrates the neural network training and inference.
    """
    
    def __init__(self, cli_args , input_neurons , output_neurons):
        """
        Initialize the neural network.

        Args:
            cli_args: Command-line arguments for configuring the network
        """
        self.layers = [] 
        self.act_fns = cli_args.activation
        initialization = cli_args.weight_init

        prev_layer = input_neurons 
        num_layers = cli_args.hidden_size 
        count = 0 


        for siz in num_layers:
            layer_act_fn = ann.activations.get_fn(self.act_fns[count])
            new_layer = ann.neural_layer.Layer(initialization , int(siz) , prev_layer , layer_act_fn)
            self.layers.append(new_layer)

            prev_layer = int(siz) 

            # Debug:
            # print("Layer size:" , prev_layer , " ; Activation function:" , self.act_fns[count])
            # new_layer.print()
            count += 1

        output_layer = ann.neural_layer.Layer(initialization , output_neurons , prev_layer , ann.activations.get_fn("softmax"))
        self.layers.append(output_layer)   

    
    def forward(self, X):
        """
        Forward propagation through all layers.
        
        Args:
            X: Input data
            
        Returns:
            Output logits
        """

        hprev = (X) 
        count = 0 

        print("Input layer:")
        print(hprev)

        for hidden_layer in self.layers:
            hidden_layer.print()
            post_activation = hidden_layer.forward(hprev) 
            hidden_layer.print()
            hprev = post_activation 
            count += 1 

            # print("Layer" , count)
            # print(hprev)

        #  print(np.sum(hprev , axis=1 , keepdims=True))
        return hprev
    
    def backward(self, y_true, y_pred):
        """
        Backward propagation to compute gradients.
        
        Args:
            y_true: True labels
            y_pred: Predicted outputs
            
        Returns:
            return grad_w, grad_b
        """
        pass
    
    def update_weights(self):
        """
        Update weights using the optimizer.
        """
        pass
    
    def train(self, X_train, y_train, epochs, batch_size):
        """
        Train the network for specified epochs.
        """
        self.forward(X_train) 
        pass
    
    def evaluate(self, X, y):
        """
        Evaluate the network on given data.
        """
        pass