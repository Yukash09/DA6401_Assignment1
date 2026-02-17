"""
Main Training Script
Entry point for training neural networks with command-line arguments
"""

import argparse
import ann.neural_network
import utils.data_loader
import numpy as np

def parse_arguments():
    """
    Parse command-line arguments.
    
    TODO: Implement argparse with the following arguments:
    - dataset: 'mnist' or 'fashion_mnist'
    - epochs: Number of training epochs
    - batch_size: Mini-batch size
    - learning_rate: Learning rate for optimizer
    - optimizer: 'sgd', 'momentum', 'nag', 'rmsprop', 'adam', 'nadam'
    - hidden_layers: List of hidden layer sizes
    - num_neurons: Number of neurons in hidden layers
    - activation: Activation function ('relu', 'sigmoid', 'tanh')
    - loss: Loss function ('cross_entropy', 'mse')
    - weight_init: Weight initialization method
    - wandb_project: W&B project name
    - model_save_path: Path to save trained model (do not give absolute path, rather provide relative path)
    """
    parser = argparse.ArgumentParser(description='Train a neural network')

    parser.add_argument("-d" , "--dataset" , type = str , help = "Sets the dataset. Uses mnist by default."
                         , choices = ["mnist" , "fashion_mnist"] , default = "mnist")
    parser.add_argument("-e" , "--epochs" , type = int , help = "Number of training epochs." , default = 1) # should be non-negative
    parser.add_argument("-b" , "--batch_size" , type = int , help = "Mini-batch size." , default = 1) # should be non-negative
    parser.add_argument("-l" , "--loss" , type = str , help = "Loss function for the ANN. Uses cross_entropy by default." , choices = ["mse" , "cross_entropy"] , default = "cross_entropy")
    parser.add_argument("-o" , "--optimizer" , type = str , help = "Optimizer for the ANN. Uses sgd by default." , choices = ["sgd" , "momentum" , "nag", "rmsprop" , "adam" , "nadam"] , default = "sgd" )
    parser.add_argument("-lr" , "--learning_rate" , type = float , help = "Learning rate for the ANN. Default learning rate is set to 0.1." , default = 0.1) # should be non-negative
    parser.add_argument("-wd" , "--weight_decay" , type = float , help = "Weight decay for L2 regularization." , default = 0.1) # should be non-negative
    parser.add_argument("-nhl" , "--num_layers" , type = int , help = "Number of hidden layers in the ANN. Default number of hidden layers is 2." , default = 2) # should be non-negative
    parser.add_argument("-sz" , "--hidden_size", nargs = '+' , help = "Number of neurons in each hidden layer (list of values)." , default = [16 , 16]) # should be non-negative , should match the number of hidden layers. 
    parser.add_argument("-a" , "--activation" , help = "Activation function for each hidden layer." , nargs = '+' , choices = ["sigmoid" , "tanh" , "relu"]) # should match the number of hidden layers.
    parser.add_argument("-w_i" , "--weight_init" , type = str , help = "Initialization of weights using random or xavier. Uses 'random' by default." , choices = ["random" , "xavier"] , default = "random") 
    parser.add_argument("-m" , "--model_path" , type = str , help = "Path to save model. Saves in the current directory by default." , default = "./")
    parser.add_argument("-wb" , "--wandb_project" , type = str , help = "W&B Project name")
    return parser.parse_args()

def parse_args_error(args):
    """
    Error handling for parsing arguments. 
    """
    pass

def main():
    """
    Main training function.
    """
    args = parse_arguments()
    
    (X_train , y_train) , (X_test , y_test)= utils.data_loader.load_data(args.dataset) 

    # X_train = np.array([[1 , 2 , 3] , [1 , 4 , 4] , [1 , 0 , 0] , [1 , 1, 2]])
    # y_train = np.array([[0 , 0 , 1] , 
    #            [0 , 1 , 0] , 
    #            [1 , 0 , 0] , 
    #            [0 , 1 , 0]])
    

    # print(X_train[0]) 
    # print(y_train)
    # print(X_test[0])
    # print(y_test)

    input_neurons = len(X_train[0]) 
    output_neurons = len(y_train[0])
    
    model = ann.neural_network.NeuralNetwork(args , input_neurons , output_neurons) 

    model.train(X_train , y_train , epochs=50 , batch_size=32)
    
    print("Training complete!")


if __name__ == '__main__':
    main()