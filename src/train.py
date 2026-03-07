"""
Main Training Script
Entry point for training neural networks with command-line arguments
"""

import argparse
from ann import NeuralNetwork
from utils import load_data
# import numpy as np
import wandb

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
    parser.add_argument("-e" , "--epochs" , type = int , help = "Number of training epochs." , default = 15) # should be non-negative
    parser.add_argument("-b" , "--batch_size" , type = int , help = "Mini-batch size." , default = 64) # should be non-negative
    parser.add_argument("-l" , "--loss" , type = str , help = "Loss function for the ANN. Uses cross_entropy by default." , choices = ["mse" , "cross_entropy"] , default = "cross_entropy")
    parser.add_argument("-o" , "--optimizer" , type = str , help = "Optimizer for the ANN. Uses sgd by default." , choices = ["sgd" , "momentum" , "nag", "rmsprop"] , default = "rmsprop" )
    parser.add_argument("-lr" , "--learning_rate" , type = float , help = "Learning rate for the ANN. Default learning rate is set to 0.05." , default = 0.0005) # should be non-negative
    parser.add_argument("-wd" , "--weight_decay" , type = float , help = "Weight decay for L2 regularization." , default = 0.0005) # should be non-negative
    parser.add_argument("-nhl" , "--num_layers" , type = int , help = "Number of hidden layers in the ANN. Default number of hidden layers is 3." , default = 4) # should be non-negative
    parser.add_argument("-sz" , "--hidden_size", nargs = '+' , help = "Number of neurons in each hidden layer (list of values). Defaults to [128 , 128 , ...]" , default = [256 , 256 , 256 , 256]) # should be non-negative , should match the number of hidden layers. 
    parser.add_argument("-a" , "--activation" , help = "Activation function for each hidden layer." , type = str  , choices = ["sigmoid" , "tanh" , "relu"] , default = 'relu') # should match the number of hidden layers.
    parser.add_argument("-w_i" , "--weight_init" , type = str , help = "Initialization of weights using random or xavier. Uses 'random' by default." , choices = ["random" , "xavier" , "zeroes"] , default = "xavier") 
    #  parser.add_argument("-m" , "--model_path" , type = str , help = "Path to save model." , default = "./models/model.npy")
    # parser.add_argument("-w_p" , "--wandb_project" , type = str , help = "W&B Project name")
    return parser.parse_args()

def parse_args_error(args):
    """
    Error handling for parsing arguments. 
    """
    if args.hidden_size is None:
        args.hidden_size = ["32"] * args.num_layers
    # if args.activation is None:
    #     args.activation = ["sigmoid"] * args.num_layers 

    # if len(args.hidden_size) != len(args.activation):
    #     args.activation = [args.activation[0]]*len(args.hidden_size)
        # raise ValueError(f"Mismatch between hidden_size list size{len(args.hidden_size)} and activations list size {len(args.activation)}")
    
    if len(args.hidden_size) != args.num_layers:
        raise ValueError(f"Mismatch between hidden_size list size {len(args.hidden_size)} and Number of layers {args.num_layers}")
    
    if args.epochs <= 0:
        raise ValueError("Number of epochs must be positive")
    
    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")
    
    if args.learning_rate <= 0:
        raise ValueError("Learning Rate should be positive")


wb_config = {
    'method': 'grid' , 
    'metric': {'name': 'val_avg_f1' , 'goal': 'maximize'} , 
    'parameters': {
        # 'epochs': {'values': [5 , 10 , 15 , 25 , 30 , 40]},
        'epochs': {'values': [5]},
        # 'learning_rate': {'values': [0.001 , 0.005 , 0.01 , 0.05 , 0.1 , 0.5]} , 
        'learning_rate': {'values': [0.1]} ,
        # 'optimizer': {'values': ['sgd' , 'momentum' , 'nag' , 'rmsprop']},
        'optimizer': {'values': [ 'rmsprop']},
        # 'batch_size': {'values': [8 , 16 , 32 , 64 , 128 , 256]},
        'batch_size': {'values': [128]},
        # 'weight_init': {'values': ['random' , 'xavier' , 'zeroes']}, 
        'weight_init': {'values': ['xavier']},
        # 'activation': {'values': ['sigmoid' , 'tanh' , 'relu']},
        'activation': {'values': ['tanh']},
        # 'hidden_size': {'values': [16 , 32 , 48 , 64 , 128]},
        'hidden_size': {'values': [128]},
        # 'num_layers': {'values': [2 , 3 , 4 , 5 , 6]},
        'num_layers':{'values':[3]} ,
        # 'loss': {'values': ['cross_entropy' , 'mse']}
        'loss': {'values': ['cross_entropy']}
    }
}
sweep_count = 0 
def hyperparameter_sweep():
    global sweep_count
    _sweep_run = wandb.init(project="DA6401_Assignment1")
    config = wandb.config
    args = parse_arguments()
    parse_args_error(args)

    args.epochs = config.epochs 
    args.learning_rate = config.learning_rate 
    args.optimizer = config.optimizer 
    args.batch_size = config.batch_size 
    args.weight_init = config.weight_init 
    args.num_layers = config.num_layers 
    args.loss = config.loss
    args.hidden_size = [config.hidden_size]*config.num_layers
    args.activation = config.activation

    (X_train , y_train) , (X_test , y_test) = load_data(args.dataset) 

    # X_train = np.array([[1 , 2 , 3] , [1 , 4 , 4] , [1 , 0 , 0] , [1 , 1, 2]])
    # y_train = np.array([[0 , 0 , 1] , 
    #            [0 , 1 , 0] , 
    #            [1 , 0 , 0] , 
    #            [0 , 1 , 0]])    

    # print(X_train[0]) 
    # print(y_train)
    # print(X_test[0])
    # print(y_test)

    # input_neurons = len(X_train[0]) 
    # output_neurons = len(y_train[0])
    
    model = NeuralNetwork(args) 
    model.train(X_train , y_train , epochs=args.epochs , batch_size=args.batch_size) 

    train_loss , train_accuracy , *_ = model.evaluate(X_train , y_train)
    test_loss , test_accuracy , *_ = model.evaluate(X_test , y_test)

    wandb.log({
        "sweep_train_accuracy": train_accuracy ,
        "sweep_test_accuracy": test_accuracy
    })
    sweep_count += 1   
    print("Sweep complete: " , sweep_count) 
    model.model_path = f"./models/sweep{sweep_count}.npz"
    model.save()
    wandb.finish()


def main():
    """
    Main training function.
    """
    # raise ValueError(f"I will error out before you hehe") 
    args = parse_arguments()
    parse_args_error(args)
    

    # X_train = np.array([[1 , 2 , 3] , [1 , 4 , 4] , [1 , 0 , 0] , [1 , 1, 2]])
    # y_train = np.array([[0 , 0 , 1] , 
    #            [0 , 1 , 0] , 
    #            [1 , 0 , 0] , 
    #            [0 , 1 , 0]])    

    # print(X_train[0]) 
    # print(y_train)
    # print(X_test[0])
    # print(y_test)


    (X_train , y_train) , (X_test , y_test) = load_data(args.dataset) 
    model = NeuralNetwork(args) 
    model.train(X_train , y_train , epochs=args.epochs , batch_size=args.batch_size)    
    print("Training complete!")
    # model.save()


if __name__ == '__main__':
    # sweep_id = wandb.sweep(wb_config , project="DA6401_Assignment1")
    # wandb.agent(sweep_id , hyperparameter_sweep , count=1)
    main()