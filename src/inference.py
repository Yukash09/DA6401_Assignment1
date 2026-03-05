"""
Inference Script
Evaluate trained models on test sets
"""

import argparse
from utils import load_data
from ann import NeuralNetwork
import numpy as np

def parse_arguments():
    """
    Parse command-line arguments for inference.
    
    TODO: Implement argparse with:
    - model_path: Path to saved model weights(do not give absolute path, rather provide relative path)
    - dataset: Dataset to evaluate on
    - batch_size: Batch size for inference
    - hidden_layers: List of hidden layer sizes
    - num_neurons: Number of neurons in hidden layers
    - activation: Activation function ('relu', 'sigmoid', 'tanh')
    """

    parser = argparse.ArgumentParser(description='Run inference on test set')

    parser.add_argument("-m" , "--model_path" , type = str , help = "Path to load model. Saves in the current directory by default." , default = "./models/model.npz")
    parser.add_argument("-d" , "--dataset" , type = str , help = "Sets the dataset. Uses mnist by default."
                         , choices = ["mnist" , "fashion_mnist"] , default = "mnist")
    parser.add_argument("-e" , "--epochs" , type = int , help = "Number of training epochs." , default = 5) # should be non-negative
    parser.add_argument("-b" , "--batch_size" , type = int , help = "Mini-batch size." , default = 8) # should be non-negative
    parser.add_argument("-l" , "--loss" , type = str , help = "Loss function for the ANN. Uses cross_entropy by default." , choices = ["mse" , "cross_entropy"] , default = "cross_entropy")
    parser.add_argument("-o" , "--optimizer" , type = str , help = "Optimizer for the ANN. Uses sgd by default." , choices = ["sgd" , "momentum" , "nag", "rmsprop" , "adam" , "nadam"] , default = "sgd" )
    parser.add_argument("-lr" , "--learning_rate" , type = float , help = "Learning rate for the ANN. Default learning rate is set to 0.1." , default = 0.1) # should be non-negative
    parser.add_argument("-wd" , "--weight_decay" , type = float , help = "Weight decay for L2 regularization." , default = 0.1) # should be non-negative
    parser.add_argument("-nhl" , "--num_layers" , type = int , help = "Number of hidden layers in the ANN. Default number of hidden layers is 3." , default = 3) # should be non-negative
    parser.add_argument("-sz" , "--hidden_size", nargs = '+' , help = "Number of neurons in each hidden layer (list of values). Defaults to [32 , 32 , ...]" , default = [16 , 16]) # should be non-negative , should match the number of hidden layers. 
    parser.add_argument("-a" , "--activation" , help = "Activation function for each hidden layer." , nargs = '+' , choices = ["sigmoid" , "tanh" , "relu"]) # should match the number of hidden layers.
    parser.add_argument("-w_i" , "--weight_init" , type = str , help = "Initialization of weights using random or xavier. Uses 'random' by default." , choices = ["random" , "xavier"] , default = "random") 
    parser.add_argument("-w_p" , "--wandb_project" , type = str , help = "W&B Project name")
    return parser.parse_args()

def parse_args_error(args):
    """
    Error handling for parsing arguments. 
    """
    if args.hidden_size is None:
        args.hidden_size = ["32"] * args.num_layers
    if args.activation is None:
        args.activation = ["sigmoid"] * args.num_layers 

    if len(args.hidden_size) != len(args.activation):
        raise ValueError(f"Mismatch between hidden_size list size{len(args.hidden_size)} and activations list size {len(args.activation)}")
    
    if len(args.hidden_size) != args.num_layers:
        raise ValueError(f"Mismatch between hidden_size list size {len(args.hidden_size)} and Number of layers {args.num_layers}")
    
    if args.epochs <= 0:
        raise ValueError(f"Number of epochs must be positive")
    
    if args.batch_size <= 0:
        raise ValueError(f"Batch size must be positive")
    
    if args.learning_rate <= 0:
        raise ValueError(f"Learning Rate should be positive")

def load_model(model_path):
    """
    Load trained model from disk.
    """

    try:
        loaded_data = np.load(model_path , allow_pickle = True)
        print(f"Model - {model_path} loaded successfuly ")
        return loaded_data

    except FileNotFoundError:
        print(f"Could not find the model file")
    
    except Exception as e:
        print(f"Exception occured while loading the model: {e}")

def evaluate_model(model, X_test, y_test): 
    """
    Evaluate model on test data.
        
    TODO: Return Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    (loss, 
     accuracy,
     precision,
     recall,
     f1,
     avg_recall,
     avg_precision,
     avg_f1,
     logits) = model.evaluate(X_test , y_test)
    
    print(f"Test Accuracy: {accuracy}")
    print(f"Average Precision:{avg_precision} , Average Recall:{avg_recall} , Average f1-score:{avg_f1}")
    print("Label-wise Precision\n" , precision , "\nLabel-wise Recall\n" , recall , "\nLabel-wise f1 score\n" , f1)
    results = {}
    results["Loss"] = loss 
    results["Accuracy"] = accuracy 
    results["Precision"] = precision
    results["Recall"] = recall 
    results["f1"] = f1
    results["Average precision"] = avg_precision
    results["Average Recall"] = avg_recall
    results["Average f1"] = avg_f1
    results["Logits"] = logits
    return results 


def main():
    """
    Main inference function.

    TODO: Must return Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    args = parse_arguments()

    (X_train , y_train) , (X_test , y_test) = load_data(args.dataset)
    batch_size = args.batch_size

    input_neurons = len(X_test[0])
    output_neurons = len(y_test[0])
    model = NeuralNetwork(args , input_neurons , output_neurons , inference=True)

    model_data = load_model(args.model_path)
    model.load(model_data)
    results = evaluate_model(model , X_test , y_test)    
    print("Evaluation complete!")
    return results

if __name__ == '__main__':
    main()