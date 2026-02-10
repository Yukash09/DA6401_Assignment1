"""
Inference Script
Evaluate trained models on test sets
"""

import argparse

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

    parser.add_argument("-m" , "--model_path" , type = str , help = "Path to save model. Saves in the current directory by default." , default = "./")

    parser.add_argument("-d" , "--dataset" , type = str , help = "Sets the dataset. Uses mnist by default." , choices = ["mnist" , "fashion_mnist"] , default = "mnist")
    parser.add_argument("-b" , "--batch_size" , type = int , help = "Mini-batch size." , default = 1) # should be non-negative
    parser.add_argument("-nhl" , "--num_layers" , type = int , help = "Number of hidden layers in the ANN. Default number of hidden layers is 2." , default = 2) # should be non-negative
    parser.add_argument("-sz" , "--hidden_size", nargs = '+' , help = "Number of neurons in each hidden layer (list of values)." , default = [16 , 16]) # should be non-negative , should match the number of hidden layers. 
    parser.add_argument("-a" , "--activation" , help = "Activation function for each hidden layer." , nargs = '+' , choices = ["sigmoid" , "tanh" , "relu"]) # should match the number of hidden layers.
    return parser.parse_args()

def parse_args_error(args):
    """
    Error handling for parsing arguments. 
    """
    pass

def load_model(model_path):
    """
    Load trained model from disk.
    """
    pass


def evaluate_model(model, X_test, y_test): 
    """
    Evaluate model on test data.
        
    TODO: Return Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    pass


def main():
    """
    Main inference function.

    TODO: Must return Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    args = parse_arguments()
    
    print("Evaluation complete!")


# if __name__ == '__main__':
main()