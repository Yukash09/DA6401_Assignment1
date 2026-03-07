"""
Main Neural Network Model class
Handles forward and backward propagation loops
"""

import numpy as np 
import ann.neural_layer
import ann.activations
import ann.objective_functions
import ann.optimizers
from utils import load_data
import matplotlib.pyplot as plt
import wandb
import sys

class NeuralNetwork:
    """
    Main model class that orchestrates the neural network training and inference.
    """
    
    def __init__(self, cli_args):
        """
        Initialize the neural network.

        Args:
            cli_args: Command-line arguments for configuring the network
        """

        (X_train , y_train) , (X_test , y_test) = load_data(cli_args.dataset) 
        input_neurons = len(X_train[0]) 
        output_neurons = len(y_train[0])
        
        self.loss_fn = ann.objective_functions.get_fn(cli_args.loss)
        if self.loss_fn.name == "mse":
            self.output_activation = ann.activations.get_fn("identity")
        else:
            self.output_activation = ann.activations.get_fn("softmax") 
        self.w_init = cli_args.weight_init
        self.w_decay = cli_args.weight_decay
        self.num_layers = cli_args.num_layers
        self.hidden_size = cli_args.hidden_size 
        self.cli_fns = [cli_args.activation] * cli_args.num_layers
        self.lr = cli_args.learning_rate 
        self.optimizer = ann.optimizers.get_optimizer(cli_args.optimizer , self.lr  , self.num_layers + 1)
        self.layers : list[ann.Layer] = [] 
        self.act_fns = []
        # if cli_args.model_path is not None:
        self.model_path = "./src/fashion_model.npy"

        prev_layer = input_neurons 
        count = 0

        for siz in self.hidden_size:
            layer_act_fn = ann.activations.get_fn(self.cli_fns[count])
            self.act_fns.append(layer_act_fn)
            new_layer = ann.neural_layer.Layer(self.w_init , int(siz) , prev_layer , layer_act_fn)
            self.layers.append(new_layer)
            prev_layer = int(siz)
            # Debug:
            # print("Layer size:" , prev_layer , " ; Activation function:" , self.act_fns[count])
            # new_layer.print()
            count += 1

        output_layer = ann.neural_layer.Layer(self.w_init , output_neurons , prev_layer , self.output_activation)
        self.layers.append(output_layer)   

    
    def forward(self, X):
        """
        Forward propagation through all layers.
        
        Args:
            X: Input data
            
        Returns:
            Output logits
        """

        # h_prev = (np.transpose(X)) 
        h_prev = X 
        count = 0 
        # print("Input layer: sizes:" , np.shape(h_prev) , file = sys.stderr)
        # print(h_prev)

        for hidden_layer in self.layers:
            if count >= len(self.layers) - 1: # Stopping before hand for logits 
                break
            # hidden_layer.print()
            # post_activation = hidden_layer.forward(hprev , False) 
            # hidden_layer.print()
            # hprev = post_activation 
            _ai = hidden_layer.pre_activation(h_prev)
            act_fn = self.act_fns[count]
            hi = hidden_layer.post_activation(act_fn) 
            h_prev = hi 
            # print(ai , hi)
            count += 1 
            # print(f"Not erroring at {count}" , file=sys.stderr)        
            # print("Layer" , count)
            # print(hprev)

        logits = (self.layers[count].pre_activation(h_prev))
        #  output = self.layer[count].forward(hprev , False)
        #  print(np.sum(hprev , axis=1 , keepdims=True))
        # print("Only Forward?" , logits , file=sys.stderr)
        return logits
    
    def backward(self, y_true, y_pred):
        """
        Backward propagation to compute gradients.
        
        Args:
            y_true: True labels
            y_pred: Predicted outputs
            
        Returns:
            return grad_w, grad_b
        """

        batch_size = len(y_true)
        # loss_derivative = self.loss_fn.derivative(y_pred , y_true) 
        # error_signal = self.output_activation.derivative(y_pred , loss_derivative)
        error_signal = self.loss_fn.derivative(y_ground = y_true , y_pred = y_pred , batch_size = batch_size)  # (For cross entropy - its softmax included , and for mse its identity)

        # last_layer = self.layers[-1]
        # grad_ai = np.transpose(error_signal)
        grad_ai = error_signal
        self.grad_w : list[np.ndarray[np.ndarray[np.float32]]] = []
        self.grad_b = []

        count = len(self.layers) - 1 
        while count > 0: 
            grad_Wi , grad_bi = self.layers[count].backward(grad_ai , batch_size) 
            self.grad_w.append(grad_Wi)
            self.grad_b.append(grad_bi)
            grad_hi = np.dot(grad_ai , np.transpose(self.layers[count].Wi))
            grad_ai = grad_hi * self.act_fns[count-1].derivative(self.layers[count-1].hi)
            count -= 1 

        grad_W0 , grad_b0 = self.layers[0].backward(grad_ai , batch_size)
        self.grad_w.append(grad_W0)
        self.grad_b.append(grad_b0)
        self.grad_w.reverse()
        self.grad_b.reverse()

        # print("grad_w\n" , (self.grad_w) , file=sys.stderr)
        # print("grad_b\n" , (self.grad_b) , file=sys.stderr)

        return (self.grad_w) , (self.grad_b)
    
    def update_weights(self , grad_w , grad_b , batch_size):
        """
        Update weights using the optimizer.
        """
        clipped_grad_w = [np.clip(dWi , -0.5 , 0.5) for dWi in grad_w]
        clipped_grad_b = [np.clip(dbi , -0.5 , 0.5) for dbi in grad_b]

        # count = len(self.layers) - 1 
        count = 0 
        for layer in self.layers:
            self.optimizer.update_params(layer.Wi , layer.bi , clipped_grad_w[count]/batch_size , clipped_grad_b[count]/batch_size , count , self.w_decay) 
            count += 1
            # count -= 1
    
    def train(self, X_train, y_train, epochs, batch_size):
        """
        Train the network for specified epochs.
        """
        X_total = X_train 
        y_total = y_train 

        # 80% for training and 20% for validation 
        X_valid = X_total[:int(0.2 * X_total.shape[0])]
        y_valid = y_total[:int(0.2 * y_total.shape[0])] 

        X_train = X_total[int(0.2 * X_total.shape[0]):]
        y_train = y_total[int(0.2 * y_total.shape[0]):] 

        # print(f"Training set size:{len(X_train)}")
        # print(f"Validation set size:{len(X_valid)}")

        total_inputs =  X_train.shape[0]
        total_batches = int(np.ceil(total_inputs / batch_size))

        for epoch in range(epochs):
            print(f"Epoch number: {epoch}")
            loss_epoch = 0.0 
            accuracy_epoch = 0 
            shuffle_indices = np.arange(total_inputs)
            np.random.shuffle(shuffle_indices)
            X_train , y_train = X_train[shuffle_indices] , y_train[shuffle_indices]
            global grad_w , grad_b
            count = 0 
            for batch in range(total_batches):
                start_index = batch * batch_size 
                end_index = min((batch + 1) * batch_size , total_inputs)
                act_batch_size = end_index - start_index 
                # print(f"Batch number: {batch}")
                # print(f"Batch size: {act_batch_size}")

                X_batch = X_train[start_index : end_index]
                y_batch = y_train[start_index : end_index]

                logits = self.forward(X_batch) 
                y_pred = (self.output_activation.evaluate(logits))
                # print("Logits:" , logits , "y_pred" , y_pred)
                # print("Predictions:" , self.prediction(y_pred))
                # print("Ground truth" , y_batch)

                loss = self.loss_fn.evaluate(y_pred, y_batch)
                accuracy = np.sum(self.prediction(y_pred) == np.argmax(y_batch , axis = 1))
                # print(f"Batch Loss: {loss}")
                # print(f"Batch correct predictions: {accuracy}")

                grad_w , grad_b = self.backward(y_batch , y_pred)
                self.update_weights(grad_w , grad_b , act_batch_size)

                loss_epoch += loss * act_batch_size
                accuracy_epoch += accuracy 
                count += 1 
                # wandb.log({
                # "neuron_grad0": np.mean(grad_w[len(self.layers)-1][0][:]),
                # "neuron_grad1": np.mean(grad_w[len(self.layers)-1][1][:]),
                # "neuron_grad2": np.mean(grad_w[len(self.layers)-1][2][:]),
                # "neuron_grad3": np.mean(grad_w[len(self.layers)-1][3][:]),
                # "neuron_grad4": np.mean(grad_w[len(self.layers)-1][4][:]),
                # "count": count})

            loss_epoch = loss_epoch / total_inputs
            total_accuracy = accuracy_epoch / total_inputs

            print(f"Total_loss per epoch: {loss_epoch}")
            print(f"Total_accuracy: {total_accuracy}")

            validation_loss , validation_accuracy , precision , recall , f1 , avg_recall , avg_precision , avg_f1 , logits = self.evaluate(X_valid , y_valid) 

            # wandb configs
            # y_true_conf = np.argmax(y_valid , axis=1).flatten().tolist()
            # y_pred_conf = self.prediction((self.output_activation.evaluate(logits))).flatten().tolist()
            # log_dict = {
            #     "epoch": epoch,
            #     "train_loss": loss_epoch,
            #     "train_accuracy": total_accuracy,
            #     # "val_loss": validation_loss,
            #     "val_accuracy": validation_accuracy,
            #     # "val_avg_precision": avg_precision,
            #     "val_avg_f1": avg_f1 ,
            #     # "val_avg_recall": avg_recall,
            #     # "confusion_matrix": wandb.plot.confusion_matrix(
            #     #     probs=None,
            #     #     y_true = y_true_conf,
            #     #     preds = y_pred_conf,
            #     #     class_names = ["0" , "1" , "2" , "3" , "4" , "5" , "6" , "7" , "8" , "9"]
            #     # ),
            #     "gradient_norms": np.linalg.norm(grad_w[len(self.layers) - 1]),
                
            # }
            # neurons = self.layers[0].hi.flatten()
            # fig, ax = plt.subplots(figsize=(8, 5))
            # bins=50 groups the values nicely. 
            # ax.hist(neurons, bins=50, color='crimson', edgecolor='black')
            # ax.set_title("Neurons")
            # ax.set_xlabel("Activation Value")
            # ax.set_ylabel("Frequency (Neuron Count)")
            # plt.tight_layout()
            # wandb.log(log_dict)
            # wandb.log({"dead neuron": wandb.Image(fig)})
            # plt.close(fig)
            # v = (grad_w[len(self.layers)-1][0][:])

        
            # wandb.log({
            #     "epoch": epoch,
            #     "train_loss": loss_epoch,
            #     "train_accuracy": total_accuracy,
            #     "val_loss": validation_loss,
            #     "val_accuracy": validation_accuracy,
            #     "val_precision": precision,
            #     "val_recall": recall,
            #     "val_f1": f1,
            #     "val_avg_recall": avg_recall,
            #     "val_avg_precision": avg_precision,
            #     "val_avg_f1": avg_f1,
            #     "confusion_matrix": wandb.plot.confusion_matrix(probs=None , y_true = y_true_conf , preds = y_pred_conf , class_names = ["0" , "1" , "2" , "3" , "4" , "5" , "6" , "7" , "8" , "9"])
            # })


            print(f"Validation Loss: {validation_loss}")
            print(f"Validation accuracy: {validation_accuracy}")

    def evaluate(self, X, y):
        """
        Evaluate the network on given data.
        """
        logits = self.forward(X) 
        # print(f"Logits:{len(logits)} , {len(logits[0])}" , logits)
        y_pred = self.output_activation.evaluate(logits)
        # print(f"ypred:{len(y_pred)} , {len(y_pred[0])}" , y_pred)
        loss = self.loss_fn.evaluate(y_pred , y)

        pred_labels = self.prediction(y_pred)
        true_labels = np.argmax(y , axis = 1)
        accuracy = np.mean(pred_labels == true_labels)


        # print("True label counts:", np.unique(true_labels, return_counts=True) , file=sys.stderr)
        # print("Predicted label counts:", np.unique(pred_labels, return_counts=True) , file=sys.stderr)

        precision = []
        recall = []
        f1 = []

        for label in range(y.shape[1]):
            true_positive = np.sum((pred_labels == label) & (true_labels == label)) 
            false_positive = np.sum((pred_labels == label) & (~(true_labels == label)))
            false_negative = np.sum((~(pred_labels == label)) & (true_labels == label))
            _true_negative = np.sum((~(pred_labels == label)) & (~(true_labels == label)))

            label_precision = true_positive / (true_positive + false_positive + 1e-14)
            label_recall = true_positive / (true_positive + false_negative + 1e-14)
            label_f1 = 0 if (label_recall + label_precision == 0) else (2 * (label_precision * label_recall))/(label_recall + label_precision)

            precision.append(label_precision)
            recall.append(label_recall)
            f1.append(label_f1)

        
        avg_precision = np.mean(precision)
        avg_recall = np.mean(recall)
        avg_f1 = np.mean(f1)
        # print("F1 score:" , avg_f1 , file=sys.stderr)

        return loss , accuracy , precision , recall , f1 , avg_recall , avg_precision , avg_f1 , logits
    
    def prediction(self , y_pred):
        # print("and Only Predict?" , y_pred , file=sys.stderr)
        return np.argmax(y_pred , axis = 1)
    
    def save(self):
        # wb = {}
        # for i , layer in enumerate(self.layers):
        #     wb[f'W{i}'] = layer.Wi 
        #     wb[f'b{i}'] = layer.bi
        wb = self.get_weights()
        np.save(self.model_path , wb)
        print(f"Model saved successfully to {self.model_path}")

    def load(self , model_data):
        # _count = 0 
        # if isinstance(model_data , np.ndarray) and model_data.shape == ():
        #     model_data = model_data.item()
        # for i , layer in enumerate(self.layers):
        #     if f'W{i}' in model_data and f'b{i}' in model_data:
        #         layer.Wi =model_data[f'W{i}']
        #         # print("LayerWs", layer.Wi , file=sys.stderr)
        #         layer.bi = model_data[f'b{i}']
        #         # print("Layerbs" , layer.bi , file=sys.stderr)
        #     else:
        #         raise KeyError(f"Missing weights and biases for layer {i}")
        wb = model_data.item()
        self.set_weights(wb)
        print("Model parameters loaded successfully")

    def get_weights(self):
        d = {}        
        # self.grad_w.reverse()
        # self.grad_b.reverse()
        for i, layer in enumerate(self.layers):
            d[f"W{i}"] = (layer.Wi)
            d[f"b{i}"] = (layer.bi)
        return d

    def set_weights(self, weight_dict):
        for i, layer in enumerate(self.layers):
            # print(f"Okay bro{i}" , file=sys.stderr)
            w_key = f"W{i}"
            b_key = f"b{i}"
            if w_key in weight_dict:
                layer.Wi = weight_dict[w_key].copy()
                # print("LayerW", layer.Wi , file=sys.stderr)
            if b_key in weight_dict:
                layer.bi = weight_dict[b_key].copy()
                # print("Layerb" , layer.bi , file=sys.stderr)
