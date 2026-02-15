"""
Data Loading and Preprocessing
Handles MNIST and Fashion-MNIST datasets
"""

from keras.datasets import fashion_mnist , mnist
import numpy as np
# from sklearn.preprocessing import OneHotEncoder


def load_data(data_type):
    if data_type == "mnist":
        (X_train , y_train) , (X_test , y_test) = mnist.load_data() # we get 28x28 input , then 1 output and this for n such data points. 
    elif data_type == "fashion_mnist":
        (X_train , y_train) , (X_test , y_test) = fashion_mnist.load_data()

    X_train = X_train.astype(np.float64)
    X_test = X_test.astype(np.float64)

    X_train = X_train.reshape(-1 , 28*28) / 255.0  # We need to normalize as a preprocessing 
    X_test = X_test.reshape(-1 , 28*28) / 255.0 

    # encoder = OneHotEncoder()
    # y_test = encoder.fit_transform(y_test)
    # y_train = encoder.fit_transform(y_train)

    # One hot encoding using identity matrix
    y_test = np.eye(10)[y_test]
    y_train = np.eye(10)[y_train]

    return (X_train , y_train) , (X_test , y_test)

