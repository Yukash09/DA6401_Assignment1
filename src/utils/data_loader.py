"""
Data Loading and Preprocessing
Handles MNIST and Fashion-MNIST datasets
"""

from keras.datasets import fashion_mnist , mnist
import numpy as np


def load_data(data_type):
    if data_type == "mnist":
        (X_train , y_train) , (X_test , y_test) = mnist.load_data()
    elif data_type == "fashion_mnist":
        (X_train , y_train) , (X_test , y_test) = fashion_mnist.load_data()

    return (X_train , y_train) , (X_test , y_test)

