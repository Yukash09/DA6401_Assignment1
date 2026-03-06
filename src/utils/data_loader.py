"""
Data Loading and Preprocessing
Handles MNIST and Fashion-MNIST datasets
"""

from keras.datasets import fashion_mnist , mnist
import numpy as np
# import wandb
# from sklearn.preprocessing import OneHotEncoder


def load_data(data_type):
    if data_type == "mnist":
        (X_train , y_train) , (X_test , y_test) = mnist.load_data() # we get 28x28 input , then 1 output and this for n such data points. 
    elif data_type == "fashion_mnist":
        (X_train , y_train) , (X_test , y_test) = fashion_mnist.load_data()

    # datarun1 = wandb.init(project="DA6401_Assignment1" , name="Dataset" , id="bwa5oa1z") 

    # seen = [0 for i in range(10)]
    # images = []

    # for count in range(10):
    #     class_img = []
    #     for i in range(len(X_train)):
    #         if seen[count] >= 5:
    #             break
    #         if y_train[i] == count:
    #             seen[count] += 1 
    #             class_img.append(wandb.Image(X_train[i]))
    #             # table.add_data(wandb.Image(X_train[count]) ,y_train[count])
    #     images.append(class_img)

    # row = [f"Class {i+1}" for i in range(10)]
    # column = [f"Image {i+1}" for i in range(5)]
    # print("Image size" , len(images) , len(images[0]))
    # table = wandb.Table(rows=row , columns=column , data=images)

    # wandb.log({"Dataset Table" : table})
    # datarun1.finish()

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

