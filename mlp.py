import math

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler



# CCPP columns: AT (temperature), V (exhaust vacuum),
# AP (ambient pressure), RH (relative humidity), PE (net output, in MW)
TARGET = "PE"
MAX_EPOCHS = 2000

# five MLP configurations
# MLP 1 and 2 has 2 layers, 1 hidden and 1 output
# MLP 3, 4, and 5 has 3 layers, 2 hidden and 1 output
CONFIGS = [
    {"name": "MLP 1", "hidden": (10,),     "activation": "relu",     "solver": "adam", "lr": 0.001},
    {"name": "MLP 2", "hidden": (50,),     "activation": "relu",     "solver": "adam", "lr": 0.001},
    {"name": "MLP 4", "hidden": (50, 50),  "activation": "tanh",     "solver": "adam", "lr": 0.001},
    {"name": "MLP 3", "hidden": (50, 50),  "activation": "relu",     "solver": "adam", "lr": 0.001},
    {"name": "MLP 5", "hidden": (50, 50),  "activation": "logistic", "solver": "adam", "lr": 0.001},
]



# Data loading
# takes the CSV file name inside the CCPP folder
# reads the dataset and splits it into inputs and target
# returns X (9568 x 4 DataFrame of inputs), y (Series of PE in MW)
def load_data(filename="Folds5x2_pp.csv"):
    path = Path(__file__).resolve().parent / "CCPP" / filename
    df = pd.read_csv(path)
    return df.drop(columns=TARGET), df[TARGET]




# Standardization
# takes training and test inputs
# computes mean and std from the TRAINING set only
#       and applies x = (x - mu) / sigma to both sets
# returns standardized training inputs, standardized test inputs, mu, sigma
def standardize(X_train, X_test):
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0, ddof=0)
    return (X_train - mu) / sigma, (X_test - mu) / sigma, mu, sigma


# Model builder
# take one configuration dict from CONFIGS
# will builds an MLPRegressor 
# return the unfitted model.
def build_model(config):
    mlp = MLPRegressor(
        hidden_layer_sizes=config["hidden"],
        activation=config["activation"],
        solver=config["solver"],
        learning_rate_init=config["lr"],
        max_iter=MAX_EPOCHS,
        random_state=42,
    )
    return TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())


# evaluation
# take actual and predicted outputs.
# computes the regression metrics required by the assignment.
# returns (MSE, MAE, R2).
def evaluate(y_actual, y_predicted):
    return (mean_squared_error(y_actual, y_predicted),
            mean_absolute_error(y_actual, y_predicted),
            r2_score(y_actual, y_predicted))


