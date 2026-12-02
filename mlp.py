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
    {"name": "MLP 3", "hidden": (50, 50),  "activation": "relu",     "solver": "adam", "lr": 0.001},
    {"name": "MLP 4", "hidden": (50, 50),  "activation": "tanh",     "solver": "adam", "lr": 0.001},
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


# Table printing
# takes a title and a dict of {model name: (MSE, MAE, R2)}.
# prints one metrics table (one row per model).
def print_table(title, results):
    print(f"\n{title}")
    print(f"{'Model':<10}{'MSE':>12}{'MAE':>12}{'R2':>12}")
    for name, (mse, mae, r2) in results.items():
        print(f"{name:<10}{mse:>12.4f}{mae:>12.4f}{r2:>12.4f}")


# main
# loads and splits the data 80/20, standardizes the inputs, trains the
#       five MLP configurations plus an OLS baseline from assignment 3,
#       and prints the configuration summary and the training/test tables
def main():
    X, y = load_data()

    #training split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_test, mu, sigma = standardize(X_train, X_test)

    print(f"Dataset: {len(X)} examples, {X.shape[1]} features")
    print(f"Training: {len(X_train)} examples, Testing: {len(X_test)} examples")

    #OLS baseline from Assignment 3
    ols = LinearRegression().fit(X_train, y_train)
    train_results = {"OLS (A3)": evaluate(y_train, ols.predict(X_train))}
    test_results = {"OLS (A3)": evaluate(y_test, ols.predict(X_test))}

    # Train each MLP configuration and record its metrics
    print(f"\n{'Model':<8}{'Layers':>7}{'Hidden':>11}{'Activation':>12}{'Solver':>8}"
          f"{'LR':>8}{'Epochs':>8}{'Iterations':>12}{'Converged':>11}")
    for config in CONFIGS:
        model = build_model(config).fit(X_train, y_train)
        mlp = model.regressor_

        # sklearn n_iter_ counts epochs; one iteration = one mini-batch update?
        epochs = mlp.n_iter_
        iterations = epochs * math.ceil(len(X_train) / min(200, len(X_train)))
        converged = epochs < MAX_EPOCHS

        print(f"{config['name']:<8}{mlp.n_layers_ - 1:>7}{str(config['hidden']):>11}"
              f"{config['activation']:>12}{config['solver']:>8}{config['lr']:>8}"
              f"{epochs:>8}{iterations:>12}{str(converged):>11}")

        train_results[config["name"]] = evaluate(y_train, model.predict(X_train))
        test_results[config["name"]] = evaluate(y_test, model.predict(X_test))

    print_table("Training set metrics", train_results)
    print_table("Test set metrics", test_results)


if __name__ == "__main__":
    main()
