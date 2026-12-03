# Model exercises

These exercises will start from a basic model training structure using pytorch. The folder contains 5 python files.

- main.py: This file contains the main model training flow, which calls all other files to train a simple neural network using hard coded hyperparameters. It also contains a function to create a graph of the validation loss during training.
- data_utils.py: This file contains all functions needed to load and preprocess the water potability dataset.
- model.py: This file contains the creation of the neural network using pytorch.
- train.py: This file contains the training function to train the neural network.
- predict.py: This file contains the function to run the model on a given dataset.

These exercises will show you how to automate your model training process using Optuna and MLflow. First implement Optuna using the optuna.md file in the tutorials folder. Then, learn how to use experiment tracking of your machine learning models using mlflow with the mlflow.md file. After completing both, you can learn how to make them fit together well using the optuna_and_mlflow_combination.md file.