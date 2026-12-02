# Optuna implementation

Optuna is used to automatically optimize the hyperparameters of your machine learning model. You have been given the training process of a neural network using torch. We want to use our water potability dataset to train the model to detect if you can drink the water given certain parameters. The files included are 
* a main.py file which will call all our other functions to train the model.
* A model.py file which contains the definition of our model.
* A predict.py file which contains the function to run the model on a given dataset.
* A train.py file which contains the function to train your machine learning model

At this point, if you run the main.py file you will train your machine learning model with certain hyperparameters and test it on the test set.

To start implementing Optuna we work in our "main.py" file.

## imports

```
    import optuna
```

## Start a study 

In your main function create a study.

```
study_name = "Example"
        study = optuna.create_study(
            study_name=study_name,
            direction="minimize", 
            sampler = optuna.samplers.TPESampler(),
            pruner = optuna.pruners.MedianPruner(n_warmup_steps = 5, n_startup_trials = 5)
            )
```

To create a study, you can use the optuna.create_study function. It has the following parameters:
- study_name: The name of the study.
- direction: This can be "minimize" or "maximize" depending on what you want to optimize.
- sampler: The type of search used for the hyperparameter tuning. More information about the different samplers can be found [here](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html)
- pruner: The type of pruner used to prune trials. This determines when certain trials do not preform well and can be cut short. More information about the different pruners can be found [here](https://optuna.readthedocs.io/en/stable/reference/pruners.html)

Once you created your study, you can start the optimization process with the following command

```
study.optimize(objective_function, n_trials=10 )
```

- Objective_function: the name of the function which needs to be optimized. This function contains the training process and returns the value you want to optimize, in our case this is the validation loss.
- n_trials: The number of trials that are executed.
- There are some optional parameters you can set here. For example the "directions" parameter lets you add multiple objectives for optimization instead of only one. To learn more about these parameters follow this [link](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html#optuna.create_study)

## The objective function

As mentioned, the objective function contains the process which needs to be optimized. This is a function you create yourself and feed to the study. Optuna has a type of variable called a trial. A trial contains all information about this loop of the objective function. To be able to access the functionality and parameters of Optuna for your trial it is given as an input variable to the objective function.

```
def objective_function(trial:optuna.trial.Trial):
    // objective functionality
```

Our process is optimized by changing certain hyperparameters which influence the results of our objective function. The optimization process chooses these hyperparameters through "suggest" functions in your objective function. At this point in the code optuna will choose a value for the given variable, depending on the choice options. Here are two examples. To find out more about suggest functions follow this [link](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html#optuna.trial.Trial)

```
integer = trial.suggest_int("integer_name", min_value, max_value)  
float_value = trial.suggest_float("float_name", min_value, max_value)
```
The last property of our objective function is the objective function. This is the metric which we want to optimize. In our example this is the lowest validation loss of the training loop. This corresponds with the best saved model. If we are working with multi objective optimization, the return value is a tuple containing the different metrics to be optimized.

```
def objective_function(trial:optuna.trial):
    // functionality
    return best_validation_loss
```

## pruning

If you have implemented the above code, you can already run a hyperparameter search. However, at this point no pruning will be done, which can make the search unnecessarily long. The implementation of the pruning is included in the training loop. Our training loop thus needs the trial variable as input. This trial has a report function which takes the optimization metric and the current epoch. These reported values are then used when running the .should_prune() function. If according to the pruner, this optimization metric does not perform up to par, it will stop the trial and throw an error, after continuing to the next trial. The pruner is implemented with the following code.

```
    trial.report(val_loss, epoch)
    if trial.should_prune():
        raise optuna.exceptions.TrialPruned()
```

## Analysing your study

When the study is done, we can access certain variables and create certain plots to analyze the results of the study. This is done after our study.optimize call.

### looking at parameters
First, to get the parameters of the best performing trial of the study, we can implement the following code.

```
best_trial = study.best_trial
print("best trial: " + str(best_trial.value))
for key, value in best_trial.params.items():
        print("     {}: {}".format(key, value))
```

When working with multiple optimization metrics, the result of the optimization is not a single best trial, rather a pareto front of the optimization. This pareto front is can be accessed through the study.best_trials parameter which contains a list of the best performing trials. More information about multi objective optimization with Optuna can be found [here](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/002_multi_objective.html).

### creating plots
To visualize some interesting plots we can use the visualizations of the optuna library. To find an overview of the different available plots you can follow this [link](https://optuna.readthedocs.io/en/stable/reference/visualization/index.html). Here you can find two examples.

```
fig1 = optuna.visualization.plot_optimization_history(study)
fig2 = optuna.visualization.plot_param_importances(study)
```
These are plotly figures which show the results of the objective function over time and the importance of the different parameters used in the study. The plots can be saved as an html file.

```
file_dir = "example_directory/graphs"
fig1.write_html(file_dir + "_optimization_history.html")
fig2.write_html(file_dir + "_params_importance.html")
```




