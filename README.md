# Using the `NASLib` benchmark

## Introduction
This is a fork from the original `NASLib` repository, with minimal changes to incorporate the proposed heat kernel, as well as run experiments more smoothly.

## Installation
To install the required dependencies, please refer to the [original README.md file](./README_original.md). Our fork only needs a few additional dependencies that can be installed as follows: `pip install simplejson hydra-core wandb termcolor`.

## Usage
To run the GP regression, execute the following command:
```bash
python naslib/runners/predictors/runner.py
```
which will use the values from the associated [config file](./naslib/runners/predictors/predictor_config.yaml). All experiments will be automatically saved using Weights & Biases, and large parallel experiments can be run using the associated [bash script](./scripts/heat_kernels/regression.sh), which contains all the experiments from the paper.

To run the BO loop, execute the following command:
```bash
python naslib/runners/nas_predictors/runner.py
```
which will use the values from the associated [config file](./naslib/runners/nas_predictors/discrete_config.yaml). All experiments will be automatically saved using Weights & Biases, and large parallel experiments can be run using the associated [bash script](./scripts/heat_kernels/bo.sh), which contains all the experiments from the paper.