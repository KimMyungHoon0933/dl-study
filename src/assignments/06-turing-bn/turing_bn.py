import numpy as np, sklearn.datasets

import matplotlib.pyplot as plt

import sys
sys.path.insert(
    0,
    r"../02-shallow-neural-network"
)

from shallow_nn import plot_decision_boundary
sys.path.insert(
    0,
    r"../01-logistic-regression"
)
from logistic_regression import initialize, optimize, predict as logistic_predict   
from logistic_regression import propagate as logistic_propagate

sys.path.insert(
    0,
    r"../03-deep-neural-nn"
)
from deep_nn import L_model_forward,L_model_backward,sigmoid,relu,L_layer_model,predict,update_parameters

from deep_nn import cost_function_plot,accuracy_plot,flatten_grads,flatten_parame,compute_cost
from deep_nn import linear_forward,linear_activation_forward,linear_backward

import numpy as np, sklearn.datasets
import time

