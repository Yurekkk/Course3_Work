import numpy as np
from abc import ABC, abstractmethod

"""
Loss.derivative is actually a gradient, but who cares.
"""

class Loss(ABC):
    @staticmethod
    def assert_size(y_true: np.ndarray, y_pred: np.ndarray) -> None:
        shape1 = np.shape(y_true)
        shape2 = np.shape(y_pred)
        if shape1 != shape2:
            raise ValueError(f"Arrays are of different sizes! Shape of y_true is {shape1}, shape of y_pred is {shape2}.")

    @staticmethod
    @abstractmethod
    def function(y_true: np.ndarray, y_pred: np.ndarray) -> np.floating: ...

    @staticmethod
    @abstractmethod
    def derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray: ...

class MSE(Loss):
    @staticmethod
    def function(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return np.mean(np.square(y_true - y_pred))
    
    @staticmethod
    def derivative(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return 2 * (y_true - y_pred) / np.size(y_true)
    
    f = function; df = derivative
mean_squared_error = MeanSquaredError = mse = MSE

class MAE(Loss):
    @staticmethod
    def function(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def derivative(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return np.sign(y_true - y_pred) / np.size(y_true)
    
    f = function; df = derivative
mean_absolute_error = MeanAbsoluteError = mae = MAE

class MAPE(Loss):
    @staticmethod
    def function(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return 100 * np.mean(np.abs((y_true - y_pred) / y_true))
    
    @staticmethod
    def derivative(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return 100 * np.sign(y_true - y_pred) / y_true / np.size(y_true)
    
    f = function; df = derivative
mean_absolute_percentage_error = MeanAbsolutePercentageError = mape = MAPE

class MSLE(Loss):
    @staticmethod
    def function(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return np.mean(np.square(np.log(y_true + 1) - np.log(y_pred + 1)))
    
    @staticmethod
    def derivative(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return 2 * (np.log(y_true + 1) - np.log(y_pred + 1)) / \
            (- y_pred - 1) / np.size(y_true)
    
    f = function; df = derivative
mean_squared_logarithmic_error = MeanSquaredLogarithmicError = msle = MSLE

class SMAE:
    def __init__(self, delta):
        self.delta = delta

    def function(self, y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        func = np.vectorize(
            lambda er: np.square(er) / 2 if er <= self.delta else \
            self.delta * np.abs(er) - self.delta**2 / 2
        )
        return np.mean(func(y_true - y_pred))
    
    def derivative(self, y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        func = np.vectorize(
            lambda er: er if er <= self.delta else \
            self.delta * np.sign(er)
        )
        return func(y_true - y_pred) / np.size(y_true)
    
    f = function; df = derivative
smooth_mean_absolute_error = SmoothMeanAbsoluteError = huber = Huber = smae = SMAE

class CE(Loss):
    @staticmethod
    def function(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return - np.mean(y_true * np.log(y_pred) + (np.ones(y_true.shape) - \
                        y_true) * np.log(np.ones(y_true.shape) - y_pred))
    
    @staticmethod
    def derivative(y_true, y_pred):
        Loss.assert_size(y_true, y_pred)
        return (y_true / y_pred - (np.ones(y_true.shape) - y_true) / \
                (np.ones(y_true.shape) - y_pred)) / np.size(y_true)

    f = function; df = derivative
crossentropy = Crossentropy = CE
