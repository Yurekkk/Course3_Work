import numpy as np
from abc import ABC, abstractmethod

class Metric(ABC):
    @staticmethod
    def assert_size(y_true: np.ndarray, y_pred: np.ndarray) -> None:
        shape1 = np.shape(y_true)
        shape2 = np.shape(y_pred)
        if shape1 != shape2:
            raise ValueError(f"Arrays are of different sizes! Shape of y_true is {shape1}, shape of y_pred is {shape2}.")

    @staticmethod
    @abstractmethod
    def function(y_true: np.ndarray, y_pred: np.ndarray) -> np.floating: pass

class MSE(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return np.mean(np.square(y_true - y_pred))
    f = function
mean_squared_error = MeanSquaredError = mse = MSE

class MAE(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return np.mean(np.abs(y_true - y_pred))
    f = function
mean_absolute_error = MeanAbsoluteError = mae = MAE

class MAPE(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return 100 * np.mean(np.abs((y_true - y_pred) / y_true))
    f = function
mean_absolute_percentage_error = MeanAbsolutePercentageError = mape = MAPE

class MSLE(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return np.mean(np.square(np.log(y_true + 1) - np.log(y_pred + 1)))
    f = function
mean_squared_logarithmic_error = MeanSquaredLogarithmicError = msle = MSLE

class SMAE:
    def __init__(self, delta):
        self.delta = delta

    def function(self, y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        func = np.vectorize(
            lambda er: np.square(er) / 2 if er <= self.delta else \
            self.delta * np.abs(er) - self.delta**2 / 2
        )
        return np.mean(func(y_true - y_pred))
    f = function
smooth_mean_absolute_error = SmoothMeanAbsoluteError = huber = Huber = smae = SMAE

class RMSE(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return np.sqrt(np.mean(np.square(y_true - y_pred)))
    f = function
root_mean_squared_error = RootMeanSquaredError = rmse = RMSE

class CE(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return - np.mean(y_true * np.log(y_pred) + (np.ones(y_true.shape) - \
                        y_true) * np.log(np.ones(y_true.shape) - y_pred))
    f = function
crossentropy = Crossentropy = ce = CE

class BinAcc(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return np.float64(1 - np.count_nonzero(np.round(y_true) - \
                    np.round(y_pred)) / y_true.shape[0])
    f = function
binary_accuracy = BinaryAccuracy = BinAcc

class CatAcc(Metric):
    @staticmethod
    def function(y_true, y_pred):
        Metric.assert_size(y_true, y_pred)
        return np.float64(1 - np.count_nonzero(np.argmax(y_true, axis=1) - \
                    np.argmax(y_pred, axis=1)) / y_true.shape[0])
    f = function
categorical_accuracy = CategoricalAccuracy = CatAcc
