import numpy as np

class Regularizer:
    def __init__(self, alpha: int = 0.01):
        self.alpha = alpha

class L1(Regularizer):
    def __call__(self, parameters: np.ndarray):
        """Calculate a change that needs to be applied to the passed parameters."""
        return - np.sign(parameters) * self.alpha

class L2(Regularizer):
    def __call__(self, parameters: np.ndarray):
        """Calculate a change that needs to be applied to the passed parameters."""
        return - parameters * self.alpha * 2

class L1L2(Regularizer):
    def __init__(self, l1: int = 0.01, l2: int = 0.01):
        self.l1 = l1
        self.l2 = l2

    def __call__(self, parameters: np.ndarray):
        """Calculate a change that needs to be applied to the passed parameters."""
        return - np.sign(parameters) * self.l1 - parameters * self.l2 * 2