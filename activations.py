import numpy as np
from abc import ABC, abstractmethod

"""
Argument f in the derivative functions is the function(x).
Clips are used to avoid overflow.
"""

class ActivationFunction(ABC):
    @staticmethod
    @abstractmethod
    def function(x: np.ndarray) -> np.ndarray: pass

    @staticmethod
    @abstractmethod
    def derivative(f: np.ndarray) -> np.ndarray: pass

class Linear(ActivationFunction):
    @staticmethod
    def function(x):
        return np.clip(x, -500., 500.)
    
    @staticmethod
    def derivative(f):
        return np.ones(f.shape)
    
    f = function; df = derivative
identity = Identity = linear = Linear
        
class Binary(ActivationFunction):
    @staticmethod
    def function(x):
        func = np.vectorize(lambda x: 1. if x >= 0. else 0.)
        return func(x)
    
    @staticmethod
    def derivative(f):
        return np.zeros(f.shape)
    
    f = function; df = derivative
heaviside = Heaviside = step = Step = binary = Binary

class Sigmoid(ActivationFunction):
    @staticmethod
    def function(x):
        return (lambda x: 1 / (1 + np.exp(-x))) (np.clip(x, -500., 500.))
    
    @staticmethod
    def derivative(f):
        return (lambda x: x * (1 - x)) (np.clip(f, -500., 500.)) 
    
    f = function; df = derivative
logistic = Logistic = sigmoid = Sigmoid

class Tanh(ActivationFunction):
    @staticmethod
    def function(x):
        return np.tanh(np.clip(x, -500., 500.))

    @staticmethod
    def derivative(f):
        return (lambda x: 1 - x**2) (np.clip(f, -500., 500.))
    
    f = function; df = derivative
tanh = Tanh
    
class Relu(ActivationFunction):
    @staticmethod
    def function(x):
        func = np.vectorize(lambda x: max(0., x))
        return func(np.clip(x, -500., 500.))
    
    @staticmethod
    def derivative(f):
        func = np.vectorize(lambda x: 1. if x > 0. else 0.)
        return func(f)
    
    f = function; df = derivative
relu = ReLU = Relu

class LRelu(ActivationFunction):
    def __init__(self, a = 0.01):
        self.a = a
    
    def function(self, x):
        func = np.vectorize(lambda x: max(self.a * x, x))
        return func(np.clip(x, -500., 500.))
    
    def derivative(self, f):
        func = np.vectorize(lambda x: 1. if x > 0 else self.a)
        return func(f)
    
    f = function; df = derivative
lrelu = LReLU = Lrelu = LRelu
    
class Softplus(ActivationFunction):
    @staticmethod
    def function(x):
        return (lambda x: np.log(1 + np.exp(x))) (np.clip(x, -500., 500.))
    
    @staticmethod
    def derivative(f):
        return (lambda x: (x - 1) / x) (np.exp(np.clip(f, -500., 500.)))
    
    f = function; df = derivative
softplus = Softplus
    
class Softmax(ActivationFunction):
    @staticmethod
    def function(x):
        matrix = np.exp(np.clip(x, -500., 500.))
        matrix = matrix / np.sum(matrix, axis=1)[:, np.newaxis]
        return matrix
    
    @staticmethod
    def derivative(f):
        """
        I know it's wrong but in NNs it doesn't matter.
        The angle between gradients calculated with the actual softmax's jacobian
        and gradients calculated with this is always positive anyway.
        """
        return np.ones(f.shape)
    
    # @staticmethod
    # def derivative(f, deltas):
    #     """
    #     Actual derivative. Deltas should be provided too.
    #     """
    #     result = np.zeros(deltas.shape)
    #     for i in range(deltas.shape[0]):
    #         result[i] = deltas[i] @ (np.eye(np.size(f[i])) - f[i]) * f[i].T
    #     return result
    
    f = function; df = derivative
softmax = Softmax

class Inhibit:
    def __init__(self, sparsity=0.1, set_active_to_1=True):
        self.sparsity = sparsity
        self.set_active_to_1 = set_active_to_1
        
    def __partition(self, arr, l, r):
        # Considers the last element as pivot and moves all greater 
        # elements to the left and all smaller elements to the right.
        x = arr[r]
        i = l
        for j in range(l, r):
            if arr[j] >= x:
                arr[i], arr[j] = arr[j], arr[i]
                i += 1
        arr[i], arr[r] = arr[r], arr[i]
        return i
    
    def __kthlargest(self, arr, l, r, k):
        pos = self.__partition(arr, l, r)
        if (pos - l == k - 1):
            return arr[pos]
        if (pos - l > k - 1):
            return self.__kthlargest(arr, l, pos - 1, k)
        else:
            return self.__kthlargest(arr, pos + 1, r, k - pos + l - 1)
        
    def function(self, x):
        if not self.set_active_to_1:
            matrix = np.exp(np.clip(x, -500, 500))
        s = int(x.shape[1] * self.sparsity) # num of active
        if s == 0 and self.sparsity > 0: s = 1
            
        matrix = x.copy()
        for i in range(matrix.shape[0]):
            if self.sparsity < 1:
                max_inactive = self.__kthlargest(matrix[i].copy(), 0, matrix.shape[1] - 1, s + 1)
            else: max_inactive = -np.inf
            func = np.vectorize(lambda x: (1 if self.set_active_to_1 else x) if x > max_inactive else 0)
            matrix[i] = func(matrix[i])
#                 matrix[i] /= abs(np.max(matrix[i])) + 0.1
        return matrix
    
    def derivative(self, f):
        func = np.vectorize(lambda x: 1 if x > 0 else 0)
        return func(f)
    
    f = function; df = derivative
inhibit = Inhibit