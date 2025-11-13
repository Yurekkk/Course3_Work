import numpy as np

class Initializer:
    def __init__(self, seed = None):
        self.seed = seed

    def __handle_seed(f):
        def wrapper(self, *args, **kwargs):
            if self.seed: 
                state = np.random.get_state()
                np.random.seed(self.seed)
            to_return = f(self, *args, **kwargs)
            if self.seed: 
                np.random.set_state(state)
            return to_return
        return wrapper

class RandomNormal:
    def __init__(self, mean: float = 0., var: float = 1., seed: int = None):
        self.mean = mean
        self.var = var
        self.seed = seed

    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        return np.random.normal(self.mean, self.var, shape)
    
class RandomUniform:
    def __init__(self, l: float = -1., r: float = 1., seed: int = None):
        self.l = l
        self.r = r
        self.seed = seed

    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        return np.random.uniform(self.l, self.r, shape)
    
class GlorotNormal(Initializer):
    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        var = np.sqrt(2 / np.sum(shape))
        return np.random.normal(0., var, shape)
    
class GlorotUniform(Initializer):
    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        limit = np.sqrt(6 / np.sum(shape))
        return np.random.uniform(-limit, limit, shape)
    
class HeNormal(Initializer):
    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        var = np.sqrt(2 / shape[0])
        return np.random.normal(0., var, shape)
    
class HeUniform(Initializer):
    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        limit = np.sqrt(6 / shape[0])
        return np.random.uniform(-limit, limit, shape)
    
class LecunNormal(Initializer):
    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        var = np.sqrt(1 / shape[0])
        return np.random.normal(0., var, shape)
    
class LecunUniform(Initializer):
    @Initializer._Initializer__handle_seed
    def __call__(self, shape):
        limit = np.sqrt(3 / shape[0])
        return np.random.uniform(-limit, limit, shape)
    
class Zeros:
    def __call__(self, shape):
        return np.zeros(shape)
    
class Ones:
    def __call__(self, shape):
        return np.ones(shape)
    
class Constant:
    def __init__(self, value: int):
        self.value = value

    def __call__(self, shape):
        return np.full(shape, self.value)
