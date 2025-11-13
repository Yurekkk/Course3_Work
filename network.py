import losses, metrics, layers, history
import activations as act
import numpy as np
from tqdm import tqdm
from incravrg import IncrAvrg
from time import time

class Network:

    # tqdm constants
    __smoothing = 0.01
    __bar_format = '{l_bar}{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}'

    def __init__(self, input_layer: layers.Layer, output_layer: layers.Layer):
        if type(input_layer) is not layers.InputLayer: 
            raise ValueError("First layer must be of type InputLayer.")
        self.input_layer = input_layer
        self.output_layer = output_layer
        self.input = None 
        self.output = None
        self.true_output = None
        self.initialized = False
        self.compiled = False

    def compile(self, 
                loss: losses.Loss, 
                metrics: list[metrics.Metric] = [], 
                metrics_precision: int = 4):
        if not self.initialized: self.initialize()
        self.loss_func = loss
        self.metrics = metrics
        self.metrics_precision = metrics_precision
        self.compiled = True

    def initialize(self):
        curr_layer = self.input_layer.next_layer
        while curr_layer:
            curr_layer.initialize(network = self)
            curr_layer = curr_layer.next_layer
        self.initialized = True

    def pretrain(self, input_matrix: np.ndarray = None):
        """Trash."""
        if input_matrix is not None: self.input = input_matrix
        self.input_layer.output = self.input
        curr_layer = self.input_layer.next_layer
        while curr_layer:
            curr_layer.pretrain(curr_layer.previous_layer.output)
            curr_layer.feedforward()
            curr_layer = curr_layer.next_layer

    def __feedforward(self, input_matrix: np.ndarray = None) -> np.ndarray:
        if input_matrix is not None: self.input = input_matrix
        self.input_layer.output = self.input
        curr_layer = self.input_layer.next_layer
        while curr_layer:
            curr_layer.feedforward()
            curr_layer = curr_layer.next_layer
        self.output = self.output_layer.output
        return self.output

    def __calculate_deltas(self, loss_df: np.ndarray):
        self.output_layer.deltas = loss_df
        curr_layer = self.output_layer
        while type(curr_layer) is not layers.InputLayer:
            curr_layer.calculate_deltas()
            curr_layer = curr_layer.previous_layer

    def __update_weights(self):
        curr_layer = self.input_layer.next_layer
        while curr_layer:
            curr_layer.update_weights()
            curr_layer = curr_layer.next_layer

    def __create_loss_metrics_dict(self):
        dct = {}
        for loss_metric in [self.loss_func, *self.metrics]:
            if isinstance(loss_metric, type):
                dct[loss_metric.__name__] = IncrAvrg()
            else: dct[loss_metric.__class__.__name__] = IncrAvrg()
        return dct

    def __incr_loss_and_metrics(self, dct, y_true, y_pred):
        if isinstance(self.loss_func, type):
            dct[self.loss_func.__name__] &= self.loss_func.f(y_true, y_pred)
        else: dct[self.loss_func.__class__.__name__] &= self.loss_func.f(y_true, y_pred)
        for metric in self.metrics:
            if isinstance(metric, type):
                dct[metric.__name__] &= metric.f(y_true, y_pred)
            else: dct[metric.__class__.__name__] &= metric.f(y_true, y_pred)

    
    def __make_info(self, loss_metrics_dct, val_loss_metrics_dct = None):
        string = ' | '.join(f"{key}: {value:.{self.metrics_precision}f}" \
                             for key, value in loss_metrics_dct.items())
        if val_loss_metrics_dct is not None:
            string += ' | ' + ' | '.join(f"val_{key}: {value:.{self.metrics_precision}f}" \
                                for key, value in val_loss_metrics_dct.items())
        return string
    
    def __create_data_gen(self, data, steps, batch_size):
        data_size = data.shape[0]
        if batch_size is None: batch_size = data_size
        if steps is None: steps = data_size // batch_size + 1
        indices = range(0, batch_size)
        for _ in range(steps):
            yield data[indices]
            if indices.stop + batch_size <= data_size:
                indices = range(indices.start + batch_size, 
                                indices.stop + batch_size)
            else: indices = range(indices.stop - data_size, 
                                  batch_size - (data_size - indices.stop))
                
    def __handle_keyboard_interrupt(f):
        def wrapper(*args, **kwargs):
            try: return f(*args, **kwargs)
            except KeyboardInterrupt:
                print(f"Function '{f.__name__}' stopped.")
                return None
        return wrapper
    
    def __fit_step(self, X_gen, Y_gen, loss_metrics_dct):
        X_batch = next(X_gen)
        Y_batch = next(Y_gen)

        self.__feedforward(X_batch)
        loss_df = self.loss_func.df(Y_batch, self.output)
        self.true_output = Y_batch
        self.__calculate_deltas(loss_df)
        self.__update_weights()

        self.__incr_loss_and_metrics(loss_metrics_dct, Y_batch, self.output)
    
    def __validate(self, X_val_gen, Y_val_gen, val_loss_metrics_dct):
        X_val_batch = next(X_val_gen)
        Y_val_batch = next(Y_val_gen)

        self.__feedforward(X_val_batch)

        self.__incr_loss_and_metrics(val_loss_metrics_dct, Y_val_batch, self.output)
    
    @__handle_keyboard_interrupt
    def fit(self,
            X: np.ndarray, 
            Y: np.ndarray, 
            epochs: int = 1, 
            steps: int = None, 
            batch_size: int = None, 
            progress_bar: bool = True, 
            graphs: bool = False, 
            mininterval = 0.1, 
            X_val: np.ndarray = None, 
            Y_val: np.ndarray = None, 
            batch_size_val: int = None) -> history.History:
        
        if not self.compiled: raise RuntimeError("Model must be compiled before fitting.")
        if not self.initialized: self.initialize()

        if not X.shape[0] == Y.shape[0]: 
            raise ValueError("X and Y must have the same number of examples.")
        
        validate = X_val is not None and Y_val is not None
        if validate:
            if not X_val.shape[0] == Y_val.shape[0]: 
                raise ValueError("X_val and Y_val must have the same number of examples.")
            X_val_gen = self.__create_data_gen(X_val, epochs, batch_size_val)
            Y_val_gen = self.__create_data_gen(Y_val, epochs, batch_size_val)

        hist = history.History(self.loss_func, self.metrics, validate)
        val_loss_metrics_dct = None

        if progress_bar: 
            pbar = tqdm(total=epochs*steps, unit=" steps", 
                smoothing=self.__smoothing, bar_format=self.__bar_format)
            pbar_prev_update_time = time()
        if graphs: hist.show(x_limit=epochs)

        for epoch in range(epochs):
            loss_metrics_dct = self.__create_loss_metrics_dict()

            X_gen = self.__create_data_gen(X, steps, batch_size)
            Y_gen = self.__create_data_gen(Y, steps, batch_size)

            for step in range(steps):
                self.__fit_step(X_gen, Y_gen, loss_metrics_dct)

                if progress_bar: 
                    pbar.update(1)
                    if time() - pbar_prev_update_time > mininterval:
                        additional_info = self.__make_info(loss_metrics_dct, val_loss_metrics_dct)
                        pbar.set_postfix_str(additional_info)
                        pbar_prev_update_time = time()

            hist.append(loss_metrics_dct)
            if graphs: hist.update()
                    
            if validate:
                val_loss_metrics_dct = self.__create_loss_metrics_dict()
                self.__validate(X_val_gen, Y_val_gen, val_loss_metrics_dct)
                hist.append_val(val_loss_metrics_dct)
                if graphs: hist.update()
                if progress_bar:
                    additional_info = self.__make_info(loss_metrics_dct, val_loss_metrics_dct)
                    pbar.set_postfix_str(additional_info)
                    pbar_prev_update_time = time()

        if progress_bar: pbar.close()
        return hist

    def evaluate(self, X: np.ndarray, Y: np.ndarray):
        if not self.initialized: self.initialize()
        loss_metrics_dct = self.__create_loss_metrics_dict()
        self.__feedforward(X)
        self.__incr_loss_and_metrics(loss_metrics_dct, Y, self.output)
        info = self.__make_info(loss_metrics_dct)
        print(info)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.initialized: self.initialize()
        return self.__feedforward(X)

    def num_of_parameters(self) -> int:
        N = 0
        curr_layer = self.input_layer
        while curr_layer.next_layer:
            N += curr_layer.num_of_parameters()
            curr_layer = curr_layer.next_layer
        return N