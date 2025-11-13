import numpy as np
import activations as act
import initializers, losses, metrics
import plotly.express as px
from tqdm import tqdm

class Layer:
    """Base class"""

    """Initialize some properties of the layer after creating the network."""
    def initialize(self, network): ...

    """Pretrain the layer after creating and initializing the network."""
    def pretrain(self): ...

    def feedforward(self): ...

    """Calculate deltas, that get used to teach the current layer."""
    def calculate_deltas(self): ...

    """Propagate deltas back through this layer, 
    essentialy calculating deltas for the previous layer."""
    def feedback(self): ...

    """Calculate new weights after calculating deltas."""
    def update_weights(self): ...

    """Count the number of learnable parameters."""
    def num_of_parameters(self): return 0


class InputLayer(Layer):
    """Input to the whole network gets clamped as this layer's output."""
    def __init__(self, num_of_neurons):
        self.previous_layer = None
        self.next_layer = None
        self.num_of_neurons = num_of_neurons
        self.output = None


class Dense(Layer):
    """Standard FFNN layer."""

    def __init__(self, 
                 previous_layer, 
                 num_of_neurons, 
                 learning_rate = 0.01, 
                 activation_function = act.Linear,
                 weight_initializer = initializers.GlorotNormal(), 
                 bias_initializer = initializers.GlorotNormal(),
                 weight_regularizer = None, 
                 bias_regularizer = None):
        previous_layer.next_layer = self
        self.previous_layer = previous_layer
        self.next_layer = None
        self.num_of_neurons = num_of_neurons
        self.activation_function = activation_function
        self.learning_rate = learning_rate
        self.output = None
        self.deltas = None
        self.weight_initializer = weight_initializer
        self.bias_initializer = bias_initializer
        self.weight_regularizer = weight_regularizer
        self.bias_regularizer = bias_regularizer

    def initialize(self, network):
        weights_shape = (self.previous_layer.num_of_neurons, self.num_of_neurons)
        biases_shape = (1, self.num_of_neurons)
        self.weights = self.weight_initializer(weights_shape)
        self.biases = self.bias_initializer(biases_shape)
        if self.weight_regularizer: self.weight_regularizer.link_network(network)
        if self.bias_regularizer: self.bias_regularizer.link_network(network)

    def feedforward(self):
        matrix = self.previous_layer.output @ self.weights + self.biases
        self.output = self.activation_function.function(matrix)

    def calculate_deltas(self):
        if self.next_layer: self.next_layer.feedback()
        if type(self.activation_function) is act.softmax:
            self.deltas = act.softmax.derivative(self.output, self.deltas)
        else: self.deltas *= self.activation_function.derivative(self.output)

    def feedback(self):
        self.previous_layer.deltas = self.deltas @ self.weights.T
        
    def update_weights(self):
        self.weights += self.previous_layer.output.T @ self.deltas * self.learning_rate
        self.biases += np.sum(self.deltas, axis=0) * self.learning_rate
        if self.weight_regularizer: self.weights += self.weight_regularizer(self.weights)
        if self.bias_regularizer: self.biases += self.bias_regularizer(self.biases)

    def num_of_parameters(self):
        return np.prod(self.weights.shape) + self.biases.shape[1]
    

class DenseRFA(Dense):
    """
    Random Feedback Alignment layer. <br>
    Gradients get propagated backwards via random  <br>
    fixed matrices, not the transposed weight matrices. <br>
    See https://arxiv.org/pdf/1411.0247.
    """

    def initialize(self, network):
        super().initialize(network)
        if self.next_layer: self.deltas_matrix = np.random.uniform(-1, 1, 
            (self.next_layer.num_of_neurons, self.num_of_neurons))
        
    def calculate_deltas(self):
        if self.next_layer: self.deltas = self.next_layer.deltas @ self.deltas_matrix
        self.deltas *= self.activation_function.derivative(self.output)

    def compare_weights(self):
        def matrix_norm(A): # Frobenius' norm
            return np.sqrt(np.sum(np.square(A)))
        def angle(A, B):
            return np.sum(A * B) / matrix_norm(A) / matrix_norm(B)
        return angle(self.deltas_matrix.T, self.next_layer.weights)


class DenseDFA(Dense):
    """
    Direct Feedback Alignment layer. <br>
    Same as RFA, but gradients get propagated directly  <br>
    from the output layer to each hidden layer. <br>
    See https://proceedings.neurips.cc/paper/2016/file/d490d7b4576290fa60eb31b5fc917ad1-Paper.pdf.
    """

    def initialize(self, network):
        super().initialize(network)
        self.deltas_matrix = np.random.uniform(-1, 1, 
            (network.output_layer.num_of_neurons, self.num_of_neurons))
        self.net_out_layer = network.output_layer

    def calculate_deltas(self):
        self.deltas = self.net_out_layer.deltas @ self.deltas_matrix
        self.deltas *= self.activation_function.derivative(self.output)
        

class DenseDRTP(Dense):
    """
    Direct Random Target Projection layer. <br>
    Same as DFA, but the deltas are acquired by multiplying the ideal  <br>
    output targets (not the loss function's derivative) by random matrices. <br>
    See https://arxiv.org/pdf/2304.05124.
    """

    def initialize(self, network):
        super().initialize(network)
        self.deltas_matrix = np.random.uniform(-1, 1, 
            (network.output_layer.num_of_neurons, self.num_of_neurons))
        self.network = network

    def calculate_deltas(self):
        self.deltas = self.network.true_output @ self.deltas_matrix
        self.deltas *= self.activation_function.derivative(self.output)


class DenseWM(DenseRFA):
    """
    Weight Mirror layer. <br>
    The (initially random) feedback matrices are not fixed <br>
    and learn to align with the feedforward matrices. <br>
    See https://proceedings.neurips.cc/paper_files/paper/2019/file/f387624df552cea2f369918c5e1e12bc-Paper.pdf.
    """

    def update_weights(self):
        super().update_weights()
        if self.next_layer: 
            self.deltas_matrix += self.next_layer.output.T @ self.deltas * self.learning_rate

    def num_of_parameters(self):
        return np.prod(self.weights.shape) + self.biases.shape[1] + np.prod(self.deltas_matrix.shape)
