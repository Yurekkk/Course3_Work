from IPython.display import clear_output, display, HTML
from plotly.subplots import make_subplots
import plotly.graph_objs as go
from dash_bootstrap_templates import load_figure_template
from losses import Loss
from metrics import Metric
from typing import overload, Type

class History(dict):
    """
    History of loss and metrics values during training. <br>
    Each value in dictionary is a list of corresponding numbers. <br>
    e.g. {"MSE": [0.6, 0.3, 0.1], "CatAcc": [0.4, 0.6, 0.8]} <br>
    Can also nicely display the graphs of losses and metrics online.
    """

    __markers_limit = 10 # Max num of x values, at which markers (dots) are shown

    def __init__(self, loss: Loss, metrics: list[Metric] = None, validate: bool = False):
        super().__init__()
        self.__validate = validate
        self.__fig = None

        self.__loss_metrics_names = []
        for loss_metric in [loss, *metrics]:
            if isinstance(loss_metric, type):
                self.__loss_metrics_names.append(loss_metric.__name__)
            else: self.__loss_metrics_names.append(loss_metric.__class__.__name__)

        for key in self.__loss_metrics_names:
            self[key] = []
        if validate:
            for key in self.__loss_metrics_names:
                self["val_" + key] = []

    def append(self, dct: dict) -> None:
        """
        Parameter "dct" is a dictionary with loss' and <br>
        metrics' names as keys and numbers as values. <br>
        e.g. {"MSE": 0.1, "CatAcc": 0.8} <br>
        """
        for key in self.__loss_metrics_names:
            self[key].append(float(dct[key]))

    def append_val(self, dct: dict) -> None:
        """
        Parameter "dct" is a dictionary with loss' and <br>
        metrics' names as keys and numbers as values. <br>
        e.g. {"MSE": 0.1, "CatAcc": 0.8} <br>
        """
        for key in self.__loss_metrics_names:
            self["val_" + key].append(float(dct[key]))

    def extend(self, dct: dict | Type["History"]) -> None:
        """
        Parameter "dct" is a dictionary with loss' and <br>
        metrics' names as keys and lists of numbers as values. <br>
        e.g. {"MSE": [0.6, 0.3, 0.1], "CatAcc": [0.4, 0.6, 0.8]} <br>
        """
        for key in self.__loss_metrics_names:
            self[key].extend(dct[key])

    def extend_val(self, dct: dict) -> None:
        """
        Parameter "dct" is a dictionary with loss' and <br>
        metrics' names as keys and lists of numbers as values. <br>
        e.g. {"MSE": [0.6, 0.3, 0.1], "CatAcc": [0.4, 0.6, 0.8]} <br>
        """
        for key in self.__loss_metrics_names:
            self["val_" + key].extend(dct[key])

    def show(self, x_limit: int = None, dark: bool = True):
        """
        Display figure with graphs.
        """
        self.x_limit = x_limit
        clear_output(wait=True)
        self.__create_fig(dark)
        self.__plot_graphs()

    def __make_bg_transparent(self):
        display(HTML('''
        <style>
            .cell-output-ipywidget-background {
                background: transparent !important;
            }
        </style>
        '''))

    def __create_fig(self, dark: bool = True):
        rows = 1 + int(self.__validate)
        cols = len(self.__loss_metrics_names)
        height = 300 * rows
        width = 400 * cols
        if dark: load_figure_template("darkly")

        subplot_titles = []
        for prefix in ([""] if not self.__validate else ["", "val_"]):
            for key in self.__loss_metrics_names:
                subplot_titles.append(prefix+key)

        fig = go.FigureWidget(make_subplots(
            rows=rows, cols=cols, 
            subplot_titles=subplot_titles,
            horizontal_spacing = 0.2 / cols,
            vertical_spacing = 0.2 / rows,
        ))

        fig.update_layout(
            height=height, 
            width=width,
            font=dict(family="monospace", size=10),
            showlegend=False,
            margin=dict(l=50, r=50, t=50, b=50),
            # template="darkly" if dark else "plotly_white"
        )

        self.__fig = fig
    
    def __plot_graphs(self):
        curr_row = 1
        for prefix in ([""] if not self.__validate else ["", "val_"]):
            curr_col = 1
            for key in self.__loss_metrics_names:
                y = self[prefix + key]
                y_len = len(y)
                x_limit = self.x_limit if self.x_limit is not None else y_len

                self.__fig.add_trace(
                    go.Scatter(
                        x=list(range(1, y_len+1)), 
                        y=y, 
                        mode='lines+markers' if x_limit <= self.__markers_limit or y_len <= 1 else 'lines', 
                        name=prefix + key,
                        line=dict(color = "#1F77B4" if prefix == "" else "#FF7F0E"),
                    ), 
                    row=curr_row, 
                    col=curr_col
                )
                self.__fig.update_xaxes(range=[0.5, x_limit + 0.5], row=curr_row, col=curr_col)
                # self.__fig.update_yaxes(type='log')

                curr_col += 1
            curr_row += 1

        display(self.__fig)
        self.__make_bg_transparent()

    def update(self):
        """
        Update the figure after appending new values. <br>
        Must be run after "show" function.
        """
        if self.__fig is None: 
            raise RuntimeError("'Update' function must be run after 'show' function.")
        cols = len(self.__loss_metrics_names)
        with self.__fig.batch_update():
            curr_row = 1
            for prefix in ([""] if not self.__validate else ["", "val_"]):
                curr_col = 1
                for key in self.__loss_metrics_names:
                    y = self[prefix + key]
                    y_len = len(y)
                    x_limit = self.x_limit if self.x_limit is not None else y_len
                    idx = (curr_row - 1) * cols + curr_col - 1
                    self.__fig.data[idx].update(x=list(range(1, y_len+1)), y=y,
                        mode='lines+markers' if x_limit <= self.__markers_limit or y_len <= 1 else 'lines')
                    self.__fig.update_xaxes(range=[0.5, x_limit + 0.5], row=curr_row, col=curr_col)
                    # self.__fig.update_yaxes(type='log')
                    curr_col += 1
                curr_row += 1
        clear_output(wait=True)
        display(self.__fig)
        self.__make_bg_transparent()
