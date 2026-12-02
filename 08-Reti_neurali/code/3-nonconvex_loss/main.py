"""Esplora i paesaggi della MSE e della cross-entropy con SGD in tempo reale."""

from math import isfinite
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import RadioButtons, Slider
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch_demos import Playback, Training, affine, colorbar, landscape, show


MODES = {
    "Sigmoide": (((0., -12.), (0., 0.)), 1.0, (-10, 14), (-15, 15)),
    "ReLU": (((-1., -1.),), .02, (-4, 5), (-6, 6)),
    "Seno": (((.65,),), .02, (0, 6), None),
    "CrossEntropy": (((0., -12.), (0., 0.)), 1.0, (-10, 14), (-15, 15)),
    "Confronto": (((0., -12.), (0., -12.)), 1.0, (-10, 14), (-15, 15)),
}


def objectives(mode):
    dtype = torch.float64
    noise = torch.Generator().manual_seed(7)
    if mode == "Sigmoide":
        x = torch.linspace(-3, 3, 11, dtype=dtype)
        y = torch.sigmoid(2 * x - .4)
        return x, y, torch.sigmoid, ("Partenza A", "Partenza B")
    if mode == "ReLU":
        x = torch.linspace(.5, 3, 12, dtype=dtype)
        y = 2 * x + 1 + .3 * torch.randn(x.shape, dtype=dtype, generator=noise)
        return x, y, torch.relu, ("MSE",)
    if mode in {"CrossEntropy", "Confronto"}:
        x = torch.tensor([-3, -2, -1.5, -1, -.3, .2, .8, 1, 1.5, 2.5, 3], dtype=dtype)
        y = torch.tensor([0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1], dtype=torch.long)
        labels = ("MSE su p", "CrossEntropy") if mode == "Confronto" else ("Partenza A", "Partenza B")
        return x, y, torch.sigmoid, labels
    x = torch.linspace(0, 6, 40, dtype=dtype)
    y = (2 * x).sin() + .1 * torch.randn(x.shape, dtype=dtype, generator=noise)
    return x, y, torch.sin, ("MSE",)


def binary_ce(z, y):
    """CrossEntropy con due logit [0, z], anche su una griglia di parametri."""
    logits = torch.stack((torch.zeros_like(z), z), dim=-1)
    target = y.expand_as(z).reshape(-1)
    loss = nn.functional.cross_entropy(logits.reshape(-1, 2), target, reduction="none")
    return loss.reshape_as(z).mean(dim=-1)


class NonconvexDemo:
    def __init__(self):
        self.fig = plt.figure("PyTorch · Paesaggi non convessi", figsize=(12, 8))
        self.fig.suptitle("Attivazione, loss e inizializzazione", fontsize=17)
        self.mode = RadioButtons(self.fig.add_axes([.09, .084, .14, .077]), list(MODES),
                                 label_props={"fontsize": [8]})
        self.rate = Slider(self.fig.add_axes([.34, .111, .36, .025]), "Moltiplicatore lr",
                           .1, 10, valinit=1, valstep=.1)
        self.fig.text(.77, .12, "Clic sul paesaggio\nper scegliere la partenza", fontsize=9, va="top")
        self.status = self.fig.text(.085, .167, "", fontsize=9, va="center")
        self.grid = self.fig.add_gridspec(2, 2, left=.085, right=.95, bottom=.25, top=.88,
                                         wspace=.34, hspace=.55)
        self.plot_axes = []
        self.playback = Playback(self.fig, self.advance, self.reset)
        self.mode.on_clicked(self.change_mode)
        self.rate.on_changed(self.change_lr)
        self.fig.canvas.mpl_connect("button_press_event", self.pick_start)
        self.change_mode(self.mode.value_selected)

    def change_mode(self, mode):
        self.playback.pause()
        starts, self.base_lr, self.wlim, self.blim = MODES[mode]
        self.starts = list(starts)
        self.x, self.y, self.activation, self.labels = objectives(mode)
        self.paired = mode == "Confronto"
        classification = mode in {"CrossEntropy", "Confronto"}
        loss_name = "CrossEntropy" if classification else "MSE"
        loss_names = self.labels if self.paired else (loss_name,) * len(self.labels)
        self.criteria = [binary_ce if name == "CrossEntropy" else self.mse for name in loss_names]
        self.grid_x = torch.linspace(self.x.min().item(), self.x.max().item(), 160,
                                     dtype=self.x.dtype)[:, None]
        for ax in self.plot_axes:
            ax.remove()
        self.plot_axes = []
        self.maps, self.paths, self.dots = [], [], []
        self.fit_lines, self.loss_lines = [], []
        self.fit = self.fig.add_subplot(self.grid[1, 0])
        self.history = self.fig.add_subplot(self.grid[1, 1])
        self.plot_axes.extend((self.fit, self.history))
        self.fit.set(title="Predizioni sui dati", xlabel="Input x",
                     ylabel="Probabilità della classe 1" if classification else "Output")
        self.fit.scatter(self.x, self.y, color=".3", s=18,
                         label="Etichette" if classification else "Campioni")
        self.history.set(title="Loss durante l'addestramento", xlabel="Passi optimizer.step()",
                         ylabel="Loss")
        self.history.xaxis.set_major_locator(MaxNLocator(integer=True))
        for index, (name, loss_name, criterion) in enumerate(zip(self.labels, loss_names, self.criteria)):
            spec = self.grid[0, index] if len(self.labels) == 2 else self.grid[0, :]
            ax = self.fig.add_subplot(spec)
            self.plot_axes.append(ax)
            self.maps.append(ax)
            if self.blim is None:
                w = torch.linspace(*self.wlim, 700, dtype=self.x.dtype)
                ax.plot(w, criterion(w[:, None] * self.x, self.y), color=".35")
                ax.axvline(2, color=".45", linestyle="--", label="Valore vero")
                ax.set(xlabel="Peso w", ylabel=name, xlim=self.wlim)
                ax.legend(fontsize=8, loc="lower right")
                path_color = "#9c390d"
            else:
                contours = landscape(ax, self.wlim, self.blim, self.x,
                                     lambda z: criterion(z, self.y))
                colorbar(self.fig, contours, ax, loss_name)
                self.plot_axes.append(self.fig.axes[-1])
                path_color = "white"
            ax.set_title(f"Paesaggio · {name}")
            path, = ax.plot([], [], color=path_color, lw=1.5)
            dot, = ax.plot([], [], "o", color="#ff6c48", mec="white", ms=8)
            self.paths.append(path)
            self.dots.append(dot)
            color = ("#076c95", "#ad4b21")[index]
            self.fit_lines.append(self.fit.plot([], [], color=color, label=name, lw=2)[0])
            self.loss_lines.append(self.history.plot([], [], color=color, label=name, lw=2)[0])
        self.fit.legend(fontsize=8, loc="best")
        self.history.legend(fontsize=8, loc="upper right")
        self.reset()

    def reset(self):
        self.runs = []
        for start, criterion in zip(self.starts, self.criteria):
            model = affine(start, bias=self.blim is not None)
            optimizer = torch.optim.SGD(model.parameters(), lr=self.base_lr * self.rate.val)
            self.runs.append(Training(model, lambda z, y, loss=criterion: loss(z, y).mean(),
                                      optimizer, self.x[:, None], self.y[:, None]))
        self.draw()

    def mse(self, z, y):
        target = y.to(dtype=z.dtype).expand_as(z)
        errors = nn.functional.mse_loss(self.activation(z), target, reduction="none")
        return errors.mean(dim=-1)

    def change_lr(self, value):
        for run in self.runs:
            run.optimizer.param_groups[0]["lr"] = self.base_lr * value
        self.draw()

    def pick_start(self, event):
        if (event.inaxes in self.maps and event.button == 1
                and not getattr(self.fig.canvas.toolbar, "mode", "")):
            index = self.maps.index(event.inaxes)
            start = (event.xdata,) if self.blim is None else (event.xdata, event.ydata)
            if self.paired:
                self.starts = [start] * len(self.starts)
            else:
                self.starts[index] = start
            self.playback.restart()

    def advance(self, count):
        for _ in range(count):
            if self.done:
                break
            for run in self.runs:
                run.step()
        self.draw()
        return not self.done

    @property
    def done(self):
        return len(self.runs[0].path) > 4000 or any(
            not isfinite(run.losses[-1]) or run.losses[-1] > 1e10 for run in self.runs
        )

    @torch.no_grad()
    def draw(self):
        lr = self.runs[0].optimizer.param_groups[0]["lr"]
        stats = [f"Passo {len(self.runs[0].path) - 1}   lr={lr:.4g}"]
        for index, name in enumerate(self.labels):
            run = self.runs[index]
            coordinates = tuple(zip(*run.path))
            if self.blim is None:
                coordinates += (run.losses,)
            self.paths[index].set_data(*coordinates)
            self.dots[index].set_data(*([axis[-1]] for axis in coordinates))
            self.fit_lines[index].set_data(self.grid_x.flatten(),
                                            self.activation(run.model(self.grid_x)).flatten())
            self.loss_lines[index].set_data(range(len(run.losses)), run.losses)
            grad = "—" if run.grad_norm is None else f"{run.grad_norm:.2g}"
            parameters = "  ".join(f"{key}={value:.3g}" for key, value in zip("wb", run.path[-1]))
            stats.append(f"{name}   {parameters}   L={run.losses[-1]:.3g}   ‖grad‖={grad}")
        self.fit.relim()
        self.fit.update_datalim(torch.stack((self.x, self.y), dim=1).numpy())
        self.fit.autoscale_view(scalex=False)
        self.fit.set_xlim(self.grid_x[0].item(), self.grid_x[-1].item())
        self.history.relim()
        self.history.autoscale_view()
        if self.done:
            stats.append("Arresto")
        self.status.set_text("   |   ".join(stats))
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    demo = NonconvexDemo()
    show()
