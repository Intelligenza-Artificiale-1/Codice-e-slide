"""Retta Celsius/Fahrenheit, paesaggio convesso e aggiornamenti PyTorch."""

from math import isfinite
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import CheckButtons, RadioButtons, TextBox
import torch
from torch import nn

code_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code_dir))
sys.path.insert(0, str(code_dir / "1-toy_example"))
from ToyNet import ToyNet
from torch_demos import (Playback, Training, celsius_data, colorbar,
                         landscape, show)


OPTIMIZERS = {
    "SGD": (torch.optim.SGD, {}, .001),
    "Momentum": (torch.optim.SGD, {"momentum": .9}, .0003),
    "Adam": (torch.optim.Adam, {}, .3),
}


class CelsiusDemo:
    def __init__(self):
        self.x, self.y = celsius_data()
        design = torch.cat((self.x, torch.ones_like(self.x)), dim=1)
        optimum = torch.linalg.lstsq(design, self.y).solution.flatten()
        hessian = 2 * design.T @ design / len(self.x)
        self.critical_lr = 2 / torch.linalg.eigvalsh(hessian)[-1].item()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.start = tuple(p.item() for p in ToyNet().parameters())

        self.fig = plt.figure("PyTorch · Learning rate e mini-batch", figsize=(12, 7.4))
        self.fig.suptitle("Regressione Celsius → Fahrenheit", fontsize=17)
        grid = self.fig.add_gridspec(2, 2, left=.08, right=.96, bottom=.26, top=.88,
                                     wspace=.34, hspace=.55)
        self.map = self.fig.add_subplot(grid[:, 0])
        fit = self.fig.add_subplot(grid[0, 1])
        self.history = self.fig.add_subplot(grid[1, 1])
        contours = landscape(
            self.map, (-3, 8), (-15, 55), self.x,
            lambda z: (z - self.y.flatten()).square().mean(dim=-1), log=True,
        )
        colorbar(self.fig, contours, self.map, "log₁₀ MSE")
        self.map.set_title("Paesaggio della loss · clic per ripartire")
        self.map.plot(*optimum.tolist(), "*", color="#ffd36f", ms=13, label="Minimo esatto")
        self.path, = self.map.plot([], [], "w-", lw=1.5)
        self.position, = self.map.plot([], [], "o", color="#ff6c48", mec="white", ms=7)
        self.map.legend(loc="upper right", fontsize=9)

        self.grid_x = torch.linspace(-5, 29, 100, dtype=self.x.dtype)[:, None]
        fit.set(title="Retta appresa e ultimo batch", xlabel="°C", ylabel="°F",
                xlim=(-5, 29), ylim=(-20, 120))
        fit.plot(self.grid_x, 1.8 * self.grid_x + 32, "--", color=".45", label="Legge vera")
        fit.scatter(self.x, self.y, color=".3", s=18, label="Campioni")
        self.batch = fit.scatter([], [], s=65, facecolors="none", edgecolors="#ff6c48", label="Batch")
        self.fit_line, = fit.plot([], [], color="#076c95", lw=2, label="Modello")
        fit.legend(loc="upper left", fontsize=8, ncol=2)

        self.history.set(title="Loss sull'intero dataset", xlabel="Passi optimizer.step()",
                         ylabel="MSE", yscale="log")
        self.history.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.loss_line, = self.history.plot([], [], color="#076c95", lw=2)
        self.history.axhline((design @ optimum - self.y.flatten()).square().mean().item(),
                             ls="--", color=".45", label="MSE minima")
        self.history.legend(loc="upper right", fontsize=8)

        self.status = self.fig.text(.08, .173, "", fontsize=9)
        self.fig.text(.09, .101, f"Soglia SGD full batch = {self.critical_lr:.5f}", fontsize=9)
        self.lr_input = TextBox(self.fig.add_axes([.32, .096, .095, .032]), "lr  ", initial="0.001")
        self.decay = CheckButtons(self.fig.add_axes([.09, .133, .29, .029]),
                                  ["Dimezza lr ogni 100 passi"],
                                  label_props={"fontsize": [8]})
        self.optimizer = self.radios(.48, "Ottimizzatore", OPTIMIZERS)
        self.batch_size = self.radios(.73, "Dimensione batch", ("11", "4", "1"))

        self.playback = Playback(self.fig, self.advance, self.reset)
        self.lr_input.on_submit(self.set_lr)
        self.optimizer.on_clicked(self.change_optimizer)
        self.batch_size.on_clicked(lambda _: self.playback.restart())
        self.decay.on_clicked(lambda _: self.playback.restart())
        self.fig.canvas.mpl_connect("button_press_event", self.pick_start)
        self.reset()

    def radios(self, left, title, labels):
        axes = self.fig.add_axes([left, .091, .19, .053])
        axes.set_title(title, fontsize=9, pad=2)
        return RadioButtons(axes, list(labels), label_props={"fontsize": [8]})

    def reset(self):
        optimizer_type, kwargs, default_lr = OPTIMIZERS[self.optimizer.value_selected]
        model = ToyNet().to(dtype=self.x.dtype)
        with torch.no_grad():
            model.fc1.weight.fill_(self.start[0])
            model.fc1.bias.fill_(self.start[1])
        self.run = Training(
            model, nn.MSELoss(), optimizer_type(model.parameters(), lr=default_lr, **kwargs),
            self.x, self.y, int(self.batch_size.value_selected),
        )
        self.scheduler = None
        if self.decay.get_status()[0]:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.run.optimizer, step_size=100, gamma=.5,
            )
        self.set_lr(self.lr_input.text)

    def set_lr(self, value):
        try:
            lr = float(value.replace(",", "."))
        except ValueError:
            lr = float("nan")
        if not isfinite(lr) or lr <= 0:
            self.notice = " · Inserisci un lr positivo e finito"
        else:
            self.notice = ""
            self.run.optimizer.param_groups[0]["lr"] = lr
        self.draw()

    def change_optimizer(self, name):
        self.lr_input.set_val(str(OPTIMIZERS[name][2]))
        self.playback.restart()

    def pick_start(self, event):
        if (event.inaxes is self.map and event.button == 1
                and not getattr(self.fig.canvas.toolbar, "mode", "")):
            self.start = event.xdata, event.ydata
            self.playback.restart()

    def advance(self, count):
        for _ in range(count):
            if self.done:
                break
            self.run.step()
            if self.scheduler is not None:
                self.scheduler.step()
        self.draw()
        return not self.done

    @property
    def done(self):
        loss = self.run.losses[-1]
        return not isfinite(loss) or loss > 1e10 or len(self.run.path) > 5000

    @torch.no_grad()
    def draw(self):
        w, b = self.run.path[-1]
        loss = self.run.losses[-1]
        lr = self.run.optimizer.param_groups[0]["lr"]
        self.path.set_data(*zip(*self.run.path))
        self.position.set_data([w], [b])
        self.fit_line.set_data(self.grid_x.flatten(), self.run.model(self.grid_x).flatten())
        indices = self.run.last_batch
        batch = torch.empty((0, 2)) if indices is None else torch.cat(
            (self.x[indices], self.y[indices]), dim=1,
        )
        self.batch.set_offsets(batch)
        self.loss_line.set_data(range(len(self.run.losses)), self.run.losses)
        self.history.relim()
        self.history.autoscale_view()
        grad = "—" if self.run.grad_norm is None else f"{self.run.grad_norm:.3g}"
        suffix = self.notice
        if not isfinite(loss) or loss > 1e10:
            suffix = " · Arresto per divergenza"
        elif self.done:
            suffix = " · Raggiunti 5000 passi"
        self.status.set_text(
            f"Passo {len(self.run.path) - 1}   w={w:.4g}   b={b:.4g}   "
            f"MSE={loss:.4g}   lr prossimo={lr:.5g}   ‖gradiente ultimo batch‖={grad}{suffix}"
        )
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    demo = CelsiusDemo()
    show()
