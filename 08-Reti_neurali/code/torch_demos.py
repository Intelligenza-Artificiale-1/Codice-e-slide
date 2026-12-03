"""Dati, passo PyTorch e controlli condivisi dalle demo interattive."""

from math import hypot

import torch
from matplotlib.widgets import Button, Slider
from torch import nn


def celsius_data():
    rows = torch.tensor([
        [0.5, 35.7], [14, 55.9], [15, 58.2], [28, 81.9], [11, 56.3],
        [8, 48.9], [3, 33.9], [-4, 21.8], [6, 48.4], [13, 60.4], [21, 68.4],
    ], dtype=torch.float64)
    return rows[:, :1], rows[:, 1:]


def affine(start, bias=True):
    model = nn.Linear(1, 1, bias=bias, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(start[0])
        if bias:
            model.bias.fill_(start[1])
    return model


class Training:
    """Ogni elemento della traiettoria proviene da un vero passo dell'optimizer."""

    def __init__(self, model, criterion, optimizer, x, y, batch_size=None):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.x, self.y = x, y
        self.batch_size = batch_size or len(x)
        self.generator = torch.Generator().manual_seed(7)
        self.batches = iter(())
        self.last_batch = None
        self.grad_norm = None
        self.path = []
        self.losses = []
        self.record()

    @torch.no_grad()
    def record(self):
        self.path.append(tuple(p.item() for p in self.model.parameters()))
        self.losses.append(self.criterion(self.model(self.x), self.y).item())

    def step(self):
        if self.batch_size == len(self.x):
            indices = slice(None)
        else:
            indices = next(self.batches, None)
            if indices is None:
                order = torch.randperm(len(self.x), generator=self.generator)
                self.batches = iter(order.split(self.batch_size))
                indices = next(self.batches)
        self.last_batch = indices
        self.optimizer.zero_grad()
        loss = self.criterion(self.model(self.x[indices]), self.y[indices])
        loss.backward()
        self.grad_norm = hypot(*(p.grad.item() for p in self.model.parameters()))
        self.optimizer.step()
        self.record()


@torch.no_grad()
def landscape(ax, wlim, blim, x, loss_at_logits, log=False):
    """Valuta la stessa loss della demo su una griglia di parametri."""
    w, b = torch.meshgrid(
        torch.linspace(*wlim, 150, dtype=x.dtype),
        torch.linspace(*blim, 150, dtype=x.dtype), indexing="xy",
    )
    values = loss_at_logits(w[..., None] * x.flatten() + b[..., None])
    if log:
        values = values.log10()
    contours = ax.contourf(w.numpy(), b.numpy(), values.numpy(), 26, cmap="viridis_r")
    ax.set(xlabel="Peso w", ylabel="Bias b", xlim=wlim, ylim=blim)
    return contours


def colorbar(fig, artist, ax, label):
    fig.colorbar(artist, ax=ax, label=label, fraction=0.048, pad=0.025)


class Playback:
    """Il timer della finestra richiama advance sul thread della GUI."""

    def __init__(self, fig, advance, reset, unit="passi", max_speed=100):
        self.advance = advance
        self.reset = reset
        self.timer = fig.canvas.new_timer(interval=60)
        self.timer.add_callback(self.tick)
        self.playing = False
        self.play_button = Button(fig.add_axes([.09, .038, .10, .044]), "Avvia")
        self.step_button = Button(fig.add_axes([.20, .038, .10, .044]), "Un passo")
        self.reset_button = Button(fig.add_axes([.31, .038, .10, .044]), "Reset")
        self.speed = Slider(fig.add_axes([.58, .048, .32, .024]),
                            f"{unit}/frame", 1, max_speed, valinit=1, valstep=1)
        self.play_button.on_clicked(self.toggle)
        self.step_button.on_clicked(self.single_step)
        self.reset_button.on_clicked(self.restart)
        fig.canvas.mpl_connect("close_event", self.pause)

    def toggle(self, _event=None):
        if self.playing:
            self.pause()
            return
        self.playing = True
        self.play_button.label.set_text("Pausa")
        self.timer.start()
        self.play_button.ax.figure.canvas.draw_idle()

    def pause(self, _event=None):
        self.playing = False
        self.timer.stop()
        self.play_button.label.set_text("Avvia")
        self.play_button.ax.figure.canvas.draw_idle()

    def single_step(self, _event=None):
        self.pause()
        self.advance(1)

    def restart(self, _event=None):
        self.pause()
        self.reset()

    def tick(self):
        if not self.advance(int(self.speed.val)):
            self.pause()


def show():
    import matplotlib.pyplot as plt

    if plt.get_backend().lower() in {"agg", "pdf", "svg", "ps", "template", "cairo"}:
        raise SystemExit("Serve un backend grafico Matplotlib (es. MacOSX, TkAgg o QtAgg).")
    plt.show()
