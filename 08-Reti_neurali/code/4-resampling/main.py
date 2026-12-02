"""Ricampiona il rumore e visualizza le soluzioni torch.linalg.lstsq."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch_demos import Playback, celsius_data, show


class ResamplingDemo:
    def __init__(self):
        celsius, fahrenheit = celsius_data()
        self.x = torch.cat((celsius, torch.linspace(-4, 28, 89, dtype=celsius.dtype)[:, None]))
        self.design = torch.cat((self.x, torch.ones_like(self.x)), dim=1)
        self.truth = torch.tensor([[1.8], [32.]], dtype=self.x.dtype)
        self.expected = self.design @ self.truth
        observed = self.design[:11]
        optimum = torch.linalg.lstsq(observed, fahrenheit).solution
        self.sigma = (fahrenheit - observed @ optimum).std(correction=0).item()
        self.colors = {11: "#076c95", 100: "#d16a28"}

        self.fig = plt.figure("PyTorch · Errore di stima", figsize=(11, 6.5))
        self.fig.suptitle("La stessa legge, nuovi campioni rumorosi", fontsize=17)
        grid = self.fig.add_gridspec(1, 2, left=.08, right=.95, bottom=.22, top=.86, wspace=.32)
        fit = self.fig.add_subplot(grid[0])
        cloud = self.fig.add_subplot(grid[1])
        fit.set(title="Ultimo dataset simulato", xlabel="°C", ylabel="°F",
                xlim=(-5, 29), ylim=(13, 93))
        self.endpoints = self.design[[11, -1]]
        fit.plot(self.endpoints[:, 0], self.endpoints @ self.truth, "--",
                 color=".45", label="Legge vera")
        cloud.set(title="Minimi esatti da campioni diversi", xlabel="Peso w", ylabel="Bias b",
                  xlim=(1.42, 2.18), ylim=(26, 38))
        cloud.plot(*self.truth.flatten(), "*", color="#3a7447", ms=14, label="Parametri veri")
        cloud.plot(*optimum.flatten(), "x", color=".25", ms=8, label="Minimo dati della lezione")
        self.fit_lines, self.samples, self.estimates = {}, {}, {}
        for n, color in self.colors.items():
            self.samples[n] = fit.scatter([], [], color=color, s=12, alpha=.55)
            self.fit_lines[n], = fit.plot([], [], color=color, label=f"Fit con {n} punti")
            self.estimates[n] = cloud.scatter([], [], color=color, s=16, alpha=.55, label=f"n={n}")
        fit.legend(loc="upper left", fontsize=8)
        cloud.legend(loc="upper right", fontsize=8)
        self.status = self.fig.text(.08, .134, "", fontsize=10)
        self.playback = Playback(self.fig, self.advance, self.reset, unit="dataset", max_speed=20)
        self.reset()

    def reset(self):
        self.generator = torch.Generator().manual_seed(7)
        self.solutions = {n: [] for n in self.colors}
        self.y = None
        self.draw()

    def advance(self, count):
        for _ in range(min(count, 300 - len(self.solutions[11]))):
            noise = torch.randn(self.x.shape, generator=self.generator, dtype=self.x.dtype)
            self.y = self.expected + self.sigma * noise
            for n in self.solutions:
                solution = torch.linalg.lstsq(self.design[:n], self.y[:n]).solution
                self.solutions[n].append(solution.flatten())
        self.draw()
        return len(self.solutions[11]) < 300

    def draw(self):
        count = len(self.solutions[11])
        stats = [f"Dataset {count}/300   σ del rumore = {self.sigma:.2f} °F"]
        for n, solutions in self.solutions.items():
            points = torch.stack(solutions) if solutions else torch.empty((0, 2))
            self.estimates[n].set_offsets(points)
            if solutions:
                rows = slice(None, 11) if n == 11 else slice(11, None)
                self.samples[n].set_offsets(torch.cat((self.x[rows], self.y[rows]), dim=1))
                self.fit_lines[n].set_data(self.endpoints[:, 0], self.endpoints @ points[-1])
            else:
                self.samples[n].set_offsets(torch.empty((0, 2)))
                self.fit_lines[n].set_data([], [])
            if count > 1:
                stats.append(f"n={n}   std(w)={points[:, 0].std():.3f}   std(b)={points[:, 1].std():.3f}")
        self.status.set_text("   |   ".join(stats))
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    demo = ResamplingDemo()
    show()
