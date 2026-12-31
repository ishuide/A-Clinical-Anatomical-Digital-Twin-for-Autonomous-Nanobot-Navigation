"""Periodic linear resistance/compliance network in SI units."""

import math

import numpy as np


class PulseNetwork:
    """Half-resistors flank one elastic reservoir per segment. Fixed reference geometry."""

    def __init__(self, field, compliance=1e-5, steps=256):
        if not math.isfinite(compliance) or compliance < 0 or steps < 8:
            raise ValueError("Invalid area compliance or phase resolution")
        env = field.env
        nodes = list(env.graph.nodes)
        edges = list(env.segments.values())
        n = len(nodes)
        size = n + len(edges)
        g = np.zeros((size, size))
        cap = np.zeros(size)
        self.index = {}
        self.hz = field.cfg.heart_rate_hz
        self.steps = steps
        self.series = {}
        self.dt = 1 / (self.hz * steps)
        for i, e in enumerate(edges, n):
            a, b = nodes.index(e.u), nodes.index(e.v)
            self.index[e.edge_id] = (a, i, b)
            for j in (a, b):
                k = 2 / e.hydraulic_resistance
                g[i, i] += k
                g[j, j] += k
                g[i, j] = g[j, i] = -k
            r = e.local_radii
            volume = math.pi / 3 * ((r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2) @ e.sub_lengths)
            cap[i] = compliance * volume
            if e.v in env.outlet_nodes:
                g[b, b] += r[-1] ** 3 / (80 * env.blood_viscosity)
        source = np.zeros((steps, size))
        w = np.array([field.waveform_factor(j * self.dt) for j in range(steps)])
        source[:, nodes.index("root")] = (
            env.segments[env.inlet_segment_id()].flow_rate * w / w.mean()
        )
        # Solve backward Euler with a periodic boundary condition in the frequency domain.
        z = (1 - np.exp(-2j * np.pi * np.fft.rfftfreq(steps))) / self.dt
        system = g + z[:, None, None] * np.diag(cap)
        p = np.fft.irfft(
            np.linalg.solve(system, np.fft.rfft(source, axis=0)[..., None])[..., 0], n=steps, axis=0
        )
        self.residual = float(
            np.abs(p @ g + (p - np.roll(p, 1, axis=0)) * cap / self.dt - source).max()
        )
        offset = env.inlet_pressure_pa - p[:, nodes.index("root")].mean()
        for e in edges:
            a, i, b = self.index[e.edge_id]
            qin = 2 * (p[:, a] - p[:, i]) / e.hydraulic_resistance
            qout = 2 * (p[:, i] - p[:, b]) / e.hydraulic_resistance
            area = 1 + compliance * (p[:, i] - p[:, i].mean())
            if area.min() <= 0:
                raise ValueError("Linear area law out of range")
            self.series[e.edge_id] = np.column_stack((qin, qout, p[:, i] + offset, area))

    def sample(self, edge, t):
        phase = (t * self.hz % 1) * self.steps
        i = int(phase)
        a = self.series[edge]
        return a[i % self.steps] * (1 - (phase - i)) + a[(i + 1) % self.steps] * (phase - i)

    def area_rate(self, edge, t):
        """Time derivative of the same piecewise linear area ratio used in sample."""
        i = int((t * self.hz % 1) * self.steps) % self.steps
        a = self.series[edge]
        return (a[(i + 1) % self.steps, 3] - a[i, 3]) / self.dt
