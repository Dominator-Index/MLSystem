"""VMS-inspired correction for the experiment in check_fresco.py.
Run from this directory with python vms_compensation.py.
"""
import csv
import statistics as st
from pathlib import Path
import torch
import check_fresco as lab
from references import FrescoReference


def compensate(z, q, v=None, rho=1.0):
    """Project row updates in the right metric H = rho I + vv^T."""
    if q is None:
        return z
    r = (z @ q) @ q.T
    if v is None:
        return z - r
    a = v - q @ (q.T @ v)
    return z - r + torch.outer(r @ v, a) / (rho + a.dot(a))


def checks():
    torch.manual_seed(0)
    dtype = torch.float64
    maxdiff = 0.
    for k in (0, 1, 5, 8):
        for _ in range(8):
            z = torch.randn(3, 8, dtype=dtype)
            q = torch.linalg.qr(torch.randn(8, k, dtype=dtype)).Q
            v = torch.randn(8, dtype=dtype)
            rho = .7
            h = rho * torch.eye(8, dtype=dtype) + torch.outer(v, v)
            p = q @ q.T
            a = torch.eye(8, dtype=dtype) - p
            expected = z @ a + z @ p @ h @ a @ torch.linalg.pinv(a @ h @ a, atol=1e-10)
            y = compensate(z, q, v, rho)
            maxdiff = max(maxdiff, (expected-y).abs().max().item())
            assert (y @ p).norm() < 1e-10 and (expected-y).norm() < 1e-10
            assert ((y-z) @ h @ a).norm() < 1e-10
            obj = lambda d: (((d-z) @ h) * (d-z)).sum()
            assert obj(y) <= obj(z @ a) + 1e-10
    print("32 double precision tests passed. Max deviation from block solve", maxdiff)


class Corrected(FrescoReference):
    beta = 0.
    metric = False
    matched = False
    max_leak = 0.

    def initialize(self):
        super().initialize()
        self.residual = {}

    def before_step(self):
        super().before_step()
        if self.matched:
            self.prev = {l:l.weight.detach().clone() for l in self.linears if l not in self.plan}

    def after_step(self):
        # The simulator uses a single SGD update per microbatch and no bias.
        # Capture D before the official implementation overwrites the weights.
        fixes = {}
        for layer in self.linears:
            assert layer.bias is None
            if layer not in self.plan:
                if layer in self.residual:
                    # No protection remains. Match the raw step norm on drain.
                    extra = self.residual.pop(layer) * self.beta
                    if self.matched:
                        d = layer.weight - self.prev[layer]
                        layer.weight.copy_(self.prev[layer] + (d+extra) * (d.norm() / (d+extra).norm().clamp_min(1e-20)))
                    else:
                        layer.weight.add_(extra)
                continue
            q, w = self.plan[layer]
            d = layer.weight - w
            z = d + self.beta * self.residual.get(layer, 0.)
            v = torch.linalg.svd(d, full_matrices=False).Vh[0] if self.metric else None
            y = compensate(z, q, v)
            if self.matched:
                y = y * (compensate(d, q).norm() / y.norm().clamp_min(1e-20))
            self.residual[layer] = z - y
            fixes[layer] = w + y
            leak = float((y @ q).norm() / (z.norm() + 1e-12))
            type(self).max_leak = max(type(self).max_leak, leak)
        # Retire the official queue, then substitute our constrained step.
        super().after_step()
        for layer, value in fixes.items():
            layer.weight.copy_(value)


if __name__ == '__main__':
    checks()
    output = []
    with (lab.ROOT / 'results.csv').open() as f:
        controls = {(int(r['stages']), int(r['seed'])): float(r['mse'])
                    for r in csv.DictReader(f) if r['mode']=='official' and r['alpha']=='0.25'}
    for stages in (4, 8):
        for name, beta, metric in [('baseline', 0., False), ('replay', 1., False),
                                   ('decay', .5, False), ('metric', 0., True),
                                   ('both', .5, True), ('both_full', 1., True),
                                   ('matched_decay', .5, False), ('matched_metric', 0., True),
                                   ('matched_both', .5, True)]:
            lab.FrescoReference = FrescoReference if name == 'baseline' else Corrected
            Corrected.beta, Corrected.metric = beta, metric
            Corrected.matched = name.startswith("matched")
            group = []
            for seed in range(5):
                Corrected.max_leak = 0.
                row = lab.run(seed, stages, 'official')
                if name == 'baseline':
                    assert abs(row['mse'] - controls[stages, seed]) < 1e-7
                assert Corrected.max_leak < 2e-5
                row.update(method=name, beta=beta, metric=metric,
                           leak=Corrected.max_leak if name != 'baseline' else '')
                group.append(row)
            output += group
            print(stages, name, *(round(st.mean(x[k] for x in group), 7)
                                  for k in ['mse', 'grad_error', 'keep']), flush=True)
    with (Path(__file__).parent/'vms_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(output[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
