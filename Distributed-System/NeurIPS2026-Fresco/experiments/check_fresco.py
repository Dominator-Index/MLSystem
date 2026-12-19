"""CPU 1F1B numerical experiment. Run python check_fresco.py next to ../fresco."""
import csv
import math
from collections import deque
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'fresco'))
from references import FrescoReference

torch.set_num_threads(1)
D, L, N, M, LR, SCALE = 32, 8, 8, 128, 0.15, 0.35


def toy():
    # Upper layer of note 02. Inputs are columns, weight is a row.
    w = torch.tensor([[2., 3.]])
    candidate = torch.tensor([[3., 2.]])
    for x, expected in [([[1.], [0.]], [2., 2.]), ([[1., 0.], [0., 1.]], [2., 3.]),
                        ([[1., 2.], [0., 0.]], [2., 2.])]:
        x = torch.tensor(x)
        q = torch.linalg.svd(x, full_matrices=False).U[:, :torch.linalg.matrix_rank(x)]
        updated = FrescoReference.project(w, candidate, q)
        torch.testing.assert_close(updated[0], torch.tensor(expected))
        print('toy', x.T.tolist(), updated.tolist())


def schedule(p):
    # One op per stage and tick, read messages from previous ticks only.
    queues = []
    for i in range(p):
        delay = p - 1 - i
        ops = [('F', b) for b in range(delay)]
        for b in range(M - delay):
            ops += [('F', b + delay), ('B', b)]
        ops += [('B', b) for b in range(M - delay, M)]
        queues.append(deque(ops))
    done = set()
    while any(queues):
        tick = []
        for i, queue in enumerate(queues):
            if not queue:
                continue
            op, b = queue[0]
            dep = i - 1 if op == 'F' else i + 1
            if 0 <= dep < p and (dep, op, b) not in done:
                continue
            if op == 'B':
                assert (i, 'F', b) in done
            tick.append((i, op, b))
            queue.popleft()
        assert tick
        done.update(tick)
        yield tick
    assert len(done) == 2 * p * M


def forward(x, weights):
    for w in weights:
        x = x + SCALE * torch.tanh(F.linear(x, w))
    return x


def run(seed, p, mode, alpha=0.25):
    torch.manual_seed(seed)
    # Same initialization, teacher and data for all partitions and modes.
    layers = [nn.Linear(D, D, bias=False) for _ in range(L)]
    teacher = [torch.randn(D, D) / math.sqrt(3 * D) for _ in layers]
    data = torch.randn(M, N, D)
    target = forward(data, teacher)
    test = torch.randn(512, D)
    labels = forward(test, teacher)
    def test_loss():
        return F.mse_loss(forward(test, [l.weight.detach() for l in layers]), labels).item()
    start = test_loss()
    size = L // p
    stages = [layers[i:i+size] for i in range(0, L, size)]
    refs = []
    for i, stage in enumerate(stages):
        ref = FrescoReference(proj_rank_ratio=alpha)
        ref.bind(SimpleNamespace(modules=stage, num_versions=p-i, stage=i))
        if mode == 'official':
            ref.initialize()
        refs.append(ref)
    traces = [dict() for i in stages]
    pending, signals, snapshots, actual = {}, {}, {}, {}
    stats = []
    errors = []
    for tick in schedule(p):
        for i, op, b in tick:
            stage, ref = stages[i], refs[i]
            if op == 'F':
                x = data[b] if i == 0 else pending.pop((i, b))
                saved = []
                with torch.no_grad():
                    for layer in stage:
                        t = torch.tanh(layer(x))
                        saved.append((x, t))
                        x = x + SCALE * t
                traces[i][b] = saved
                if i == p-1:
                    signals[i, b] = (x - target[b]) / N
                else:
                    pending[i+1, b] = x
                continue
            # Copy each layer just before it applies b. Use current weights
            # in the input VJP and the saved activations for tanh derivatives.
            saved = traces[i].pop(b)
            dy = signals.pop((i, b))
            weights = [l.weight.detach().clone() for l in stage]
            grads = []
            for (x, t), w in reversed(list(zip(saved, weights))):
                dz = SCALE * dy * (1 - t.square())
                grads.insert(0, dz.T @ x)
                dy = dy + dz @ w
            if i:
                signals[i-1, b] = dy
            snapshots[i, b], actual[i, b] = weights, grads
            if i == 0:
                # Independently recompute the entire microbatch with autograd.
                ws = [w.requires_grad_() for j in range(p) for w in snapshots.pop((j, b))]
                gs = torch.stack([g for j in range(p) for g in actual.pop((j, b))])
                loss = (forward(data[b], ws) - target[b]).square().sum() / (2*N)
                fresh = torch.stack(torch.autograd.grad(loss, ws))
                errors.append(float((gs-fresh).norm() / fresh.norm()))
                for w in ws:
                    w.requires_grad_(False)
            with torch.no_grad():
                if mode == 'official':
                    ref.before_step()
                for j, (layer, w, g) in enumerate(zip(stage, weights, grads)):
                    new = w - LR*g
                    if mode == 'exact' and traces[i]:
                        x = torch.cat([trace[j][0] for trace in traces[i].values()])
                        # SVD of the full pending input, without rank truncation.
                        _, s, vt = torch.linalg.svd(x, full_matrices=False)
                        rank = int((s > s[0] * max(x.shape) * torch.finfo(x.dtype).eps).sum())
                        new = ref.project(w, new, vt[:rank].T)
                    layer.weight.copy_(new)
                if mode == 'official':
                    ref.after_step()
                if i == 0 and p - 1 <= b < M - p + 1:
                    assert len(traces[i]) == p - 1
                    w = weights[0]
                    delta = stage[0].weight - w
                    pending_x = [tr[0][0] for tr in traces[i].values()]
                    drift = 0.
                    rank = 0
                    if pending_x:
                        x = torch.cat(pending_x)
                        drift = float((x @ delta.T).norm() / (x @ w.T).norm())
                        rank = int(torch.linalg.matrix_rank(x))
                    stats.append([rank, float(delta.norm() / (LR*grads[0].norm())), drift])
    assert not (signals or pending or actual or snapshots or any(traces))
    rank, keep, drift = np.mean(stats, axis=0)
    assert np.isfinite(errors).all()
    if mode == 'exact' or p == 1:
        assert max(errors) < 1e-4, max(errors)
    if p == 8 and mode == "official" and alpha == 1:
        print("full budget: worst before drain, final seven errors", max(errors[:-7]), errors[-7:])
    return dict(seed=seed, stages=p, mode=mode, alpha=alpha if mode == "official" else "", rank=rank, keep=keep, drift=drift,
                grad_error=np.mean(errors), worst=max(errors), initial_mse=start, mse=test_loss())


if __name__ == '__main__':
    toy()
    rows = []
    print('torch', torch.__version__, 'numpy', np.__version__)
    for p in [1, 2, 4, 8]:
        for mode in (['plain'] if p == 1 else ['plain', 'exact', 'official']):
            alphas = [0.0625, 0.125, 0.25, 0.5, 0.75, 1.] if p == 8 and mode == 'official' else [0.25]
            for alpha in alphas:
                group = [run(s, p, mode, alpha) for s in range(5)]
                rows.extend(group)
                print(p, mode, alpha, {k:round(np.mean([r[k] for r in group]), 8)
                            for k in list(group[0])[4:]}, flush=True)
    with (ROOT / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
