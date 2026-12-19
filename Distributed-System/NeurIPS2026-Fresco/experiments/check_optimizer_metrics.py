"""FP64 checks for notes 07–10 using actual stage-local optimizer states."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'compass'))
import configs
from lib.optim.base_optimizer import build_base_optimizer


def check(name, bias=False, limit=16):
    layer = torch.nn.Linear(7, 5, bias=bias)
    cfg = configs.OptimizerConfig(name=name, max_precond_dim=limit,
                                  precondition_frequency=2, matrix_eps=1e-3)
    opt = build_base_optimizer(cfg, .01, layer.parameters(), modules=[layer])
    w = layer.weight
    for step in range(4):
        for p in layer.parameters():
            p.grad = torch.randn_like(p)
        if name == 'soap' and step == 3:
            # The bases in force when the step starts.
            u, z = [opt.state[w]['basis_' + str(i)]['q'].clone() for i in (0, 1)]
        before = [p.detach().clone() for p in layer.parameters()]
        opt.step()
    d = torch.cat([(p.detach() - old).reshape(5, -1)
                   for p, old in zip(layer.parameters(), before)], 1)
    s = opt.state[w]
    q = torch.linalg.qr(torch.randn(d.size(1), 2)).Q
    a = torch.eye(d.size(1)) - q @ q.T
    f = d @ a

    def adam_h(p):
        st = opt.state[p]
        return (st['exp_avg_sq'] / (1 - cfg.beta2 ** int(st['step']))).sqrt() + cfg.eps

    if name == 'adamw':
        h = torch.cat([adam_h(w), adam_h(layer.bias)[:, None]], 1)
        metric = lambda x: x * h
    elif name == 'rmnp':
        m = w.grad + cfg.momentum * s['momentum_buffer']
        h = m.norm(dim=1, keepdim=True).clamp_min(1e-12).expand_as(w)
        if bias:
            h = torch.cat([h, adam_h(layer.bias)[:, None]], 1)
        metric = lambda x: x * h
    elif name == 'soap':
        h = s['exp_avg_sq'].sqrt() + cfg.eps
        metric = lambda x: u @ ((u.T @ x @ z) * h) @ z.T
    else:
        def metric(x):
            out = torch.empty_like(x)
            for i in range(0, 5, limit):
                for j in range(0, 7, limit):
                    b = s[i, j]
                    # Solve only in this check to recover positive roots from cached inverses.
                    sl = (slice(i, i + limit), slice(j, j + limit))
                    left = torch.linalg.solve(b['left_root'], x[sl])
                    out[sl] = torch.linalg.solve(b['right_root'], left.T).T
            return out

    def objective(x):
        return .5 * ((x - d) * metric(x - d)).sum()

    r = metric(d @ q @ q.T) @ a
    var = f.clone().requires_grad_()
    grad, = torch.autograd.grad(objective(var), var)
    torch.testing.assert_close(r, -grad @ a)
    if name == 'rmnp' and not bias:
        assert r.norm() < 1e-12
        print('RMNP weights only: ||R|| = %.3e' % r.norm())
        return

    if name == 'soap':
        qr = z.T @ q
        ar = torch.eye(7) - qr @ qr.T
        rr = (((u.T @ d @ z) @ qr @ qr.T) * h) @ ar
        torch.testing.assert_close(rr, u.T @ r @ z)
        gamma = rr.square().sum(1, True) / (h * rr.square()).sum(1, True)
        correction = u @ (gamma * rr) @ z.T
        rotate = lambda x: u.T @ x @ z
    elif name == 'shampoo':
        gamma = r.square().sum() / (r * metric(r)).sum()
        correction = gamma * r
        if limit >= 7:
            b = s[0, 0]['right_root']
            exact = d - d @ q @ torch.linalg.solve(q.T @ b @ q, q.T @ b)
            torch.testing.assert_close(exact @ q, torch.zeros_like(q[:5]))
            assert (metric(exact - d) @ a).norm() < 1e-10
            assert objective(exact) <= objective(f + correction) + 1e-12
    else:
        gamma = r.square().sum(1, True) / (h * r.square()).sum(1, True)
        correction = gamma * r
        rotate = lambda x: x
        if name == 'rmnp':
            b = torch.eye(8)[-1]
            direct = ((h[:, -1] - h[:, 0]) * (d @ q @ q.T @ b))[:, None] * (b @ a)
            torch.testing.assert_close(r, direct)
            assert (metric(f + correction - d) @ a).norm() < 1e-11

    new = f + correction
    slope = metric(new - d)
    assert new.norm() > 0 and (new @ q).norm() < 1e-11
    assert objective(new) < objective(f)
    if name == 'shampoo':
        assert abs((slope * r).sum()) < 1e-11
    else:
        assert (rotate(slope) * rotate(r)).sum(1).norm() < 1e-11
    print(f'{name} bias={bias} limit={limit}: ||D1 Q||={float((new@q).norm()):.3e}, '
          f'J(F)-J(D1)={float(objective(f)-objective(new)):.3e}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    check('adamw', True)
    check('soap')
    check('shampoo')
    check('shampoo', limit=4)
    check('rmnp')
    check('rmnp', True)
