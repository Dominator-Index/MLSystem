"""Verify low-rank memory, telescoping and feasibility as the protected basis moves."""
import torch
from vms_compensation import compensate

torch.manual_seed(13)
dtype = torch.float64
err = torch.zeros(5, 9, dtype=dtype)
acc = torch.zeros_like(err)
for i in range(100):
    q = torch.linalg.qr(torch.randn(9, i % 10, dtype=dtype)).Q
    v = torch.randn(9, dtype=dtype)
    d = torch.randn_like(err)
    z = d + err
    y = compensate(z, q, v)
    err = z - y
    a = v - q @ (q.T @ v)
    low_rank = (z @ q) @ (q.T - torch.outer(q.T @ v, a) / (1 + a.dot(a)))
    acc += d - y
    torch.testing.assert_close(err, low_rank, atol=1e-11, rtol=0)
    torch.testing.assert_close(err, acc, atol=1e-11, rtol=0)
    assert (y @ q).norm() < 1e-11
print("PASS: 100 changing subspaces, ranks 0-9, low rank memory and cumulative balance")
