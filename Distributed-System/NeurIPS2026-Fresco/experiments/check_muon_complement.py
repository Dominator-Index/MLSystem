"""CPU float64 algebra checks for note 06. No training or GPU timing."""
import torch

def correct(D0, Q, M, O, ridge):
    # Assume Q has orthonormal columns and O.T @ M is symmetric PSD.
    C = D0 @ Q
    F = D0 - C @ Q.T
    S = O.T @ (M @ Q)
    L = S - Q @ (Q.T @ S)
    G = L.T @ L
    K = (O @ L).T @ (M @ L) + ridge * G
    num = ((C @ G) * C).sum(1, keepdim=True)
    den = ((C @ K) * C).sum(1, keepdim=True)
    gamma = torch.zeros_like(num)
    ok = (num > 0) & (den > 0)
    gamma[ok] = num[ok] / den[ok]
    return F + (gamma * C) @ L.T

def ns5(M):
    # Reference polynomial in float64, without the implementation's bf16 cast.
    X = M / (M.norm() + 1e-7)
    for _ in range(5):
        B = X @ X.T
        X = 3.4445 * X + (-4.775 * B + 2.0315 * (B @ B)) @ X
    return X

def check(m, n, k, mode):
    M = torch.randn(m,n,dtype=torch.float64)
    Q = torch.linalg.qr(torch.randn(n,k,dtype=M.dtype)).Q
    U, s, Vt = torch.linalg.svd(M,full_matrices=False)
    O = U @ Vt if mode == 'polar' else ns5(M)
    D0 = -0.01 * O
    ridge = 1e-4
    I = torch.eye(n,dtype=M.dtype)
    A = I - Q @ Q.T
    H = (Vt.T * s) @ Vt if mode == 'polar' else O.T @ M
    assert torch.allclose(H,H.T,atol=1e-11)
    H = H + ridge * I
    assert torch.linalg.eigvalsh(H).min() > 0
    F = D0 @ A
    R = (D0-F) @ H @ A
    gamma = R.square().sum(1,True) / ((R @ H)*R).sum(1,True)
    ref = F + gamma * R
    D = correct(D0,Q,M,O,ridge)
    J = lambda X: 0.5 * (((X-D0) @ H)*(X-D0)).sum()
    err, leak = (D-ref).abs().max(), (D @ Q).abs().max()
    assert err < 1e-11 and leak < 1e-11 and J(D) <= J(F)+1e-12
    print(f'{mode} {m}x{n} k={k} error={err:.2e} leak={leak:.2e} J(F)-J(D)={J(F)-J(D):.3e}')

if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for shape in [(64,128,8),(128,64,8),(64,64,8)]:
        for mode in ['polar','ns5']:
            check(*shape,mode)
