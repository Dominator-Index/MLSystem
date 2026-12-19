"""Numerical checks for note 05. Requires NumPy only."""
import numpy as np

rng = np.random.default_rng(42)


def check(g, H, Q, V, show=False):
    P = Q @ Q.T
    A = V @ V.T
    B = np.linalg.solve(H, np.eye(len(g)))
    d0 = -g @ B
    fresco = d0 @ A
    swap = -g @ A @ B
    twice = swap @ A
    star = -np.linalg.solve(V.T @ H @ V, V.T @ g) @ V.T
    kkt = d0 - np.linalg.solve(Q.T @ B @ Q, d0 @ Q) @ Q.T @ B
    tau = g @ B @ Q @ (np.linalg.solve(Q.T @ B @ Q, Q.T @ B) - Q.T)
    prev = d0 @ P @ H @ A @ np.linalg.pinv(A @ H @ A, rcond=1e-12)

    def objective(d):
        return g @ d + 0.5 * d @ H @ d

    for x, y in [(star, kkt), (tau, star - fresco), (tau, prev),
                 (tau @ Q, 0.), (star @ Q, 0.), (twice @ Q, 0.)]:
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
    assert objective(star) <= min(0., objective(fresco), objective(twice)) + 1e-10
    # Section 6: projected steepest descent from Fresco, one row at a time.
    d = fresco.copy()
    residual = (d0 @ Q) @ Q.T @ H @ A
    for _ in range(10000):
        np.testing.assert_allclose(residual, -(g + d @ H) @ A, atol=1e-10, rtol=0)
        energy = residual @ residual
        if energy < 1e-22:
            break
        gamma = energy / (residual @ H @ residual)
        updated = d + gamma * residual
        assert np.linalg.norm(updated @ Q) < 1e-10
        assert abs(objective(d) - objective(updated) - .5 * gamma * energy) < 1e-10
        residual = residual - gamma * (residual @ H @ A)
        d = updated
    np.testing.assert_allclose(d, star, atol=1e-9, rtol=0)
    if show:
        for name, d in [('Fresco', fresco), ('swap', swap), ('twice', twice), ('star', star)]:
            print(name, d, 'drift', d.sum(), 'objective', objective(d))
        np.testing.assert_allclose(swap.sum(), 1.)
        np.testing.assert_allclose(fresco, [-1.5, 1.5])
        np.testing.assert_allclose(star, [-4/3, 4/3])
        np.testing.assert_allclose(twice, fresco)
        np.testing.assert_allclose(tau, [1/6, -1/6])


if __name__ == '__main__':
    Q, V = (np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)).T
    check(np.array([1., -1.]), np.diag([1., .5]), Q[:, None], V[:, None], True)
    for k in range(1, 8):
        for _ in range(20):
            basis = np.linalg.qr(rng.normal(size=(8, 8)))[0]
            R = rng.normal(size=(8, 8))
            check(rng.normal(size=8), R.T @ R + .2*np.eye(8), basis[:, :k], basis[:, k:])
    print('Passed 140 random SPD cases and the 2D example.')
