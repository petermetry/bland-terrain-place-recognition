"""Rover traverses over bland volcanic-ash-like terrain.  Every keyframe has an image, stereo depth and odometry.
Track: out along a winding line, a small loop driven twice (same direction), then back on the outbound track (opposite direction).
"""

from lunar import *

W, H, FOC, HCAM, PITCH, STEP = 320, 200, 230.0, 1.2, np.radians(17), 1.0


def terrain(seed):
    return make_terrain(
        1100,
        0.1,
        seed,
        relief=0.55,
        dmin=1.2,
        dmax=16,
        density=0.10,
        slope_b=2.2,
        rock_k=0.02,
        rock_dmin=0.20,
        rock_dmax=1.4,
        albedo_var=0.05,
    )


_r = np.random.default_rng(12345)
TEX = [fractal(1024, _r, 1.6).astype(np.float32) for _ in range(2)]


def grain(X):
    """Centimetre-scale brightness texture fixed to the ground: product-free sum of two rotated tiles with unequal periods."""
    x, y = X[..., 0], X[..., 1]
    f = lambda T, u, v, p: map_coordinates(
        T, [(v / p * 1024) % 1024, (u / p * 1024) % 1024], order=1, mode="wrap"
    )
    return f(TEX[0], x, y, 23.7) + f(TEX[1], 0.8 * x - 0.6 * y, 0.6 * x + 0.8 * y, 14.9)


def track(seed):
    r = np.random.default_rng(seed)
    s = np.arange(0, 60, STEP)
    y = -30 + s
    x = -14 + 5 * np.sin(s / 11 + r.uniform(0, 6))
    out = np.c_[x, y]
    c = out[-1] + [9, 0]
    a0 = np.pi
    R = 9.0
    th = a0 - np.arange(0, 4 * np.pi, STEP / R)
    loop = c + R * np.c_[np.cos(th), np.sin(th)]
    P = np.concatenate([out, loop, out[::-1][1:] + r.normal(0, 0.15, (len(out) - 1, 1))])
    d = np.gradient(P, axis=0)
    yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    part = np.r_[np.zeros(len(out)), np.ones(len(loop)), np.full(len(out) - 1, 2)].astype(int)
    return P, yaw, part


def odometry(P, yaw, rng, sd=0.012, sy=0.0035, bias=0.0012):
    """Dead-reckoned poses with 1.2 % distance noise and a slowly drifting heading."""
    n = len(P)
    Q, h = np.zeros((n, 2)), np.zeros(n)
    h[0] = yaw[0]
    Q[0] = P[0]
    for k in range(1, n):
        d = P[k] - P[k - 1]
        c, s = np.cos(yaw[k - 1]), np.sin(yaw[k - 1])
        b = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) * (
            1 + sd * rng.normal()
        ) + 0.006 * rng.normal(size=2)
        c, s = np.cos(h[k - 1]), np.sin(h[k - 1])
        Q[k] = Q[k - 1] + [c * b[0] - s * b[1], s * b[0] + c * b[1]]
        h[k] = h[k - 1] + (yaw[k] - yaw[k - 1]) + sy * rng.normal() + bias
    return Q, h


def camera(ter, p, yaw):
    e = np.array([*p, ter.sample(ter.z, *p) + HCAM])
    return e, look_at(
        e, e + [np.cos(yaw) * np.cos(PITCH), np.sin(yaw) * np.cos(PITCH), -np.sin(PITCH)]
    )


def sequence(seed, sun=(40, 28), dsun=20.0):
    """dsun: degrees the Sun moves in azimuth between the start and the end of the traverse."""
    ter, rng = terrain(seed), np.random.default_rng(seed + 7)
    P, yaw, part = track(seed)
    Q, h = odometry(P, yaw, rng)
    F = []
    lits = {}
    for k in range(len(P)):
        q = round(k / len(P) * 6)
        s = sun_vector(sun[0] + dsun * q / 6, sun[1])
        lits.setdefault(q, ter.shadow(s))
        e, R = camera(ter, P[k], yaw[k])
        I, r, X = render(ter, e, R, FOC, W, H, s, lits[q], tmax=45)
        g = np.isfinite(r)
        I[g] *= np.clip(1 + 0.10 * grain(X[g]) / (1 + r[g] / 12), 0.3, 2)
        img = camera_dn(I, rng)
        m = r < 13
        z = (X - e) @ R[:, 2]
        s_ = 0.0014 * z**2 + 0.004
        n = np.where(m, rng.normal(size=r.shape) * s_, np.nan)
        L = (X - e) + ((X - e) / z[..., None]) * n[..., None]
        c, si = np.cos(-yaw[k]), np.sin(-yaw[k])
        B = np.stack(
            [c * L[..., 0] - si * L[..., 1], si * L[..., 0] + c * L[..., 1], L[..., 2] + HCAM], -1
        ).astype(np.float32)
        F.append(dict(img=img, B=B))  # body frame: x forward, y left, z up from the ground
    return dict(P=P, yaw=yaw, part=part, Q=Q, h=h, F=F, ter=ter, seed=seed)
