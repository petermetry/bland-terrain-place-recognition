"""Why image features fail on the way back and rocks do not.  Writes ../figures/matches.png."""

import sys
from animate import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
Z = sequence(301)
orb, bf = cv2.ORB_create(800, fastThreshold=6), cv2.BFMatcher(cv2.NORM_HAMMING)


def match(i, j):
    """ORB matches between keyframes i and j, and which of them survive the geometric check."""
    (ka, da), (kb, db) = (orb.detectAndCompute(Z["F"][k]["img"], None) for k in (i, j))
    m = [
        q[0]
        for q in bf.knnMatch(da, db, k=2)
        if len(q) == 2 and q[0].distance < 0.8 * q[1].distance
    ]
    a, b = np.array([ka[q.queryIdx].pt for q in m]), np.array([kb[q.trainIdx].pt for q in m])
    X = Z["F"][j]["B"][b[:, 1].astype(int), b[:, 0].astype(int)]
    ok = np.isfinite(X).all(1)
    good = np.zeros(len(m), bool)
    if ok.sum() >= 8:
        r, _, _, inl = cv2.solvePnPRansac(
            X[ok].astype(float),
            a[ok].astype(float),
            K,
            None,
            reprojectionError=2.5,
            iterationsCount=300,
            confidence=0.999,
        )
        if inl is not None:
            good[np.flatnonzero(ok)[inl[:, 0]]] = True
    return a, b, good


# the same place seen again: once in the same direction, once in the opposite direction
i0 = 30
opp = int(np.argmin(np.hypot(*(P - P[i0]).T) + 99 * (part < 2)))
k2 = np.flatnonzero(part == 1)
second = k2[len(k2) // 2 + 12]
same = int(k2[0] + np.argmin(np.hypot(*(P[k2[0] : second - 25] - P[second]).T)))
fig = plt.figure(figsize=(7.2, 6.0))
g = fig.add_gridspec(3, 1, height_ratios=(1, 1, 1.55))
for r, (i, j, t) in enumerate(((second, same, "Same direction"), (opp, i0, "Opposite direction"))):
    a, b, good = match(i, j)
    ax = fig.add_subplot(g[r])
    I = np.hstack([Z["F"][j]["img"], np.full((H, 14), 255, np.uint8), Z["F"][i]["img"]])
    ax.imshow(I, cmap="gray", vmin=0, vmax=255)
    for q, c, lw in ((~good, C["red"], 0.5), (good, C["blue"], 0.8)):
        for u, v in zip(b[q], a[q] + [W + 14, 0]):
            ax.plot(*zip(u, v), color=c, lw=lw, alpha=0.7)
    ax.set_title(
        f"{t}: {len(a)} similar features, {good.sum() if good.sum() >= 8 else 0} agree on one camera motion"
    )
    ax.set(xlim=(0, I.shape[1]), ylim=(H, 0))
    noaxis(ax)
    letter(ax, "ab"[r])
    print(
        t,
        i,
        j,
        "distance",
        np.hypot(*(P[i] - P[j])).round(2),
        "matches",
        len(a),
        "inliers",
        int(good.sum()),
    )
best = max(
    (
        c
        for c in S["CL"]["rock constellation"]
        if c[4] and part[c[0]] == 2 and part[c[1]] == 0 and abs(c[3][2]) > 2
    ),
    key=lambda c: c[2],
)
key = lambda q: next(k for k, v in S["M"].items() if v[2] == q and k > 14)
kb, ka = key(best[1]), key(best[0])
(ha, sa, _), (hb, sb, _) = S["M"][ka], S["M"][kb]
RA, RB = rc.rocks(ha, sa), rc.rocks(hb, sb)
th = best[3][2]
Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
d, ix = cKDTree(RB[:, :2]).query(RA[:, :2] @ Rm.T + best[3][:2], distance_upper_bound=0.3)
ax = fig.add_subplot(g[2])
L_ = NM * C_
off = L_ + 1.5
for q, R_, o in ((hb, RB, 0), (ha, RA, off)):
    s_ = sb if o == 0 else sa
    ax.imshow(
        np.where(s_, q, np.nan),
        cmap="gray",
        vmin=-0.12,
        vmax=0.25,
        origin="lower",
        extent=(o, o + L_, 0, L_),
    )
    ax.plot(R_[:, 0] - ex[0] + o, R_[:, 1] - ex[2], "o", mfc="none", color=C["gold"], ms=4, mew=1)
for u in np.flatnonzero(np.isfinite(d)):
    ax.plot(
        [RB[ix[u], 0] - ex[0], RA[u, 0] - ex[0] + off],
        [RB[ix[u], 1] - ex[2], RA[u, 1] - ex[2]],
        color=C["blue"],
        lw=0.8,
    )
ax.set(
    xlim=(0, off + L_),
    ylim=(0, L_),
    aspect="equal",
    title=f"Opposite direction, height maps from above: {np.isfinite(d).sum()} rocks agree, the second map is turned by {abs(np.degrees(wrap(th))):.0f} deg",
)
noaxis(ax)
letter(ax, "c")
fig.savefig(f"{F}/matches.png")
print(
    "rocks",
    len(RA),
    len(RB),
    "agree",
    int(np.isfinite(d).sum()),
    "turn",
    np.degrees(wrap(th)).round(1),
)
