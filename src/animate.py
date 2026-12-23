"""One drive with rock-based loop closure as it happens.  Needs ../results/cache/301.pkl, which run.py writes.  Makes ../figures/drive.gif."""

import json, sys
from plotstyle import *
from run import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
S = pickle.load(open(f"{CACHE}/301.pkl", "rb"))
TH = json.load(open(f"{OUT}/results.json"))["recognition"]["rock constellation"]["threshold"]
P, Q, h, part, n = S["P"], S["Q"], S["h"], S["part"], len(S["P"])
rc = RockConstellation()
LOOPS = [(a, b, T) for a, b, s, T, ok, p in S["CL"]["rock constellation"] if s > TH]
WHEN = np.array(
    [a + BACK // 2 for a, _, _ in LOOPS]
)  # a match is known when the local map around keyframe a is complete
rms = lambda X, k: np.sqrt(((X[: k + 1] - P[: k + 1]) ** 2).sum(1).mean())
STEP = 3
fig = plt.figure(figsize=(8.0, 4.6), dpi=100)
g = fig.add_gridspec(2, 2, width_ratios=(1, 1.45))
A, B, D = fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[:, 1])
im = A.imshow(S["img"][0], cmap="gray", vmin=0, vmax=255)
A.set_title("Rover camera")
noaxis(A)
ex = (-NM * C_ / 2 + 4, NM * C_ / 2 + 4, -NM * C_ / 2, NM * C_ / 2)
mp = B.imshow(np.zeros((NM, NM)), cmap="gray", vmin=-0.12, vmax=0.25, origin="lower", extent=ex)
rk = B.plot([], [], "o", mfc="none", color=C["gold"], ms=5, mew=1.2)[0]
B.set(title="Local height map and its rocks", facecolor="w")
noaxis(B)
D.plot(P[:, 1], P[:, 0], color=C["light"], lw=5, solid_capstyle="round", label="true track")
od = D.plot([], [], color=C["orange"], ls="--", lw=1.4, label="odometry")[0]
es = D.plot([], [], color=C["blue"], lw=1.6, label="with rock matches")[0]
lk = D.plot([], [], color=C["green"], lw=0.9, alpha=0.8, label="recognised place")[0]
ro = D.plot([], [], "o", color="w", mec=C["blue"], mew=2, ms=8, zorder=5)[0]
D.set(aspect="equal", xlim=(-34, 42), ylim=(-26, 50), xlabel="y [m]", ylabel="x [m]")
D.legend(loc="upper right", fontsize=7.5)
note = D.text(
    0.02, 0.98, "", transform=D.transAxes, ha="left", va="top", fontsize=8.5, linespacing=1.4
)
state = dict(X=Q.copy(), m=0)


def draw(i):
    k = min(i * STEP, n - 1)
    L = [l for l, w in zip(LOOPS, WHEN) if w <= k]
    if len(L) > state["m"] and k > 1:
        X, H = optimise(Q[: k + 1], h[: k + 1], L)
        state.update(X=X, m=len(L), H=H, k=k)
    X = state["X"]
    if state["m"] and k >= len(X):  # carry the estimate forward with odometry until the next match
        d = state["H"][-1] - h[state["k"]]
        c, s = np.cos(d), np.sin(d)
        X = np.r_[X, X[-1] + (Q[len(X) : k + 1] - Q[state["k"]]) @ np.array([[c, s], [-s, c]])]
    X = X[: k + 1]
    im.set_data(S["img"][k])
    if k >= 4:
        hp, sn, _ = S["M"][k]
        mp.set_data(np.where(sn, hp, np.nan))
        rk.set_data(*(rc.rocks(hp, sn)[:, :2].T))
    od.set_data(Q[: k + 1, 1], Q[: k + 1, 0])
    es.set_data(X[:, 1], X[:, 0])
    ro.set_data([X[-1, 1]], [X[-1, 0]])
    q = [[X[a, ::-1], X[b, ::-1], [np.nan] * 2] for a, b, _ in L[-14:] if a <= k and b <= k]
    lk.set_data(*(np.array(q).reshape(-1, 2).T if q else ([], [])))
    leg = ("driving out", "small loop, twice", "driving back")[part[k]]
    note.set_text(
        f"{leg}\n{len(L)} places recognised\nerror: odometry {rms(Q, k):.1f} m\nwith rocks {rms(X, k):.1f} m"
    )
    if i % 20 == 0:
        print(k, len(L), round(rms(Q, k), 2), round(rms(X, k), 2), flush=True)


if __name__ == "__main__":
    print("loops", len(LOOPS), "threshold", round(TH, 2))
    movie(f"{F}/drive.gif", fig, draw, (n + STEP - 1) // STEP + 1, fps=8, colors=64, hold=3)
