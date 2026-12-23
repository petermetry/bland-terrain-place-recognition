import json, pickle
from plotstyle import *
from recognisers import *

here = os.path.dirname(os.path.abspath(__file__))
OUT, F = os.path.join(here, "..", "results"), os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
X = pickle.load(open(f"{OUT}/example.pkl", "rb"))
REC = R["recognition"]
M = {
    "bag of words (ORB)": (C["orange"], "s", "bag of words"),
    "polar elevation map": (C["purple"], "^", "polar elevation map"),
    "rock constellation": (C["blue"], "o", "rock constellation"),
}

fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.3), width_ratios=(1.25, 1, 1))
T = X["tr"][301]
P, part = T["P"], T["part"]
for k, c, l in (
    (0, C["grey"], "out"),
    (1, C["green"], "small loop, twice"),
    (2, C["blue"], "back, opposite"),
):
    ax[0, 0].plot(
        P[part == k][:, 1],
        P[part == k][:, 0],
        color=c,
        label=l,
        lw=3 if k == 0 else 1.4,
        ls=LS[k],
        alpha=0.5 if k == 0 else 1,
    )
ax[0, 0].set(
    aspect="equal", title="Track", xlabel="y [m]", ylabel="x [m]", ylim=(-24, 34), xlim=(-34, 42)
)
ax[0, 0].legend(fontsize=7, loc="upper left")
n = len(P)
ki, kj = 30, n - 26
for a, i, t in (
    (ax[0, 1], 0, "Place seen on the way out"),
    (ax[0, 2], 1, "Same place on the way back"),
):
    a.imshow(X["img"][i], cmap="gray")
    a.set_title(t)
    noaxis(a)
rc = RockConstellation()
# a correct match between the way back and the way out, seen from the opposite direction
best = max(
    (
        c
        for c in X["CL"]["rock constellation"]
        if c[4] and part[c[0]] == 2 and part[c[1]] == 0 and abs(c[3][2]) > 2
    ),
    key=lambda c: c[2],
)
im = {min(m[2] for m in [v]): k for k, v in X["maps"].items()}
key = lambda q: next(k for k, v in X["maps"].items() if v[2] == q and k > 14)
ka, kb = key(best[0]), key(best[1])
A, B = (rc.rocks(*X["maps"][k][:2]) for k in (ka, kb))
th = best[3][2]
Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Z = A[:, :2] @ Rm.T + best[3][:2]
d, ix = cKDTree(B[:, :2]).query(Z, distance_upper_bound=0.3)
ex = (-NM * C_ / 2 + 4, NM * C_ / 2 + 4, -NM * C_ / 2, NM * C_ / 2)
for a, k, Q, t in ((ax[1, 0], kb, B, "Local map, out"), (ax[1, 1], ka, A, "Local map, back")):
    hp, sn, _ = X["maps"][k]
    a.imshow(
        np.where(sn, hp, np.nan), cmap="gray", vmin=-0.12, vmax=0.25, origin="lower", extent=ex
    )
    a.plot(Q[:, 0], Q[:, 1], "o", mfc="none", color=C["gold"], ms=4, mew=1)
    a.set(title=t, xticks=[-5, 0, 5, 10, 15], xlabel="x [m]")
ax[1, 0].set_ylabel("y [m]")
a = ax[1, 2]
g = np.isfinite(d)
a.scatter(B[:, 0], B[:, 1], s=B[:, 2] * 250, facecolors="none", edgecolors=C["grey"], label="out")
a.scatter(
    Z[:, 0], Z[:, 1], s=A[:, 2] * 120, color=C["blue"], marker="x", lw=1, label="back, rotated"
)
a.set(
    aspect="equal",
    title=f"{g.sum()} rocks coincide (circle: out)",
    xlabel="x [m]",
    xlim=ex[:2],
    ylim=ex[2:],
)
[letter(a, s) for a, s in zip(ax.flat, "abcdef")]
fig.savefig(f"{F}/example.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), width_ratios=(1, 1.05, 1.15))
y = -np.arange(3)
for j, (k, mfc) in enumerate((("same direction", None), ("opposite direction", "w"))):
    for m, (c, mk, l), yy in zip(M, M.values(), y):
        v = 100 * REC[m][k]["recall"]
        ax[0].barh(
            yy - 0.36 * j + 0.18,
            v,
            height=0.32,
            color=c if j == 0 else "w",
            edgecolor=c,
            hatch=None if j == 0 else "////",
        )
        ax[0].text(v + 2, yy - 0.36 * j + 0.18, f"{v:.0f}", va="center", fontsize=8)
ax[0].set(
    yticks=y,
    xlim=(0, 118),
    xticks=[0, 50, 100],
    xlabel="places recognised [%]",
    title="Hatched: opposite direction",
)
ax[0].set_yticklabels(["bag of\nwords", "polar\nmap", "rocks"])
a = ax[1]
for m, (c, mk, l) in M.items():
    e = REC[m]["opposite direction"]
    a.plot(
        100 * np.array(e["recall_curve"]),
        100 * np.array(e["precision"]),
        color=c,
        ls=LS[list(M).index(m)],
        label=l,
    )
    a.plot(
        100 * e["recall"],
        100 * (1 - e["wrong"] / max(e["accepted"], 1)) if e["accepted"] else 0,
        mk,
        color=c,
        ms=6,
    )
a.set(
    xlabel="places recognised [%]",
    ylabel="matches that are right [%]",
    title="Opposite direction",
    xlim=(0, 100),
    ylim=(-3, 104),
)
A = R["ate"]
lab = {
    "odometry only": "odometry",
    "bag of words (ORB)": "+ bag of words",
    "rock constellation": "+ rocks",
    "both": "+ both",
}
V = np.array([A[k] for k in lab])
for s in range(V.shape[1]):
    ax[2].plot(range(len(lab)), V[:, s], color=C["light"], lw=1, marker="o", ms=3)
ax[2].plot(range(len(lab)), np.median(V, 1), "D-", color="k", ms=5)
ax[2].set_xticks(range(len(lab)), lab.values(), rotation=25, ha="right", rotation_mode="anchor")
ax[2].set(ylabel="track error, RMS [m]", title=f"{V.shape[1]} test tracks (black: median)")
ax[2].set_ylim(0)
fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/results.png")
