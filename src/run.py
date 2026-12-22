import json, os, pickle, time
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from recognisers import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
cv2.setNumThreads(1)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def rel(P, h, i, j):
    """Pose of keyframe i seen from keyframe j."""
    d = P[i] - P[j]
    c, s = np.cos(h[j]), np.sin(h[j])
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(h[i] - h[j])])


def revisits(P, yaw, r=3.0):
    """Keyframes that lie within r metres of an earlier one: set with the same heading (20 deg), set with the opposite heading."""
    out = (set(), set())
    for i in range(GAP, len(P)):
        near = np.hypot(*(P[: i - GAP] - P[i]).T) < r
        a = np.abs(wrap(yaw[: i - GAP] - yaw[i]))
        if (near & (a < np.radians(20))).any():
            out[0].add(i)
        elif (near & (a > np.radians(160))).any():
            out[1].add(i)
    return out


def closures(S, name, R):
    """(i, j, score, relative pose, correct): correct when the pose is within 1.5 m and 8 deg of the truth (polar map: heading 15 deg, distance 3 m)."""
    o = R.run(S) if name.startswith("bag") else R.run(S, S["M"])
    out = []
    for i, j, s, T in o:
        a, b = (i, j) if name.startswith("bag") else (S["M"][i][2], S["M"][j][2])
        t = rel(S["P"], S["yaw"], a, b)
        if T is None:
            ok = False
        elif name.startswith("polar"):
            ok = np.hypot(*t[:2]) < 3 and abs(wrap(T[2] - t[2])) < np.radians(15)
        else:
            ok = np.hypot(*(T[:2] - t[:2])) < 1.5 and abs(wrap(T[2] - t[2])) < np.radians(8)
        out.append(
            (
                int(a),
                int(b),
                float(s),
                None if T is None else T.tolist(),
                bool(ok),
                int(S["part"][i]),
            )
        )
    return out


def optimise(Q, h, loops):
    """SE(2) pose graph: odometry edges plus loop closures with a Cauchy loss."""
    n = len(Q)
    od = [rel(Q, h, k + 1, k) for k in range(n - 1)]
    E = [(k + 1, k, od[k], np.array([1 / 0.02, 1 / 0.02, 1 / 0.005])) for k in range(n - 1)] + [
        (i, j, np.array(T), np.array([1 / 0.3, 1 / 0.3, 1 / 0.03]) / 3) for i, j, T in loops
    ]
    I = np.array([e[0] for e in E])
    J = np.array([e[1] for e in E])
    Z = np.array([e[2] for e in E])
    W = np.array([e[3] for e in E])
    lp = np.arange(len(E)) >= n - 1

    def f(x):
        X = np.r_[[Q[0][0], Q[0][1], h[0]], x].reshape(n, 3)
        d = X[I, :2] - X[J, :2]
        c, s = np.cos(X[J, 2]), np.sin(X[J, 2])
        r = (
            np.c_[
                c * d[:, 0] + s * d[:, 1] - Z[:, 0],
                -s * d[:, 0] + c * d[:, 1] - Z[:, 1],
                wrap(X[I, 2] - X[J, 2] - Z[:, 2]),
            ]
            * W
        )
        q = (r**2).sum(1)
        w = np.where(lp, np.sqrt(np.log1p(q) / np.maximum(q, 1e-12)), 1)
        return (r * w[:, None]).ravel()

    A = lil_matrix((3 * len(E), 3 * n), dtype=int)
    for k in range(len(E)):
        for v in (I[k], J[k]):
            A[3 * k : 3 * k + 3, 3 * v : 3 * v + 3] = 1
    s = least_squares(
        f, np.c_[Q, h].ravel()[3:], jac_sparsity=A[:, 3:], x_scale=1.0, method="trf", max_nfev=60
    )
    X = np.r_[[Q[0][0], Q[0][1], h[0]], s.x].reshape(n, 3)
    return X[:, :2], X[:, 2]


CACHE = os.environ.get("PLACE_CACHE", os.path.join(OUT, "cache"))


def one(a):
    """Render one drive, build its local maps and run all recognisers.  Only light results are kept; finished drives are read from the cache."""
    seed, bow = a
    f = f"{CACHE}/{seed}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    S = sequence(seed)
    S.pop("ter")
    S["M"] = [submap(S, k) for k in range(len(S["P"]))]
    rk = RockConstellation()
    CL = {r.name: closures(S, r.name, r) for r in (bow, ElevationPolar(), rk)}
    o = {k: S[k] for k in ("P", "yaw", "part", "Q", "h")}
    o.update(CL=CL, rocks=[len(rk.rocks(*m[:2])) for m in S["M"][GAP:]])
    if seed == 301:
        o["M"] = dict(enumerate(S["M"]))
        o["img"] = [q["img"] for q in S["F"]]
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(o, open(f, "wb"))
    print("drive", seed, flush=True)
    return o


WORKERS = int(os.environ.get("WORKERS", 2))


def main():
    t = time.time()
    VAL, TEST = [201, 202, 203, 204], [301, 302, 303, 304, 305, 306, 307, 308]
    bow = BagOfWords([q["img"] for q in sequence(200)["F"][::2]])
    names = [bow.name, ElevationPolar.name, RockConstellation.name]
    res, tr = {}, {}
    with ProcessPoolExecutor(WORKERS) as ex:
        D = dict(zip(VAL + TEST, ex.map(one, [(s, bow) for s in VAL + TEST])))
    CL = {k: {s: D[s]["CL"][k] for s in VAL + TEST} for k in names}
    print("recognised", round(time.time() - t), flush=True)
    for nm, c in CL.items():
        wrong = [x[2] for s in VAL for x in c[s] if not x[4]]
        th = max(wrong) * 1.05
        e = dict(threshold=float(th))
        for p, k in ((0, "same direction"), (1, "opposite direction")):
            RV = {s: revisits(D[s]["P"], D[s]["yaw"])[p] for s in TEST}
            n = sum(map(len, RV.values()))
            q = [x for s in TEST for x in c[s] if x[0] in RV[s]]
            acc = [x for x in q if x[2] > th]
            o = sorted(q, key=lambda x: -x[2])
            tp = np.cumsum([x[4] for x in o])
            pr = tp / np.arange(1, len(o) + 1)
            e[k] = dict(
                recall=float(sum(x[4] for x in acc) / n),
                accepted=len(acc),
                wrong=int(sum(not x[4] for x in acc)),
                revisits=int(n),
                precision=pr.tolist(),
                recall_curve=(tp / n).tolist(),
            )
        res[nm] = e
        print(
            nm,
            e["threshold"],
            {
                k: {a: b for a, b in v.items() if not isinstance(b, list)}
                for k, v in e.items()
                if isinstance(v, dict)
            },
            flush=True,
        )
    RC = [r for s in TEST for r in D[s]["rocks"]]
    ATE = {
        k: []
        for k in ["odometry only"] + [k for k in names if not k.startswith("polar")] + ["both"]
    }
    for s in TEST:
        S = D[s]
        ate = lambda X: float(np.sqrt(((X - S["P"]) ** 2).sum(1).mean()))
        ATE["odometry only"].append(ate(S["Q"]))
        L = {
            nm: [(a, b, T) for a, b, sc, T, ok, p in CL[nm][s] if sc > res[nm]["threshold"]]
            for nm in CL
            if not nm.startswith("polar")
        }
        L["both"] = sum(L.values(), [])
        X_ = {}
        for nm, l in L.items():
            X, _ = optimise(S["Q"], S["h"], l)
            ATE[nm].append(ate(X))
            X_[nm] = X
        tr[s] = dict(P=S["P"], yaw=S["yaw"], Q=S["Q"], part=S["part"], X=X_, loops=L)
    print({k: np.round(v, 2).tolist() for k, v in ATE.items()}, round(time.time() - t))
    json.dump(
        dict(
            recognition=res,
            ate=ATE,
            rocks_per_map=[float(np.percentile(RC, q)) for q in (5, 50, 95)],
            length=float(len(D[301]["P"])),
        ),
        open(f"{OUT}/results.json", "w"),
    )
    s = 301
    json.dump(
        {k: {str(a): b for a, b in v.items()} for k, v in CL.items()},
        open(f"{OUT}/closures.json", "w"),
    )
    jb = int(np.argmin(np.hypot(*(D[s]["P"] - D[s]["P"][30]).T) + 99 * (D[s]["part"] < 2)))
    ex_ = dict(
        tr=tr,
        img=[D[s]["img"][k] for k in (30, jb)],
        maps=D[s]["M"],
        CL={k: v[s] for k, v in CL.items()},
    )
    pickle.dump(ex_, open(f"{OUT}/example.pkl", "wb"))


if __name__ == "__main__":
    main()
