"""Three ways of recognising a place.  Each returns candidate loop closures (i, j, score, relative pose)."""

import cv2, numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, distance_transform_edt
from scipy.spatial import cKDTree
from dataset import *

GAP = 25  # keyframes that must lie between query and candidate
K = np.array([[FOC, 0, (W - 1) / 2], [0, FOC, (H - 1) / 2], [0, 0, 1.0]])


# ------------------------------------------------------------------ 1. bag of visual words
class BagOfWords:
    """ORB features, 1000-word vocabulary trained on other sites, tf-idf scoring, PnP-RANSAC check on the best candidate."""

    name = "bag of words (ORB)"

    def __getstate__(self):
        return {
            k: v for k, v in self.__dict__.items() if k != "orb"
        }  # OpenCV objects cannot be sent to other processes

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.orb = cv2.ORB_create(800, fastThreshold=6)

    def __init__(self, train_imgs, nw=1000, seed=0):
        self.orb = cv2.ORB_create(800, fastThreshold=6)
        D = np.concatenate(
            [
                d
                for d in (self.orb.detectAndCompute(i, None)[1] for i in train_imgs)
                if d is not None
            ]
        )
        rng = np.random.default_rng(seed)
        D = D[rng.permutation(len(D))[:40000]]
        C = D[rng.permutation(len(D))[:nw]]
        for _ in range(6):
            a = self.words(D, C)
            B = np.unpackbits(D, axis=1)
            s = np.zeros((nw, 256))
            np.add.at(s, a, B)
            n = np.bincount(a, minlength=nw)
            C = np.where(
                (n > 0)[:, None], np.packbits((s / np.maximum(n, 1)[:, None] > 0.5), axis=1), C
            )
        self.C = C
        h = np.stack(
            [
                np.bincount(self.words(d, C), minlength=nw) > 0
                for d in (self.orb.detectAndCompute(i, None)[1] for i in train_imgs)
                if d is not None
            ]
        )
        self.idf = np.log(len(h) / np.maximum(h.sum(0), 0.5))

    @staticmethod
    def words(D, C):
        return np.array(
            [m.trainIdx for m in cv2.BFMatcher(cv2.NORM_HAMMING).match(D, C.astype(np.uint8))]
        )

    def run(self, S):
        V, G, out = [], [], []
        for f in S["F"]:
            k, d = self.orb.detectAndCompute(f["img"], None)
            h = (
                np.bincount(self.words(d, self.C), minlength=len(self.C)) * self.idf
                if d is not None and len(d)
                else np.zeros(len(self.C))
            )
            V.append(h / max(np.linalg.norm(h), 1e-9))
            G.append((np.array([p.pt for p in k]).reshape(-1, 2), d))
        V = np.array(V)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        for i in range(GAP, len(V)):
            s = V[: i - GAP] @ V[i]
            if not len(s):
                continue
            best = (0, None, None)
            for j in np.argsort(-s)[:3]:
                (pa, da), (pb, db) = G[i], G[j]
                if da is None or db is None:
                    continue
                m = [
                    q[0]
                    for q in bf.knnMatch(da, db, k=2)
                    if len(q) == 2 and q[0].distance < 0.8 * q[1].distance
                ]
                if len(m) < 8:
                    continue
                a, b = pa[[q.queryIdx for q in m]], pb[[q.trainIdx for q in m]]
                X = S["F"][j]["B"][b[:, 1].astype(int), b[:, 0].astype(int)]
                ok = np.isfinite(X).all(1)
                if ok.sum() < 8:
                    continue
                r, rv, tv, inl = cv2.solvePnPRansac(
                    X[ok].astype(np.float64),
                    a[ok].astype(np.float64),
                    K,
                    None,
                    reprojectionError=2.5,
                    iterationsCount=300,
                    confidence=0.999,
                )
                n = 0 if inl is None else len(inl)
                if r and n > best[0]:
                    Rm = cv2.Rodrigues(rv)[0]
                    c = -Rm.T @ tv[:, 0]
                    f = Rm[2]
                    best = (n, j, np.array([c[0], c[1], np.arctan2(f[1], f[0])]))
            out.append((i, best[1] if best[1] is not None else int(s.argmax()), best[0], best[2]))
        return out


# ------------------------------------------------------------------ local elevation maps shared by the geometric methods
C_, NM, BACK = 0.15, 170, 14  # 25 m x 25 m local map from the last 14 keyframes


def submap(S, k):
    """Elevation map in the odometry-aligned frame of keyframe k-BACK/2 (middle of the window)."""
    m = max(0, k - BACK // 2)
    Q, h = S["Q"], S["h"]
    c, s = np.cos(h[m]), np.sin(h[m])
    sw, sz = np.zeros(NM * NM), np.zeros(NM * NM)
    z0 = 0.0
    for q in range(max(0, k - BACK), k + 1):
        B = S["F"][q]["B"].reshape(-1, 3)
        B = B[np.isfinite(B[:, 2])][::2]
        d = h[q] - h[m]
        cd, sd = np.cos(d), np.sin(d)
        t = Q[q] - Q[m]
        tx, ty = c * t[0] + s * t[1], -s * t[0] + c * t[1]
        x, y = cd * B[:, 0] - sd * B[:, 1] + tx, sd * B[:, 0] + cd * B[:, 1] + ty
        r = np.hypot(B[:, 0], B[:, 1])
        w = 1 / (0.0014 * r**2 + 0.01) ** 2
        i, j = np.floor(y / C_ + NM / 2).astype(int), np.floor((x - 4) / C_ + NM / 2).astype(int)
        o = (i >= 0) & (j >= 0) & (i < NM) & (j < NM)
        id_ = i[o] * NM + j[o]
        n0 = np.bincount(id_, w[o], NM * NM)
        v = B[:, 2]
        if q > max(0, k - BACK):
            ov = (n0 > 0) & (sw > 0)
            a = np.bincount(id_, w[o] * v[o], NM * NM)
            z0 = np.median(sz[ov] / sw[ov] - a[ov] / n0[ov]) if ov.sum() > 50 else z0
        sw += n0
        sz += np.bincount(id_, w[o] * (v[o] + z0), NM * NM)
    z = np.where(sw > 0, sz / np.maximum(sw, 1e-9), np.nan).reshape(NM, NM)
    seen = np.isfinite(z)
    ix = distance_transform_edt(~seen, return_distances=False, return_indices=True)
    f = z[tuple(ix)]
    w = gaussian_filter(seen.astype(float), 6)
    hp = np.where(seen, f - gaussian_filter(np.where(seen, f, 0), 6) / np.maximum(w, 0.05), 0)
    return hp, seen, m


class ElevationPolar:
    """Rotation-invariant polar descriptor of the local elevation map (scan-context style), checked by correlating the maps."""

    name = "polar elevation map"
    NR, NA = 20, 60

    def desc(self, hp, seen, c=(NM / 2, NM / 2 - 4 / C_)):
        i, j = np.mgrid[0:NM, 0:NM]
        r = np.hypot(i - c[0], j - c[1]) * C_
        a = np.arctan2(i - c[0], j - c[1])
        k = (np.minimum((r / 10 * self.NR).astype(int), self.NR)) * self.NA + (
            (a + np.pi) / (2 * np.pi) * self.NA
        ).astype(int) % self.NA
        D = np.full((self.NR + 1) * self.NA, 0.0)
        np.maximum.at(D, k.ravel(), np.where(seen, np.clip(hp, 0, 0.6), 0).ravel())
        return D[: self.NR * self.NA].reshape(self.NR, self.NA)

    def run(self, S, M):
        D = [self.desc(hp, sn) for hp, sn, _ in M]
        F = np.fft.rfft(np.array([(d - d.mean()) / (d.std() + 1e-9) for d in D]), axis=2)
        out = []
        for i in range(GAP, len(D)):
            x = np.fft.irfft((F[: i - GAP] * np.conj(F[i])[None]).sum(1), self.NA, axis=1) / (
                self.NR * self.NA
            )
            if not len(x):
                continue
            j = x.max(1).argmax()
            sh = x[j].argmax()
            th = -sh * 2 * np.pi / self.NA
            out.append((i, int(j), float(x[j, sh]), np.array([0, 0, -th])))
        return out


class RockConstellation:
    """Rocks extracted from the local map are points with a height; two places match when many inter-rock distances agree.
    Votes come from a hash of point pairs (distance, heights), then a rigid fit counts the rocks that coincide.
    """

    name = "rock constellation"

    def rocks(self, hp, seen):
        g = gaussian_filter(hp, 0.6)
        pk = (g == maximum_filter(g, 5)) & (g > 0.055) & seen
        i, j = np.nonzero(pk)
        o = np.argsort(-g[i, j])[:60]
        return np.c_[(j[o] - NM / 2 + 0.5) * C_ + 4, (i[o] - NM / 2 + 0.5) * C_, g[i[o], j[o]]]

    @staticmethod
    def fit(A, B):
        ma, mb = A.mean(0), B.mean(0)
        U = (A - ma).T @ (B - mb)
        th = np.arctan2(U[0, 1] - U[1, 0], U[0, 0] + U[1, 1])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return R, mb - R @ ma, th

    def align(self, A, B, tol=0.30):
        """Largest set of rocks of A that lands on rocks of B under one rotation and shift."""
        if len(A) < 6 or len(B) < 6:
            return 0, None
        a, b = A[:26], B[:40]
        dA, dB = np.linalg.norm(a[:, None, :2] - a[None, :, :2], axis=-1), np.linalg.norm(
            b[:, None, :2] - b[None, :, :2], axis=-1
        )
        p, q = np.nonzero(np.triu((dA > 2.5) & (dA < 14)))
        best = (0, None)
        T = cKDTree(B[:, :2])
        lb = np.log(b[:, 2])
        la = np.log(a[:, 2])
        order = np.argsort(-(a[p, 2] * a[q, 2]))[:60]
        H = np.abs(la[:, None] - lb[None]) < 0.45
        for k in order:
            u, v = p[k], q[k]
            c = np.argwhere((np.abs(dB - dA[u, v]) < 0.25) & H[u][:, None] & H[v][None])
            if not len(c):
                continue
            ang = np.arctan2(*(b[c[:, 1], :2] - b[c[:, 0], :2]).T[::-1]) - np.arctan2(
                *(a[v, :2] - a[u, :2])[::-1]
            )
            co, si = np.cos(ang), np.sin(ang)
            X = np.stack(
                [
                    co[:, None] * A[None, :, 0] - si[:, None] * A[None, :, 1],
                    si[:, None] * A[None, :, 0] + co[:, None] * A[None, :, 1],
                ],
                -1,
            )
            X += (b[c[:, 0], :2] - X[:, u])[:, None]
            d, ix = T.query(X.reshape(-1, 2), distance_upper_bound=tol)
            ok = np.isfinite(d)
            ix = np.where(ok, ix, 0)
            ok &= (
                np.abs(np.log(B[ix, 2]) - np.repeat(np.log(A[None, :, 2]), len(c), 0).ravel()) < 0.5
            )
            ok = ok.reshape(len(c), -1)
            n = ok.sum(1)
            m = n.argmax()
            if n[m] > best[0]:
                best = (int(n[m]), (ok[m], ix.reshape(len(c), -1)[m]))
        n, s = best
        if n < 3:
            return n, None
        ia, ib = np.nonzero(s[0])[0], s[1][s[0]]
        R, t, th = self.fit(A[ia, :2], B[ib, :2])
        X = A[:, :2] @ R.T + t
        d, ix = T.query(X, distance_upper_bound=tol)
        ok = np.isfinite(d)
        ok[ok] = np.abs(np.log(B[ix[ok], 2] / A[ok, 2])) < 0.5
        vis = ((np.abs(X - [4, 0]) < NM * C_ / 2).all(1)).sum()
        e = len(np.unique(ix[ok]))
        lam = np.pi * tol**2 * len(B) / (NM * C_) ** 2 * vis
        return (
            float(e * np.log(max(e, 1) / max(lam, 0.3)) - (e - lam)) if e > lam else 0.0
        ), np.array([t[0], t[1], th])

    def run(self, S, M, step=2):
        P = [self.rocks(hp, s) for hp, s, _ in M]
        out = []
        for i in range(GAP, len(P)):
            best = (0.0, None, None)
            for j in range(0, i - GAP, step):
                s, T = self.align(P[i], P[j])
                if s > best[0] and T is not None:
                    best = (s, j, T)
            if best[1] is not None:
                out.append((i, best[1], best[0], best[2]))
        return out
