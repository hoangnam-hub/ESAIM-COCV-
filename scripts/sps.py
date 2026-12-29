"""SPS: Shadow Price Search.
One time step of the chance-constrained problem, on a finite volume mesh, is the finite convex problem
   min  F_h(rho) + D^2(rho,rho_prev)/(2 dt)   s.t.  sum w p rho >= m ,
where D is a weighted dual distance; its edge weights come from one linear predictor step.  It is solved through the
strictly increasing scalar function g(lam) = sum w p rho(lam); rho(lam) comes from a strictly convex problem in u = log rho.
"""
import numpy as np, scipy.sparse as sp, time
from scipy.linalg import solveh_banded
from scipy.sparse.linalg import splu

class Mesh:
    """cells with volumes w, cost V, satisfaction probabilities p; edges (I,J) with transmissibility W"""
    def __init__(s, w, V, p, I, J, W, chain):
        s.w, s.V, s.p, s.I, s.J, s.W, s.chain, s.n = w, V, p, I, J, W, chain, len(w)
        s.dV = V[J] - V[I]; s.dp = p[J] - p[I]
    def div(s, f):                       # sum of outgoing fluxes f_{I->J}
        if s.chain:
            r = np.zeros(s.n); r[:-1] += f; r[1:] -= f; return r
        return np.bincount(s.I, f, s.n) - np.bincount(s.J, f, s.n)
    def factor(s, diag, k):              # solver for diag + sum_e k_e (e_I-e_J)(e_I-e_J)^T
        if s.chain:
            ab = np.zeros((2, s.n)); ab[1] = diag; ab[1, :-1] += k; ab[1, 1:] += k; ab[0, 1:] = -k
            return lambda b: solveh_banded(ab, b, check_finite=False)
        d = diag + np.bincount(s.I, k, s.n) + np.bincount(s.J, k, s.n)
        A = sp.csc_matrix((np.concatenate([d, -k, -k]), (np.concatenate([np.arange(s.n), s.I, s.J]), np.concatenate([np.arange(s.n), s.J, s.I]))), shape=(s.n, s.n))
        return splu(A, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0).solve

def chain_mesh(a, b, N, Vf, pf):
    h = (b - a) / N; x = a + h * (np.arange(N) + .5)
    return Mesh(np.full(N, h), Vf(x), pf(x), np.arange(N - 1), np.arange(1, N), np.full(N - 1, 1 / h), True), x, h

def energy(M, r, sig2): return np.sum(M.w * r * (sig2 * np.log(np.maximum(r, 1e-300)) + M.V))

FLOOR = 1e-30                            # lower bound of the predictor, only used in the mobility
class SPS:
    """one constrained step for a fixed time step dt.  Counters: evals = subproblems (trials), newton = inner Newton iterations, lin = linear systems"""
    def __init__(s, M, m, dt, sig2=1., tol=1e-10, search="newton", inner_tol=1e-6):
        s.M, s.m, s.dt, s.s2, s.tol, s.search, s.itol = M, m, dt, sig2, tol, search, inner_tol
        s.lin = s.evals = s.newton = s.repaired = 0
    def G(s, r): return np.sum(s.M.w * s.M.p * r)
    def inner(s, lam, u, rp, k):
        """trial problem: damped Newton for the strictly convex Psi_lam(u), stopped once a full step is smaller than inner_tol
        and the density recovered from the mass balance is positive.
        Returns u, this density r, a solver for the last Newton matrix, and
        eta = sig2*sum w (r log(r/e^u) - r + e^u), the Lagrangian suboptimality of r (Theorem on the certificate)"""
        M, s2 = s.M, s.s2; dq = M.dV - lam * M.dp
        def fun(u): du = u[M.J] - u[M.I]; return np.sum(M.w * (np.exp(u) - rp * u)) + np.sum(k * (s2 * du * du / 2 + du * dq))
        val = None; extra = 0
        for it in range(200):
            e = np.exp(u); res = M.w * (e - rp) + M.div(-k * (s2 * (u[M.J] - u[M.I]) + dq))
            sol = M.factor(M.w * e, k * s2); s.lin += 1; s.newton += 1
            d = -sol(res); dec = -res @ d; big = np.abs(d).max()
            if big < 0.5: u = u + d; val = None
            elif dec < 1e-12: u = u + np.clip(d, -1., 1.); val = None      # only almost empty cells still move; Psi does not see them
            else:
                if val is None: val = fun(u)
                t = 1.
                while True:
                    un = u + t * d
                    if un.max() < 300:
                        v = fun(un)
                        if v <= val - 1e-4 * t * dec or t < 1e-8: break
                    t /= 2
                u, val = un, v
            if big < s.itol:                                  # density from the exact mass balance; must be positive
                e = np.exp(u); r = rp - M.div(-k * (s2 * (u[M.J] - u[M.I]) + dq)) / M.w
                extra += 1
                if r.min() > 0 or extra > 3: break
        s.evals += 1; s.balance = np.sum(M.w * np.abs(e - r)); s.pos = r.min()
        if s.pos <= 0: s.repaired += 1; r = np.where(r > 0, r, e)                       # rounding in almost empty cells
        x = np.maximum((r - e) / e, -1 + 1e-15); s.eta = s2 * np.sum(M.w * e * ((1 + x) * np.log1p(x) - x))
        return u, r, sol
    def slope(s, u, sol, k):
        M = s.M; up = sol(M.div(-k * M.dp)); s.lin += 1       # u'(lam)
        return np.sum(M.w * M.p * np.exp(u) * up)
    def predictor(s, rp, lam):
        """linear implicit Fokker-Planck step with potential V - lam p; symmetric M-matrix system"""
        M = s.M; q = (M.V - lam * M.p) / s.s2; q = q - q.min(); pi = np.exp(-q)
        v = M.factor(M.w * pi, s.dt * s.s2 * M.W * np.sqrt(pi[M.I] * pi[M.J]))(M.w * rp); s.lin += 1
        rh = np.maximum(pi * v, FLOOR); return s.dt * .5 * (rh[M.I] + rh[M.J]) * M.W, np.log(rh)
    def free(s, rp, lam0=0.):
        """free trial (lam = 0) for the current predictor"""
        k, u = s.predictor(rp, lam0); u0, r0, sol = s.inner(0., u, rp, k); return r0, k, u, u0, sol
    def step(s, rp, lam0=0., trial=None):
        """free trial, then scalar search on (0, infinity); info refers to this fixed predictor"""
        n0, e0 = s.newton, s.evals
        r0, k, u, u0, sol = trial if trial is not None else s.free(rp, lam0)
        s.info = dict(trials=0, newton=s.newton - n0, viol=s.G(r0) - s.m, eta=s.eta, gap=s.eta, balance=s.balance)
        if s.G(r0) >= s.m: return r0, 0.
        lo, hi, lam = 0., None, max(lam0, 0.); n = 0
        if lam == 0.: r = r0; u = u0                          # g(0) is known: go on with its Newton value
        else: u, r, sol = s.inner(lam, u, rp, k); n = 1
        best = None; width = [np.inf, np.inf]
        for it in range(200):
            f = s.G(r) - s.m
            if f >= 0:
                hi = lam; best = (r, lam, f, s.eta, s.balance)
                if f <= s.tol: break
            else: lo = lam
            if hi is not None and hi - lo < 1e-14 * (1 + hi): break
            if s.search == "newton":
                new = lam - (f - .5 * s.tol) / s.slope(u, sol, k)
                if hi is None:                                # expansion: capped Newton, doubling from the seventh trial on
                    new = min(new, 2 * lam + 10 * s.s2)
                    if n >= 7: new = max(new, 2 * lam)
            else: new = np.inf if hi is not None else max(2 * lam, 1e-3)
            if hi is not None:
                if not (lo < new < hi) or hi - lo > .5 * width[0]: new = .5 * (lo + hi)
                width = [width[1], hi - lo]
            lam = new; u, r, sol = s.inner(lam, u, rp, k); n += 1
        r, lam, f, eta, bal = best
        s.info = dict(trials=n, newton=s.newton - n0, viol=f, eta=eta, gap=eta + lam * f, balance=bal); return r, lam

COLS = ["t", "lam", "G", "F", "trials", "newton", "eta", "gap", "balance", "refresh"]
def run(M, m, r, T, tau, sig2=1., tol=1e-10, graded=True, search="newton", cb=None):
    """march to time T.  Returns the density, the history (columns COLS), the list of contact times and the counters.
    contact = True means: the constraint is in contact.  The flag is updated after every accepted free density (lam = 0):
    G(r) > m + tol clears it; m <= G(r) <= m + tol sets it, and a new contact time is recorded if it was clear before.
    S.log counts: located (Step 3), band (free trial ends in the contact band while the flag is clear), released, free_after_refresh"""
    S = SPS(M, m, tau, sig2, tol, search); G = S.G; t = 0.; lam = 0.; k = 0; contacts = []; bis = 0; S.log = dict(located=0, band=0, released=0, free_after_refresh=0)
    contact = G(r) <= m + tol; H = [(0., 0., G(r), energy(M, r, sig2), 0, 0, 0., 0., 0., 0)]
    if contact: contacts.append(0.)
    while t < T - 1e-12:
        S.dt = tau
        if graded and contact and (2 * k + 1) * tau < 1: S.dt = (2 * k + 1) * tau ** 2; k += 1
        S.dt = min(S.dt, T - t); trial = S.free(r, lam)
        if G(trial[0]) < m and not contact:                   # Step 3: here G(r) > m + tol
            contact = True; k = 0; S.log["located"] += 1
            if graded:
                a, b, ra = 0., S.dt, None
                while b - a > 1e-12 * tau:
                    S.dt = .5 * (a + b); q = S.free(r)[0]; bis += 1
                    if G(q) >= m:
                        a, ra = S.dt, q
                        if G(q) <= m + tol: break
                    else: b = S.dt
                if ra is not None: r = ra; t += a             # previous density := accepted density, previous multiplier := 0
                lam = 0.; contacts.append(t); H.append((t, 0., G(r), energy(M, r, sig2), 0, 0, 0., 0., 0., 0)); continue
            contacts.append(t)                                # uniform steps: the event is not located inside the step
        rn, ln = S.step(r, lam, trial); I = S.info; ref = 0
        if abs(ln - lam) > sig2: rn, ln = S.step(r, ln); ref = 1; I = {q: (S.info[q] + I[q] if q in ("trials", "newton") else S.info[q]) for q in I}; S.log["free_after_refresh"] += ln == 0.
        r, lam = rn, ln; t += S.dt; H.append((t, lam, G(r), energy(M, r, sig2), I["trials"], I["newton"], I["eta"], I["gap"], I["balance"], ref))
        if lam == 0.:                                         # a free density was accepted, directly or after a refresh
            if G(r) > m + tol: S.log["released"] += contact; contact = False
            elif not contact: contact = True; k = 0; contacts.append(t); S.log["band"] += 1
        if cb: cb(t, r, lam)
    S.bis = bis; return r, np.array(H), contacts, S

def bern(z):
    out = np.empty_like(z); q = np.abs(z) < 1e-8; out[q] = 1 - z[q] / 2; out[~q] = z[~q] / np.expm1(z[~q]); return out
def reference_step(M, r, lam, dt):
    """implicit Euler with Scharfetter-Gummel fluxes (sigma=1), used as an independent reference"""
    from scipy.linalg import solve_banded
    d = M.dV - lam * M.dp; Bp, Bm = M.W * bern(d), M.W * bern(-d); n = M.n
    mn = M.w.copy(); up = np.zeros(n); lo = np.zeros(n); mn[:-1] += dt * Bp; mn[1:] += dt * Bm; up[1:] = -dt * Bm; lo[:-1] = -dt * Bp
    return solve_banded((1, 1), np.vstack([up, mn, lo]), M.w * r)
def gauss(M, x, mu, sd):
    r = np.exp(-.5 * ((x - mu) / sd) ** 2); return r / np.sum(M.w * r)
