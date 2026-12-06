#!/usr/bin/env python3
"""Checks for the paper "A proof of Haiman's conjecture for hook shapes".  Every number printed in the
paper is asserted here, and every statement of the paper is checked exactly for n <= NMAX (default 5).

Mathematics (notation of the paper).
  * H_n = Hecke algebra of S_n over Z[q], T_s^2 = (q-1) T_s + q.  Elements are dicts {permutation: polynomial}; a
    polynomial is a dict {degree: coefficient}.  Permutations are tuples of values, 0-indexed inside the script and
    printed 1-indexed; (ab)(x) = a(b(x)), so right multiplication by s_i exchanges positions i, i+1.
  * K_u = q^{l(u)/2} C'_u = sum_x P_{x,u}(q) T_x  (monimm.kazhdan_lusztig).
  * delta_v = s_{v-1}...s_1 and  h T_{delta_v} = sum_c T_{delta_c} iota(h)_{c,v},  iota(h)_{c,v} in H_{n-1}
    (Section 3).  Theorem 3.1: iota(K_u)_{c,v} = sum_{u'} m^{(v,c)}_{u',u}(q) K_{u'} with m in N[q].
  * N_k = H_n (x)_{H(S_{n-k})} eps with basis b_x, x an injective sequence of length k, and b'_x = (-1)^{l(d_x)} b_x.
    Definition 4.1:  Phi^(b)_{v,rho}(h) = sgn(rho) (-1)^{b-1} sum_c <b'_c, h b'_{(v, rho c_1, .., rho c_{b-2})}>.
    Lemma 4.2 (recursion through iota), Lemma 4.3 (q = 1),
    Lemma 4.5 (N_1: T_s + 1 has rank one), Lemma 4.6 (good rotations), Theorem 4.8 (positivity on K_u, u != e).
  * Section 7 (unimodality): the sets G_{R,m} of Definition 7.3, the elements b_c and w_c of Section 7.6 with
    Lemma 7.4(1) and the count of G_{R,m} (all R, m <= 6; R <= 5, m <= 10 on the words with the first property),
    Lemmas 7.16 and 7.18 (R <= 5, m <= 10), Figure 1, Examples 7.A and 7.B.  The factors beta_c and sigma_c(w) of
    Example 7.B are computed by hook_formula_check.py (they need the decomposition of Theorem 7.13; see Remark 7.22);
    this script checks their centres and that the terms add up to the independently computed hook values.
  * Section 8: Lemmas 8.4 (relative traces, every vertex), 8.5 (base values) and Theorem 8.1(2) on every T_x;
    Theorem 8.1(1) and Corollary 8.2 at every K_w against M_{c_a}(w) from hook_chain/pieces_char_k.py 1 n; Corollary 8.8;
    the formula of Remark 8.10 against hook_chain/pieces_char_k.py 2 n (n <= 5).
    Remark 8.10 in general (check_interior): for every interior vertex 1 < v < n, every a and every w in S_n, n <= 5,
        Phi^(a)_v(K_w) = sum_{m >= a} sum_{c in G_{v,m}} alpha^(a)_{v,c}(q) <M_c(w), e_{n-m}>,
    with the coefficients alpha in N[q] stored in interior_vertex_coefficients.json; they depend on (v, a, c) only, not
    on n or w.  The identity is asserted exactly (integer polynomials) against hook_chain/pieces_char_k.py v n.  The
    stored coefficients were found by --find-interior (a linear programme in floating point, whose rounded solution is
    then verified exactly before it is written); the check itself uses no floating point.
    Section 8.3, second part: Lemma 8.12 (the maps pr and partial, the two bar identities, lambda_n = lambda_{n-1} partial)
    on every T_x, n <= 5; Theorem 8.13 at every w outside S_{n-1} (positivity and degree bound of the e_{u,w}, the formula
    for partial(K_w)); Corollary 8.14 and its recursion at every K_w, n <= 5; Example 8.B.
    Section 8.4: Proposition 8.15 on every T_x and at every K_w, n <= 5; Proposition 8.16(1) on every T_x for n <= 4,
    (2) and the second formula of (22) on every T_x for n <= 5, and (3), (4) at every K_w, n <= 5, against M_{c_a}(w)
    from hook_chain/pieces_char_k.py 1 n.
  * Section 5: theta_k(h) = tr_{N_k}(h C_k); sum_k theta_k = n eps (Lemma 5.2); theta_k is the trace with characteristic
    (-1)^{k-1} p_k e_{n-k}; sum_v Phi^(a)_{v,e} = phi^{(a,1^{n-a})}_q.  The monomial traces phi^lambda_q(T_x) used for
    comparison come from the Geck-Pfeiffer class polynomials of monimm.kl_graded (the engine of [McN II]), which is
    independent of everything in the paper.

Usage:  python hooks_graded_examples.py [--nmax 5]
        python hooks_graded_examples.py --find-interior    (recomputes interior_vertex_coefficients.json, see below)
"""
import functools
import argparse, itertools, os, sys
from functools import lru_cache

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
from monimm.kazhdan_lusztig import KazhdanLusztig
from monimm.kl_extremal import ExtremalKL
from monimm.kl_graded import hecke_traces
from monimm.ordering import kostka

# ---------------------------------------------------------------------------------------------------------------
# polynomials and the Hecke algebra
# ---------------------------------------------------------------------------------------------------------------

def padd(a, b, s=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + s * v
    return {k: v for k, v in out.items() if v}


def pmul(a, b):
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] = out.get(i + j, 0) + x * y
    return {k: v for k, v in out.items() if v}


def pstr(a):
    if not a:
        return '0'
    t = []
    for k in sorted(a):
        c = a[k]
        m = '' if k == 0 else ('q' if k == 1 else f'q^{k}')
        t.append((f'{c}' if (c != 1 or not m) else '') + m if c > 0 else f'({c}){m}')
    return ' + '.join(t)


def in_N(a):
    return all(v > 0 for v in a.values())


def at_one(a):
    return sum(a.values())


def L(p):
    return sum(1 for a in range(len(p)) for b in range(a + 1, len(p)) if p[a] > p[b])


def sgn(p):
    return -1 if L(p) % 2 else 1


def hadd(A, B, s=None):
    s = {0: 1} if s is None else s
    out = {w: dict(p) for w, p in A.items()}
    for w, p in B.items():
        r = padd(out.get(w, {}), pmul(p, s))
        if r:
            out[w] = r
        else:
            out.pop(w, None)
    return out


def times_s(A, i):
    """A T_{s_i} (s_i exchanges positions i, i+1)."""
    out = {}
    for w, p in A.items():
        ws = list(w); ws[i], ws[i + 1] = ws[i + 1], ws[i]; ws = tuple(ws)
        if w[i] < w[i + 1]:
            out = hadd(out, {ws: p})
        else:
            out = hadd(out, {ws: pmul(p, {1: 1}), w: pmul(p, {1: 1, 0: -1})})
    return out


def reduced_word(w):
    """Indices i_1, .., i_r with w = s_{i_1} ... s_{i_r} (as right multiplications starting from e)."""
    w = list(w); word = []
    while True:
        i = next((k for k in range(len(w) - 1) if w[k] > w[k + 1]), None)
        if i is None:
            break
        w[i], w[i + 1] = w[i + 1], w[i]; word.append(i)
    return word[::-1]


def times_T(A, d):
    for i in reduced_word(d):
        A = times_s(A, i)
    return A


def one(n):
    return {tuple(range(n)): {0: 1}}


def T(w):
    return times_T(one(len(w)), w)


_KL = {}


def K(u):
    """q^{l(u)/2} C'_u = sum_x P_{x,u}(q) T_x."""
    n = len(u)
    if n not in _KL:
        _KL[n] = KazhdanLusztig(n)
    kl = _KL[n]
    out = {}
    for x in itertools.permutations(range(n)):
        p = kl.p(x, u)
        d = {k: int(c) for k, c in enumerate(p) if c}
        if d:
            out[x] = d
    return out


def in_KL_basis(A, n):
    """Coefficients of A in the basis K_u of H_n (triangular elimination from the top)."""
    A = {w: dict(p) for w, p in A.items()}
    out = {}
    while A:
        u = max(A, key=L)
        c = A[u]
        out[u] = c
        A = hadd(A, K(u), {k: -v for k, v in c.items()})
    return out


def show(w):
    return ''.join(str(a + 1) for a in w)


# ---------------------------------------------------------------------------------------------------------------
# Section 3: iota and graded Billey-Braden
# ---------------------------------------------------------------------------------------------------------------

def delta(v, n):
    """delta_v = s_{v-1}...s_1 (0-indexed v): value v at position 0, the rest increasing."""
    return (v,) + tuple(x for x in range(n) if x != v)


def iota(A, v):
    """dict c -> iota(A)_{c,v} in H_{n-1}."""
    n = len(next(iter(A)))
    B = times_T(A, delta(v, n))
    out = {}
    for y, p in B.items():
        c = y[0]
        yp = tuple(a - (a > c) for a in y[1:])
        out.setdefault(c, {})[yp] = p
    return out


def check_gbb(n):
    """Theorem 3.1 for every u, v, c; returns the number of non-zero multiplicities."""
    cnt = 0
    for u in itertools.permutations(range(n)):
        Ku = K(u)
        for v in range(n):
            for c, h in iota(Ku, v).items():
                for up, m in in_KL_basis(h, n - 1).items():
                    assert in_N(m), (u, v, c, up, m)
                    cnt += 1
    return cnt


# ---------------------------------------------------------------------------------------------------------------
# Section 4: the modules N_k and the per-vertex functionals
# ---------------------------------------------------------------------------------------------------------------

def rep(x, n):
    """Minimal coset representative with first values x."""
    return tuple(x) + tuple(a for a in range(n) if a not in x)


def on_N(A, x, k):
    """A b'_x in N_k, as dict {sequence: polynomial} in the basis b'."""
    n = len(next(iter(A)))
    d = rep(x, n)
    B = times_T(A, d)
    out = {}
    for y, p in B.items():
        z = y[:k]
        # T_y (x) 1 = (-1)^{l(y) - l(d_z)} b_z, and b_z = (-1)^{l(d_z)} b'_z; the input carried (-1)^{l(d)}
        s = (-1) ** (L(y) + L(d))
        out[z] = padd(out.get(z, {}), p, s)
    return {z: p for z, p in out.items() if p}


def compose(a, b):
    return tuple(a[b[x]] for x in range(len(b)))


def closure(rho, v, c):
    """(rho', v') of (12) (Lemma 4.6), or None if c is the anchor."""
    m = len(rho); t = rho[c]
    if t == v:
        return None
    psi = list(range(m)); psi[v] = t
    std_v = {x: x - (x > v) for x in range(m) if x != v}
    inv_std_c = [x + (x >= c) for x in range(m - 1)]
    return tuple(std_v[psi[rho[inv_std_c[x]]]] for x in range(m - 1)), std_v[t]


def good_rotations(m, v):
    out = {tuple(range(m))}
    for l in range(0, v):                       # down-rotation of [l, v]: rho(l) = v, rho(x) = x - 1
        r = list(range(m)); r[l] = v
        for x in range(l + 1, v + 1):
            r[x] = x - 1
        out.add(tuple(r))
    for h in range(v + 1, m):                   # up-rotation of [v, h]: rho(h) = v, rho(x) = x + 1
        r = list(range(m)); r[h] = v
        for x in range(v, h):
            r[x] = x + 1
        out.add(tuple(r))
    return sorted(out)


def Phi_closed(b, v, rho, A):
    """Definition 4.1."""
    n = len(rho)
    tot = {}
    anchor = rho.index(v)
    for c in itertools.permutations([x for x in range(n) if x != anchor], b - 1):
        x_in = (v,) + tuple(rho[a] for a in c[:b - 2]) if b >= 2 else ()
        col = on_N(A, x_in, b - 1)
        tot = padd(tot, col.get(tuple(c), {}))
    s = sgn(rho) * (-1) ** (b - 1)
    return {k: s * a for k, a in tot.items()}


@lru_cache(maxsize=None)
def Phi_T(b, v, rho, x):
    """Phi^(b)_{v,rho}(T_x) by the recursion of Lemma 4.2."""
    if b == 1:
        return tuple(sorted({0: sgn(rho) * (-1) ** L(x)}.items()))
    out = {}
    for c, h in iota(T(x), v).items():
        cl = closure(rho, v, c)
        if cl is None:
            continue
        rhop, vp = cl
        for yp, p in h.items():
            out = padd(out, pmul(p, dict(Phi_T(b - 1, vp, rhop, yp))))
    return tuple(sorted(out.items()))


def Phi(b, v, rho, A):
    out = {}
    for x, p in A.items():
        out = padd(out, pmul(p, dict(Phi_T(b, v, rho, x))))
    return out


def F_q1(b, v, sigma):
    """f^(b)_v(sigma) = (-1)^{b-1} sgn(sigma) [cycle through v has length >= b]."""
    k, x = 1, sigma[v]
    while x != v:
        x = sigma[x]; k += 1
    return (-1) ** (b - 1) * sgn(sigma) * (k >= b)


def monotone_path(u):
    """Word (i_1, .., i_r) if u = s_{i_1}...s_{i_r} with consecutive indices in monotone order, else None."""
    w = reduced_word(u)
    if not w or len(set(w)) != len(w):
        return None
    for cand in (sorted(w), sorted(w, reverse=True)):
        if all(abs(cand[i + 1] - cand[i]) == 1 for i in range(len(cand) - 1)):
            if tuple(T_word(cand, len(u))) == tuple(u):
                return cand
    return None


def T_word(word, n):
    w = list(range(n))
    for i in word:
        w[i], w[i + 1] = w[i + 1], w[i]
    return w


def check_bottom(n):
    """Lemma 4.5: matrix of K_u on N_1 in the basis b_c (not b'_c)."""
    paths = 0
    for u in itertools.permutations(range(n)):
        if L(u) == 0:
            continue
        Ku = K(u)
        M = {}
        for v in range(n):
            col = on_N(Ku, (v,), 1)
            for (c,), p in col.items():
                M[(c, v)] = {k: a * (-1) ** (c + v) for k, a in p.items()}     # back to the basis b
        word = monotone_path(u)
        if word is None:
            assert not M, (u, M)
            continue
        paths += 1
        r = len(word)
        kappa = sum(1 for k in range(r - 1) if word[k + 1] == word[k] + 1)       # phi_i(w_{i+1}) = q
        pred = {}
        for c in (word[0], word[0] + 1):
            for v, e in ((word[-1], 0), (word[-1] + 1, 1)):                     # phi_i(b_i) = 1, phi_i(b_{i+1}) = q
                pred[(c, v)] = {kappa + e: 1}
        assert M == pred, (u, M, pred)
    return paths


# ---------------------------------------------------------------------------------------------------------------
# Section 5: the operators C_k and the traces theta_k
# ---------------------------------------------------------------------------------------------------------------

def theta(k, A):
    """tr_{N_k}(A C_k), C_k b'_{(x_1..x_k)} = b'_{(x_k, x_1, .., x_{k-1})}."""
    n = len(next(iter(A)))
    tot = {}
    for x in itertools.permutations(range(n), k):
        y = (x[-1],) + x[:-1]
        tot = padd(tot, on_N(A, y, k).get(x, {}))
    return tot


def trace_R(k, A):
    """tr_{N_k}(A R_k), R_k b'_x = sum_{y not in x} b'_{(y, x_1, .., x_{k-1})}."""
    n = len(next(iter(A)))
    tot = {}
    for x in itertools.permutations(range(n), k):
        for y in range(n):
            if y not in x:
                tot = padd(tot, on_N(A, (y,) + x[:-1], k).get(x, {}))
    return tot


def coeff_pk_e(lam, k):
    """Coefficient of m_lam in p_k e_{n-k} = <p_k e_{n-k}, h_lam>."""
    return sum(1 for i, a in enumerate(lam) if a in (k, k + 1) and all(b == 1 for j, b in enumerate(lam) if j != i))


class Traces:
    """phi^lambda_q(T_x) for all x in S_n and lambda |- n, from Geck-Pfeiffer class polynomials."""

    def __init__(self, n):
        Kx = ExtremalKL(n)
        Tr = hecke_traces(Kx)
        self.parts = [tuple(int(a) for a in q if a > 0) for q in Kx.tables.parts]
        perms = [tuple(int(a) for a in q) for q in Kx.tables.perms]
        mn = min(perms[0])
        self.val = {}
        for pi, w in enumerate(perms):
            x = tuple(t - mn for t in w)
            for li, lam in enumerate(self.parts):
                self.val[(x, lam)] = {k: int(c) for k, c in enumerate(Tr[pi, li]) if c}

    def phi(self, lam, A):
        out = {}
        for x, p in A.items():
            out = padd(out, pmul(p, self.val[(x, lam)]))
        return out


# ---------------------------------------------------------------------------------------------------------------
# Section 3, Levi form: (K_u)_{d'd} in H_k (x) H_{n-k}  (Theorem 3.2, Corollary 3.3)
# ---------------------------------------------------------------------------------------------------------------

def std(seq):
    srt = sorted(seq)
    return tuple(srt.index(a) for a in seq)


def coset_reps(n, k):
    """D: minimal representatives d of the left cosets of S_k x S_{n-k}, increasing on [k] and on its complement."""
    for J in itertools.combinations(range(n), k):
        yield J + tuple(x for x in range(n) if x not in J)


def levi_blocks(A, k):
    """h -> {d': h_{d'}} where h = sum_{d'} T_{d'} h_{d'}, h_{d'} a dict (y'', y') -> polynomial."""
    out = {}
    for y, p in A.items():
        dp = tuple(sorted(y[:k])) + tuple(sorted(y[k:]))
        out.setdefault(dp, {})[(std(y[:k]), std(y[k:]))] = p
    return out


def in_KL_basis_levi(B, k, m):
    """Coefficients of an element of H_k (x) H_m in the basis K_{u''} (x) K_{u'}."""
    by = {}
    for (a, b), p in B.items():
        by.setdefault(b, {})[a] = p
    half = {}
    for b, Aa in by.items():
        for u2, c in in_KL_basis(Aa, k).items():
            half.setdefault(u2, {})[b] = c
    out = {}
    for u2, Ab in half.items():
        for u1, c in in_KL_basis(Ab, m).items():
            if c:
                out[(u2, u1)] = c
    return out


def levi_multiplicities(u, k):
    """{(d, d'): {(u'', u'): m^{(d,d')}_{u'',u',u}}} for every d, d' in D."""
    n = len(u)
    Ku = K(u)
    out = {}
    for d in coset_reps(n, k):
        for dp, B in levi_blocks(times_T(Ku, d), k).items():
            out[(d, dp)] = in_KL_basis_levi(B, k, n - k)
    return out


def monomial_product(mu, nu, n):
    """{kappa: coefficient of m_kappa in m_mu m_nu}, for |mu| + |nu| = n."""
    pad = lambda lam: tuple(lam) + (0,) * (n - len(lam))
    out = {}
    A = set(itertools.permutations(pad(mu))); Bs = set(itertools.permutations(pad(nu)))
    for a in A:
        for b in Bs:
            c = tuple(x + y for x, y in zip(a, b))
            if all(c[i] >= c[i + 1] for i in range(n - 1)):
                kap = tuple(x for x in c if x)
                out[kap] = out.get(kap, 0) + 1
    return out


# ---------------------------------------------------------------------------------------------------------------
# Section 6, consequences: graded semiring, hook chain, Murnaghan-Nakayama (Corollaries 6.3-6.5)
# ---------------------------------------------------------------------------------------------------------------

def partitions(n, mx=None):
    mx = n if mx is None else mx
    if n == 0:
        yield ()
        return
    for a in range(min(n, mx), 0, -1):
        for rest in partitions(n - a, a):
            yield (a,) + rest


def schur_in_m(mu):
    """s_mu = sum_lam K_{mu,lam} m_lam (Kostka numbers from monimm.ordering)."""
    return {lam: kostka(mu, lam) for lam in partitions(sum(mu)) if kostka(mu, lam)}


def m_times(A, B, n):
    """Product of two symmetric functions given in the monomial basis, of total degree n."""
    out = {}
    for mu, a in A.items():
        for nu, b in B.items():
            for kap, c in monomial_product(mu, nu, n).items():
                out[kap] = out.get(kap, 0) + a * b * c
    return out


def border_strips(mu, k):
    """[(lam, height)] for the lam with lam/mu a border strip of k boxes; height = rows - 1."""
    n = sum(mu) + k
    out = []
    for lam in partitions(n):
        m = tuple(mu) + (0,) * (len(lam) - len(mu))
        if len(m) > len(lam) or any(lam[i] < m[i] for i in range(len(lam))):
            continue
        rows = [i for i in range(len(lam)) if lam[i] > m[i]]
        if rows != list(range(rows[0], rows[-1] + 1)):
            continue
        # consecutive rows of the strip overlap in exactly one column: no 2 x 2 square, and connected
        if all(lam[i + 1] == m[i] + 1 for i in rows[:-1]):
            out.append((lam, len(rows) - 1))
    return out


def check_consequences(n):
    """Corollaries 6.3-6.5 at every K_u, u in S_n.  Returns the numbers of traces tested."""
    Tr = Traces(n)
    parts = list(partitions(n))
    perms = list(itertools.permutations(range(n)))
    val = {u: {lam: Tr.phi(lam, K(u)) for lam in parts} for u in perms}

    def ev(A, u):                       # the trace with characteristic A (monomial basis) at K_u
        out = {}
        for lam, c in A.items():
            out = padd(out, val[u][lam], c)
        return out

    def symmetric(p, u):
        return all(p.get(k, 0) == p.get(L(u) - k, 0) for k in range(L(u) + 1)) and (not p or max(p) <= L(u))

    hookp = lambda a, m: tuple([a] + [1] * (m - a))
    chi = {mu: schur_in_m(mu) for mu in parts}
    cnt = [0, 0, 0]
    # Corollary 6.3 on the generators of degree two: s_mu m_hook
    for k in range(1, n):
        for mu in partitions(k):
            for a in range(1, n - k + 1):
                A = m_times(schur_in_m(mu), {hookp(a, n - k): 1}, n)
                for u in perms:
                    p = ev(A, u)
                    assert in_N(p) and symmetric(p, u), (n, mu, a, u, p)
                cnt[0] += 1
    # Corollary 6.4: the hook chain, and the identity ch D_k = sum_j h_j m_(k-j,1^(n-k))
    for k in range(2, n + 1):
        D = padd(chi[hookp(k, n)], {}, 1)
        D = {lam: (k - 1) * c for lam, c in D.items()}
        D = padd(D, chi[hookp(k - 1, n)], -(n - k + 1))
        rhs = {}
        for j in range(0, k - 1):
            hj = {nu: 1 for nu in partitions(j)}
            rhs = padd(rhs, m_times(hj, {hookp(k - j, n - j): 1}, n))
        assert D == rhs, (n, k, D, rhs)
        for u in perms:
            assert in_N(ev(D, u)), (n, k, u)
        cnt[1] += 1
    # Corollary 6.5: Murnaghan-Nakayama
    for k in range(1, n + 1):
        for mu in partitions(n - k):
            A = {}
            for lam, ht in border_strips(mu, k):
                A = padd(A, chi[lam], (-1) ** ht)
            assert A == m_times(schur_in_m(mu), {(k,): 1}, n), (n, mu, k)
            for u in perms:
                assert in_N(ev(A, u)), (n, mu, k, u)
            cnt[2] += 1
    return cnt, ev, chi


# ---------------------------------------------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------
# Section 7: unimodality.  The sets G_{R,m}, the elements b_c and w_c, and the examples
# ---------------------------------------------------------------------------------------------------------------

def lis_len(u):
    best = []
    for i, a in enumerate(u):
        best.append(1 + max([best[j] for j in range(i) if u[j] < a], default=0))
    return max(best, default=0)


def in_G(c, R):
    """Definition 7.3 (0-indexed word c): the values >= R occur in increasing order, every cycle meets [R]."""
    m = len(c)
    big = [a for a in c if a >= R]
    if big != sorted(big):
        return False
    seen = set()
    for r in range(R):
        x = r
        while x not in seen:
            seen.add(x); x = c[x]
    return len(seen) == m


def chain_data(c, R):
    """(sigma, k) of Definition 7.3 and the list of beads of each chain."""
    sigma, beads = [], []
    for r in range(R):
        x, ch = c[r], []
        while x >= R:
            ch.append(x); x = c[x]
        sigma.append(x); beads.append(ch)
    return tuple(sigma), beads


def from_numbering(sigma, labels, m):
    """The permutation whose chain of the root r runs through labels[r] and ends at sigma[r]."""
    c = [None] * m
    for r, ch in enumerate(labels):
        path = [r] + list(ch)
        for x, y in zip(path, path[1:]):
            c[x] = y
        c[path[-1]] = sigma[r]
    return tuple(c)


def layer_element(sigma, k):
    R = len(sigma); m = R + sum(k); labels = [[] for _ in range(R)]; nxt = R
    for t in range(max(k, default=0)):
        for r in range(R):
            if k[r] > t:
                labels[r].append(nxt); nxt += 1
    return from_numbering(sigma, labels, m)


def block_elements(sigma, k):
    """b_c and w_c of Section 7.6, and the steps of Lemma 7.18 (each step is checked to be as in Lemma 7.17)."""
    R = len(sigma); m = R + sum(k); labels = [[] for _ in range(R)]; nxt = R; blocks = []
    for r in sorted((r for r in range(R) if k[r]), key=lambda r: (k[r], r)):
        labels[r] = list(range(nxt, nxt + k[r])); blocks.append((r, nxt, nxt + k[r] - 1)); nxt += k[r]
    b = from_numbering(sigma, labels, m)
    w = list(b)
    for r in range(R):
        if k[r]:
            a, e = labels[r][0], labels[r][-1]
            w[r] = e
            for j in range(a, e):
                w[j] = a + e - 1 - j
            w[e] = sigma[r]
    w = tuple(w)
    # replay the proof of Lemma 7.18: exchange the values i, i+1 (i >= R, 0-indexed) when i stands to the left of
    # i + 1 and the positions i, i + 1 carry a descent
    cur = list(b)

    def exchange(i):
        pi, pj = cur.index(i), cur.index(i + 1)
        assert i >= R and pi < pj and cur[i] > cur[i + 1], (sigma, k, cur, i)
        cur[pi], cur[pj] = i + 1, i

    def treat(a, e):                     # block [a, e]; its root is the position that carries the value a
        if a == e:
            return
        treat(a + 1, e)
        for i in range(a, e):
            exchange(i)
    for r, a, e in blocks:
        treat(a, e)
    assert tuple(cur) == w, (sigma, k, cur, w)
    return b, w


def compositions(total, parts):
    if parts == 1:
        yield (total,); return
    for a in range(total + 1):
        for rest in compositions(total - a, parts - 1):
            yield (a,) + rest


def sym_unimodal(p, twice_centre):
    """p (dict degree -> coefficient) is in N[q], symmetric about q^(twice_centre / 2) and unimodal."""
    if not p:
        return True
    if any(c < 0 for c in p.values()) or any(p.get(j, 0) != p.get(twice_centre - j, 0) for j in list(p)):
        return False
    return all(p.get(j, 0) <= p.get(j + 1, 0) for j in range(0, twice_centre // 2) if 2 * (j + 1) <= twice_centre)


def check_unimodal_section(nmax):
    from math import comb, factorial
    P = lambda s: tuple(int(a) - 1 for a in s)
    # Definition 7.3 and Lemma 7.4(1), by brute force over S_m
    for m in range(1, 7):
        for R in range(0, m + 1):
            G = [c for c in itertools.permutations(range(m)) if in_G(c, R)]
            assert len(G) == (factorial(R) * comb(m - 1, R - 1) if R else 0), (R, m, len(G))
            for c in itertools.permutations(range(m)):
                big = [a for a in c if a >= R]
                if big == sorted(big):
                    assert in_G(c, R) == all(c.index(i) < i for i in range(R, m)), (c, R)
            for c in G:
                sigma, beads = chain_data(c, R)
                assert layer_element(sigma, tuple(len(ch) for ch in beads)) == c, (c, R)
    assert [show(c) for c in itertools.permutations(range(3)) if in_G(c, 2)] == ['132', '231', '312', '321']
    assert [show(c) for c in itertools.permutations(range(2)) if in_G(c, 1)] == ['21']
    assert all([c for c in itertools.permutations(range(m)) if in_G(c, 1)] == [tuple(range(1, m)) + (0,)] for m in range(1, 7))
    print('  Definition 7.3, Lemma 7.4(1): G_{R,m} has R! binom(m-1,R-1) elements, numbered by layers, m <= 6')
    # 7 <= m <= 10, R <= 5: generate the words with the first property of Definition 7.3 directly (choose the positions
    # of the letters < R and their order; the letters >= R fill the other positions increasingly), test Lemma 7.4(1)
    # on each, and count G_{R,m} among them (G_{R,m} is contained in this set by definition).
    ncheck = 0
    for m in range(7, 11):
        for R in range(1, 6):
            size = 0
            for pos in itertools.combinations(range(m), R):
                for small in itertools.permutations(range(R)):
                    c, it_big, it_small = [], iter(range(R, m)), iter(small)
                    for x in range(m):
                        c.append(next(it_small) if x in pos else next(it_big))
                    c = tuple(c)
                    g = in_G(c, R)
                    assert g == all(c.index(i) < i for i in range(R, m)), (c, R)
                    if g:
                        size += 1
                        sigma, beads = chain_data(c, R)
                        assert layer_element(sigma, tuple(len(ch) for ch in beads)) == c, (c, R)
                    ncheck += 1
            assert size == factorial(R) * comb(m - 1, R - 1), (R, m, size)
    print(f'  Lemma 7.4(1) and the count of G_(R,m) on {ncheck} words with the first property, 7 <= m <= 10, R <= 5')
    # Lemmas 7.16 and 7.18
    cnt = 0
    for R in range(1, 6):
        for m in range(R, 11):
            for sigma in itertools.permutations(range(R)):
                for k in compositions(m - R, R):
                    c = layer_element(sigma, k)
                    assert in_G(c, R)
                    b, w = block_elements(sigma, k)
                    sb, bb = chain_data(b, R)
                    assert (sb, tuple(len(x) for x in bb)) == (sigma, k) and L(b) == L(c), (sigma, k, b, c)
                    assert lis_len(w) <= R, (sigma, k, w)
                    cnt += 1
    assert cnt == 36100, cnt                 # the number printed in Remark 7.22
    print(f'  Lemmas 7.16, 7.18: l(b_c) = l(c), the steps from b_c to w_c, lis(w_c) <= R for {cnt} elements c, R <= 5, m <= 10')
    # Figure 1
    c = layer_element((1, 0), (2, 1)); b, w = block_elements((1, 0), (2, 1))
    assert (show(c), show(b), show(w)) == ('34512', '43152', '53142') and lis_len(w) == 2
    print('  Figure 1: c = 34512, b_c = 43152, w_c = 53142')
    # the worked example with R = 3 after Proposition 7.15
    L1 = lambda u: sum(1 for i in range(len(u)) for j in range(i) if u[j] > u[i])
    c = layer_element((1, 2, 0), (2, 1, 2)); b, w = block_elements((1, 2, 0), (2, 1, 2))
    assert (show(c), show(b), show(w)) == ('45673821', '54736281', '64835271')
    assert (L1(c), L1(b), L1(w)) == (17, 17, 19) and (lis_len(c), lis_len(w)) == (5, 3)
    step = list(b); i, j = step.index(4), step.index(5); step[i], step[j] = 5, 4      # exchange the values 5 and 6
    assert show(step) == '64735281'
    print('  Example with R = 3: c = 45673821, b_c = 54736281, w_c = 64835271, lengths 17, 17, 19, lis(w_c) = 3')
    # Haiman's theorem as used in Proposition 7.19: s_mu occurs in Ch_w only if mu has at most lis(w) parts
    for n in range(2, min(nmax, 5) + 1):
        TR = Traces(n)
        for u in itertools.permutations(range(n)):
            Ku = K(u)
            mono = {lam: TR.phi(lam, Ku) for lam in TR.parts}
            for mu in TR.parts:
                chi = {}
                for lam in TR.parts:
                    kk = kostka(mu, lam)
                    if kk:
                        chi = padd(chi, pmul({0: kk}, mono[lam]))
                chi = {e: v for e, v in chi.items() if v}
                assert in_N(chi), (u, mu)
                if chi:
                    assert len(mu) <= lis_len(u), (u, mu)
    print(f'  Lemma 2.3 (as used in Proposition 7.19): the Schur functions in Ch_w have at most lis(w) parts, n <= {min(nmax, 5)}')
    # Example 7.A: n = 3, a = 2; one term beta_c * 1 for each w
    T3 = Traces(3)
    terms3 = {'123': {}, '132': {0: 1, 1: 1}, '213': {0: 1, 1: 1}, '231': {1: 1}, '312': {1: 1}, '321': {}}
    for ws, val in terms3.items():
        got = {e: v for e, v in T3.phi((2, 1), K(P(ws))).items() if v}
        assert got == val and sym_unimodal(val, L(P(ws))), (ws, got)
    print('  Example 7.A: the hook formula at n = 3, a = 2')
    # Example 7.B: n = 4, a = 3.  The factors are computed by hook_formula_check.py (Remark 7.22); here: centres and sums
    T4 = Traces(4)
    table = {'3214': [('231', {0: 1, 1: 1, 2: 1}, {0: 1, 1: 1})],
             '3412': [('3412', {2: 1}, {0: 1}), ('1342', {0: 1, 1: 1, 2: 1}, {1: 1})],
             '4231': [('231', {0: 1, 1: 1, 2: 1}, {1: 1, 2: 1}), ('3241', {2: 1}, {0: 1, 1: 1})]}
    values = {'3214': {0: 1, 1: 2, 2: 2, 3: 1}, '3412': {1: 1, 2: 2, 3: 1}, '4231': {1: 1, 2: 3, 3: 3, 4: 1}}
    for ws, rows in table.items():
        w = P(ws); tot = {}
        for cs, beta, sg in rows:
            c = P(cs); k = 0 if len(c) == 3 else 1
            assert in_G(c, k + 1) and len(c) == 3 + k
            assert sym_unimodal(beta, L(c)) and sym_unimodal(sg, L(w) - L(c)), (ws, cs)
            tot = padd(tot, pmul(beta, sg))
        got = {e: v for e, v in T4.phi((3, 1), K(w)).items() if v}
        assert tot == got == values[ws] and sym_unimodal(tot, L(w)), (ws, tot, got)
    print('  Example 7.B: the terms have the stated centres and add up to phi^(3,1)_q(K_w), w = 3214, 3412, 4231')
    # Theorem 1.2: unimodality of every hook value, n <= nmax (independent of Section 7)
    for n in range(1, min(nmax, 6) + 1):
        TR = Traces(n)
        for u in itertools.permutations(range(n)):
            Ku = K(u)
            for a in range(1, n + 1):
                val = {e: v for e, v in TR.phi((a,) + (1,) * (n - a), Ku).items() if v}
                assert sym_unimodal(val, L(u)), (u, a, val)
    print(f'  Theorem 1.2: every hook value is in N[q], symmetric and unimodal about q^(l(w)/2), n <= {min(nmax, 6)}')


def check_section8(nmax):
    """Section 8: Lemma 8.4 (every vertex), Lemma 8.5 and Theorem 8.1 on the whole T basis, Theorem 8.1(1) against the
    multiplicities M_{c_a}(w) computed through the chain (hook_chain/pieces_char_k.py 1 n), with Corollaries 8.2 and 8.8,
    and the formula of Remark 8.10 against the multiplicities of depth two (pieces_char_k.py 2 n)."""
    import pickle, subprocess, tempfile
    def inv_elt(A):
        out = {}
        for w, p_ in A.items():
            wi = [0] * len(w)
            for i, x in enumerate(w):
                wi[x] = i
            out[tuple(wi)] = p_
        return out
    left_s = lambda i, A: inv_elt(times_s(inv_elt(A), i))
    ph = lambda a, v, A: Phi(a, v, tuple(range(len(next(iter(A))))), A)
    conj0 = lambda x: tuple(len(x) - 1 - x[len(x) - 1 - i] for i in range(len(x)))
    def symuni(p_, c2):
        if not p_:
            return True
        lo, hi = min(p_), max(p_)
        c = [p_.get(k, 0) for k in range(lo, hi + 1)]
        return lo + hi == c2 and c == c[::-1] and all(c[i] <= c[i + 1] for i in range((len(c) - 1) // 2))
    here = os.path.dirname(os.path.abspath(__file__))
    for n in range(2, min(nmax, 5) + 1):
        perms = list(itertools.permutations(range(n)))
        for a in range(1, n + 1):
            for x in perms:
                Tx = T(x)
                for i in range(n - 1):
                    l, r = left_s(i, Tx), times_s(Tx, i)
                    for v in range(n):           # every vertex: T_s with s = s_i, v not in {i, i+1}
                        if v not in (i, i + 1):
                            assert ph(a, v, l) == ph(a, v, r), ('Lemma 8.4', n, a, x, i, v)
                assert ph(a, n - 1, Tx) == pmul({a - 1: 1}, ph(a, 0, T(conj0(x)))), ('Theorem 8.1(2)', n, a, x)
        for m in range(1, n + 1):
            c = tuple(list(range(1, m)) + [0])
            for d in itertools.permutations(range(n - m)):
                x1 = c + tuple(m + y for y in d)
                for a in range(1, n + 1):
                    want = {0: (-1) ** (m - a) * sgn(d)} if m >= a else {}
                    assert ph(a, 0, T(x1)) == want, ('Lemma 8.5, v = 1', x1, a)
                    assert ph(a, n - 1, T(conj0(x1))) == pmul({a - 1: 1}, want), ('Lemma 8.5, v = n', x1, a)
        msg = f'  n = {n}: Lemma 8.4 (every vertex), Lemma 8.5 and Theorem 8.1(2) on every T_x'
        if n >= 3:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, 'p1.pkl')
                subprocess.run([sys.executable, 'pieces_char_k.py', '1', str(n), out], cwd=os.path.join(here, 'hook_chain'),
                               check=True, stdout=subprocess.DEVNULL)
                H = pickle.load(open(out, 'rb'))['h']
            def sign_mult(w, a):
                word = ''.join(str(x + 1) for x in w)
                key = next((k for k in H[word] if int(k.split(':')[0]) == a), None)
                res = {}
                for deg, cf in (H[word][key].items() if key else []):
                    cc = int(cf.get(tuple([1] * (n - a)), '0'))
                    if cc:
                        res[deg] = cc
                return res
            for w in perms:
                Kw = K(w)
                for a in range(1, n + 1):
                    f1, fn = ph(a, 0, Kw), ph(a, n - 1, Kw)
                    assert f1 == sign_mult(w, a), ('Theorem 8.1(1)', w, a, f1)
                    assert fn == pmul({a - 1: 1}, sign_mult(conj0(w), a)), ('Theorem 8.1(2) at K_w', w, a)
                    assert symuni(f1, L(w) - a + 1) and symuni(fn, L(w) + a - 1), ('Corollary 8.2', w, a)
            msg += '; Theorem 8.1(1) and Corollary 8.2 at every K_w against the multiplicities M_{c_a}(w)'
            # Corollary 8.8: phi - [a]_q Phi_1 and phi - [a]_{1/q} Phi_n are in N[q], symmetric unimodal about l(w)/2
            ident = tuple(range(n))
            for w in perms:
                Kw = K(w)
                for a in range(2, n + 1):
                    vals = [ph(a, v, Kw) for v in range(n)]
                    tot = {}
                    for f in vals:
                        tot = padd(tot, f)
                    qa = {k: 1 for k in range(a)}
                    d1 = padd(tot, pmul(qa, vals[0]), -1)
                    dn = padd(tot, pmul({k - (a - 1): 1 for k in range(a)}, vals[n - 1]), -1)
                    for dd in (d1, dn):
                        dd = {k: c for k, c in dd.items() if c}
                        assert all(c > 0 for c in dd.values()) and symuni(dd, L(w)), ('Corollary 8.8', w, a, dd)
            # Remark 8.10: Phi^(2)_2 through the multiplicities of the direct image to the flags (F_1 < F_2)
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, 'p2.pkl')
                subprocess.run([sys.executable, 'pieces_char_k.py', '2', str(n), out], cwd=os.path.join(here, 'hook_chain'),
                               check=True, stdout=subprocess.DEVNULL)
                H2 = pickle.load(open(out, 'rb'))['h']
            def sign2(w, key, j, shift):
                res = {}
                for deg, cf in H2[''.join(str(x + 1) for x in w)].get(key, {}).items():
                    cc = int(cf.get(tuple([1] * j), '0'))
                    if cc:
                        res[deg + shift] = cc
                return res
            for w in perms:
                rhs = sign2(w, '2:21', n - 2, 1)
                for key, sh_ in (('3:132', 0), ('3:231', 1), ('3:312', 1)):
                    rhs = padd(rhs, sign2(w, key, n - 3, sh_))
                assert ph(2, 1, K(w)) == {k: c for k, c in rhs.items() if c}, ('Remark 8.10', w)
            msg += '; Corollary 8.8; the formula of Remark 8.10 for Phi^(2)_2'
        print(msg)
    P_ = lambda s_: tuple(int(a) - 1 for a in s_)
    assert ph(2, 0, K(P_('213'))) == {0: 1} and ph(2, 2, K(P_('132'))) == {1: 1}
    print('  after Corollary 8.2: Phi^(2)_1(K_213) = 1, Phi^(2)_3(K_132) = q')


def _interior_data(n, v, here):
    """{w: {support 'm:c': {degree: <M_c(w), e_{n-m}>}}} at depth R = v (c in G_{v,m}), from pieces_char_k.py v n.
    <M, e_k> is the coefficient of h_{(1^k)} in the h-expansion of M."""
    import pickle, subprocess, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'p.pkl')
        subprocess.run([sys.executable, 'pieces_char_k.py', str(v), str(n), out], cwd=os.path.join(here, 'hook_chain'),
                       check=True, stdout=subprocess.DEVNULL)
        H = pickle.load(open(out, 'rb'))['h']
    res = {}
    for w in itertools.permutations(range(n)):
        d = res[w] = {}
        for key, byd in H[''.join(str(x + 1) for x in w)].items():
            m = int(key.split(':')[0])
            for deg, cf in byd.items():
                cc = int(cf.get(tuple([1] * (n - m)), '0'))
                if cc:
                    d.setdefault(key, {})[deg] = cc
    return res


def _interior_system(v, a, data, nmax, smax=13):
    """The linear system of Remark 8.10 for one (v, a): unknowns = coefficient of q^s, 0 <= s < smax, of alpha^(a)_{v,c}
    for each support c ('m:c') that occurs; one equation for each n = max(v + 1, a), .., nmax, each w in S_n and each
    degree.  Returns (feats, eqs): feats = {(support, s): column}, eqs = list of ({column: integer}, right side)."""
    feats, eqs = {}, []
    for n in range(max(v + 1, a), nmax + 1):
        e = tuple(range(n))
        for w, d in data[n].items():
            tgt = Phi(a, v - 1, e, K(w))
            eq = {}
            for key, byd in d.items():
                for deg, cc in byd.items():
                    for s_ in range(smax):
                        j = feats.setdefault((key, s_), len(feats))
                        eq.setdefault(deg + s_, {})[j] = eq.get(deg + s_, {}).get(j, 0) + cc
            for dg in set(eq) | set(tgt):
                eqs.append((eq.get(dg, {}), tgt.get(dg, 0)))
    return feats, eqs


def _rank_mod_p(eqs, ncols, p=2147483629):
    """Rank of the coefficient matrix modulo the prime p (exact integer arithmetic in int64; p < 2^31, so products fit).
    The rank over Q is at least the rank modulo p, so rank mod p = ncols proves that the solution is unique."""
    import numpy as np
    A = np.zeros((len(eqs), ncols), dtype=np.int64)
    for i, (e_, _) in enumerate(eqs):
        for j, cc in e_.items():
            A[i, j] = cc % p
    A = A[np.any(A != 0, axis=1)]
    rank = 0
    for col in range(ncols):
        nzr = np.nonzero(A[rank:, col])[0]
        if len(nzr) == 0:
            continue
        piv = rank + nzr[0]
        if piv != rank:
            A[[rank, piv]] = A[[piv, rank]]
        A[rank] = A[rank] * pow(int(A[rank, col]), p - 2, p) % p
        below = np.nonzero(A[rank + 1:, col])[0] + rank + 1
        if len(below):
            A[below] = (A[below] - A[below, col][:, None] * A[rank][None, :]) % p
        rank += 1
        if rank == len(A):
            break
    return rank


def find_interior(path, nmax=5):
    """Find the coefficients alpha^(a)_{v,c}(q) of Remark 8.10, one system for each (v, a) with the equations of all
    n = v + 1, .., nmax together, so that the coefficients do not depend on n.  A linear programme (non-negative
    solution of least sum) gives a candidate, which is rounded and verified exactly; nothing is written unless every
    case verifies.  (By check_interior the solution is in fact unique.)"""
    import json
    import numpy as np
    from scipy.optimize import linprog
    here = os.path.dirname(os.path.abspath(__file__))
    table = {}
    for v in range(2, nmax):
        data = {n: _interior_data(n, v, here) for n in range(v + 1, nmax + 1)}
        for a in range(1, nmax + 1):
            feats, eqs = _interior_system(v, a, data, nmax)
            A = np.zeros((len(eqs), len(feats))); y = np.zeros(len(eqs))
            for i, (e_, r_) in enumerate(eqs):
                y[i] = r_
                for j, cc in e_.items():
                    A[i, j] = cc
            r = linprog(np.ones(len(feats)), A_eq=A, b_eq=y, bounds=(0, None), method='highs')
            assert r.status == 0, ('no non-negative solution', v, a)
            x = [int(round(t)) for t in r.x]
            sol = {}
            for (key, s_), j in feats.items():
                if x[j]:
                    sol.setdefault(key, {})[str(s_)] = x[j]
            for e_, r_ in eqs:                                   # exact verification of the rounded solution
                assert sum(cc * x[j] for j, cc in e_.items()) == r_, ('rounded solution fails', v, a)
            table.setdefault(str(v), {})[str(a)] = {k: sol[k] for k in sorted(sol)}
            print(f'  v = {v}, a = {a}: {len(sol)} supports with a non-zero coefficient')
    json.dump(table, open(path, 'w'), indent=0, sort_keys=True)
    print('written', path)


def check_interior(nmax):
    """Remark 8.10: the identity of the module docstring for every 1 < v < n <= 5, 1 <= a <= n and w in S_n, exactly,
    with the stored coefficients; they are non-negative and vanish unless m >= a; and they are the only solution of
    the linear system (coefficients of q^s, s < 13; full column rank modulo a prime).  Prints the case a = v = 2."""
    import json
    here = os.path.dirname(os.path.abspath(__file__))
    table = json.load(open(os.path.join(here, 'interior_vertex_coefficients.json')))
    for v_, ta in table.items():
        for a_, sol in ta.items():
            for key, pol in sol.items():
                assert all(c > 0 for c in pol.values()) and int(key.split(':')[0]) >= int(a_), (v_, a_, key)
        assert ta['1'] == {f"{v_}:{''.join(str(i + 1) for i in range(int(v_)))}": {'0': 1}}, (v_, ta['1'])
    assert table['2']['2'] == {'2:21': {'1': 1}, '3:132': {'0': 1}, '3:231': {'1': 1}, '3:312': {'1': 1}}
    assert table['3']['4']['5:34251'] == {'3': 2, '4': 1}            # a coefficient that is not palindromic
    top = min(nmax, 5)
    cases = {n: 0 for n in range(3, top + 1)}
    for v in range(2, top):
        data = {n: _interior_data(n, v, here) for n in range(v + 1, top + 1)}
        for a in range(1, top + 1):
            sol = table[str(v)][str(a)]
            feats, eqs = _interior_system(v, a, data, top)
            x = {j: sol.get(key, {}).get(str(s_), 0) for (key, s_), j in feats.items()}
            assert set(sol) <= {key for key, _ in feats}, (v, a)
            for e_, r_ in eqs:
                assert sum(cc * x[j] for j, cc in e_.items()) == r_, ('Remark 8.10', v, a)
            if top == 5:
                assert _rank_mod_p(eqs, len(feats)) == len(feats), ('Remark 8.10, uniqueness', v, a)
            for n in range(max(v + 1, a), top + 1):
                cases[n] += len(data[n])
    for n in range(3, top + 1):
        print(f'  n = {n}: Remark 8.10 at every interior vertex: Phi^(a)_v(K_w) = sum_c alpha^(a)_(v,c) <M_c(w), e_(n-m)> '
              f'in {cases[n]} cases (v, a, w)')
    cnt = {v_: sum(len(sol) for sol in ta.values()) for v_, ta in table.items()}
    assert cnt == {'2': 32, '3': 105, '4': 204}, cnt
    print(f'  Remark 8.10: non-zero coefficients alpha^(a)_(v,c) by v: {cnt}, all in N[q], zero unless m >= a'
          + ('; the linear system has a unique solution for every (v, a)' if top == 5 else ''))


def check_onerow(nmax):
    """Proposition 8.11 (one row, a = n) on the whole T basis, n <= min(nmax, 5): part (1),
    Phi^(n)_{v+1}(T_{s_v} h) = q Phi^(n)_v(h T_{s_v}); part (2), Phi^(n)_v = q^(v-1) Phi^(n)_1 and
    [n]_q Phi^(n)_1 = phi^(n)_q (against the class polynomials).  Example 8.A: Phi^(n)_v(K_{w_0}) = q^(v-1) [n-1]_q!
    for n <= nmax, and the values at 34152 and after Corollary 8.8."""
    P = lambda s: tuple(int(a) - 1 for a in s)

    def inverse(x):
        r = [0] * len(x)
        for i, a in enumerate(x):
            r[a] = i
        return tuple(r)

    star = lambda A: {inverse(x): p for x, p in A.items()}          # the anti-involution T_x -> T_{x^-1}

    def qfact(r):
        p = {0: 1}
        for j in range(1, r + 1):
            p = pmul(p, {k: 1 for k in range(j)})
        return p

    for n in range(2, min(nmax, 5) + 1):
        e = tuple(range(n)); Tr = Traces(n); cnt = 0
        for x in itertools.permutations(range(n)):
            A = T(x)
            vals = [dict(Phi(n, v, e, A)) for v in range(n)]
            assert pmul({k: 1 for k in range(n)}, vals[0]) == Tr.val[(x, (n,))], ('Proposition 8.11(2)', x)
            assert all(vals[v] == pmul({v: 1}, vals[0]) for v in range(n)), ('Proposition 8.11(2)', x)
            for v in range(n - 1):
                s = list(range(n)); s[v], s[v + 1] = s[v + 1], s[v]; s = tuple(s)
                left = star(times_T(star(A), s))                     # T_{s_v} T_x
                right = times_T(A, s)                                # T_x T_{s_v}
                assert dict(Phi(n, v + 1, e, left)) == pmul({1: 1}, dict(Phi(n, v, e, right))), \
                    ('Proposition 8.11(1)', x, v)
                cnt += 1
        # the proof of part (2): phi^(n)_q vanishes at the base elements c_m (+) d with m < n, and is [n]_q at c_n
        for m in range(1, n + 1):
            cm = tuple(range(1, m)) + (0,)
            for d in itertools.permutations(range(n - m)):
                x = cm + tuple(m + a for a in d)
                assert Tr.val[(x, (n,))] == ({k: 1 for k in range(n)} if m == n else {}), ('proof of 8.11(2)', x)
        print(f'  n = {n}: Proposition 8.11 on every T_x: part (1) in {cnt} cases, part (2) at every vertex; '
              f'phi^(n)_q(T_(c_m + d)) = [m = n] [n]_q')
    for n in range(2, nmax + 1):
        w0 = tuple(range(n - 1, -1, -1)); e = tuple(range(n)); K0 = K(w0)
        assert all(dict(Phi(n, v, e, K0)) == pmul({v: 1}, qfact(n - 1)) for v in range(n)), ('Example 8.A', n)
    assert pstr(qfact(4)) == '1 + 3q + 5q^2 + 6q^3 + 5q^4 + 3q^5 + q^6'
    print(f'  Example 8.A: Phi^(n)_v(K_w0) = q^(v-1) [n-1]_q! for n <= {nmax}')
    if nmax >= 5:
        e = tuple(range(5)); Kw = K(P('34152'))
        assert L(P('34152')) == 5 and [pstr(Phi(5, v, e, Kw)) for v in range(5)] == \
            ['1 + q', 'q + q^2', 'q^2 + q^3', 'q^3 + q^4', 'q^4 + q^5']
        assert pstr(Traces(5).phi((5,), Kw)) == '1 + 2q + 2q^2 + 2q^3 + 2q^4 + q^5'
        print('  Example 8.A: the values at 34152')
    # the sentences after Corollary 8.8 (n = 4, a = 3)
    e = tuple(range(4)); Tr = Traces(4); q3 = {0: 1, 1: 1, 2: 1}
    got = {}
    for w in ('3214', '3412', '4231'):
        first = pmul(q3, dict(Phi(3, 0, e, K(P(w)))))
        got[w] = (pstr(first), pstr(padd(Tr.phi((3, 1), K(P(w))), first, -1)))
    assert got == {'3214': ('1 + 2q + 2q^2 + q^3', '0'), '3412': ('0', 'q + 2q^2 + q^3'),
                   '4231': ('q + 2q^2 + 2q^3 + q^4', 'q^2 + q^3')}, got
    print('  after Corollary 8.8: [3]_q Phi^(3)_1 and the difference at 3214, 3412, 4231')


# ---------------------------------------------------------------------------------------------------------------
# Section 8.3 (second part) and 8.4: reduction of the rank, symmetry at the end vertices, partial traces
# ---------------------------------------------------------------------------------------------------------------

_P1 = lambda s: tuple(int(a) - 1 for a in s)
pbar = lambda p: {-k: c for k, c in p.items()}
qint = lambda d, shift=0: {shift + k: 1 for k in range(d)}


def scale(A, s):
    return {w: r for w, r in ((w, pmul(p, s)) for w, p in A.items()) if r}


def left_s(A, i):
    """T_{s_i} A, through the anti-involution T_x -> T_{x^-1}."""
    def inv(B):
        out = {}
        for w, p in B.items():
            wi = [0] * len(w)
            for j, x in enumerate(w):
                wi[x] = j
            out[tuple(wi)] = p
        return out
    return inv(times_s(inv(A), i))


@lru_cache(maxsize=None)
def _barT(w):
    """bar(T_w) = T_{s_{i_1}}^{-1} ... T_{s_{i_r}}^{-1} for a reduced word, with T_s^{-1} = q^{-1} T_s + (q^{-1} - 1)."""
    A = one(len(w))
    for i in reduced_word(w):
        A = hadd(scale(times_s(A, i), {-1: 1}), scale(A, {-1: 1, 0: -1}))
    return tuple(sorted((x, tuple(sorted(p.items()))) for x, p in A.items()))


def bar(A):
    out = {}
    for w, p in A.items():
        out = hadd(out, {x: dict(r) for x, r in _barT(w)}, pbar(p))
    return out


# ---- the maps pr and partial of Lemma 8.12 ---------------------------------------------------------------------

def pr(A):
    n = len(next(iter(A))) if A else 0
    return {w: p for w, p in A.items() if w[n - 1] == n - 1}


def partial(A):
    """partial(T_w) = T_x T_y for the factorisation w = x s_{n-1} y with y = s_{n-2} ... s_k."""
    out = {}
    for w, p in A.items():
        n = len(w); k = w.index(n - 1)
        if k == n - 1:
            continue
        x = tuple(a for a in w if a != n - 1) + (n - 1,)
        y = tuple(range(k)) + (n - 2,) + tuple(range(k, n - 2)) + (n - 1,)
        out = hadd(out, times_T(T(x), y), p)
    return out


def restrict(A):
    return {w[:-1]: p for w, p in A.items()}


def lam(A):
    """lambda_n = Phi^(n)_1 = phi^(n)_q / [n]_q on an element of H_n."""
    if not A:
        return {}
    n = len(next(iter(A)))
    return Phi(n, 0, tuple(range(n)), A)


def symuni(p, twice_centre):
    if not p:
        return True
    lo, hi = min(p), max(p)
    c = [p.get(k, 0) for k in range(lo, hi + 1)]
    return (lo + hi == twice_centre and c == c[::-1] and min(c) >= 0
            and all(c[i] <= c[i + 1] for i in range((len(c) - 1) // 2)))


def check_rank_reduction(nmax):
    for n in range(2, nmax + 1):
        perms = list(itertools.permutations(range(n)))
        small = [x for x in perms if x[n - 1] == n - 1]
        s = n - 2                                                  # s_{n-1}, 0-indexed position
        if n <= 5:
            for a in small:
                for b in small:
                    h = times_T(times_s(T(a), s), b)               # T_a T_s T_b
                    assert partial(h) == times_T(T(a), b) and not pr(h), ('Lemma 8.12, partial', a, b)
            for x in perms:
                Tx = T(x); bx = bar(Tx)
                assert partial(bx) == scale(bar(partial(Tx)), {-1: 1}), ('Lemma 8.12, bar and partial', x)
                assert pr(bx) == hadd(bar(pr(Tx)), scale(bar(partial(Tx)), {-1: 1, 0: -1})), ('Lemma 8.12, bar and pr', x)
                assert lam(Tx) == lam(restrict(partial(Tx))), ('Lemma 8.12, trace recursion', x)
        cnt = strings = 0
        for w in perms:
            if w[n - 1] == n - 1:
                continue
            Kw = K(w); Lw = L(w)
            e = in_KL_basis(restrict(pr(Kw)), n - 1)
            A = in_KL_basis(restrict(partial(Kw)), n - 1)
            want = {}
            for u, p in e.items():
                f = {}
                for j, c in p.items():
                    assert c > 0, ('Theorem 8.13, positivity', w, u)
                    assert 2 * j <= Lw - L(u) - 1, ('Theorem 8.13, degree bound', w, u)
                    f = padd(f, pmul({0: c}, qint(Lw - L(u) - 2 * j, j)))
                    strings += c
                want[u] = f
            assert A == want, ('Theorem 8.13, formula', w)
            cnt += len(e)
            if n <= 5:                                             # Corollary 8.14 and its recursion
                val = {}
                for u, f in want.items():
                    val = padd(val, pmul(f, lam(K(u))))
                assert val == lam(Kw) and symuni(val, Lw - n + 1), ('Corollary 8.14', w)
        if n <= 5:
            for w in small:
                assert not lam(K(w))
        print(f'  n = {n}: Theorem 8.13 at every w outside S_{n - 1}: {cnt} non-zero e_(u,w), {strings} strings'
              + ('; Lemma 8.12 on the T basis; Corollary 8.14 at every K_w' if n <= 5 else ''))


def check_example():
    w = _P1('2431')
    e = in_KL_basis(restrict(pr(K(w))), 3); A = in_KL_basis(restrict(partial(K(w))), 3)
    assert {show(u): pstr(p) for u, p in e.items()} == {'231': '1'}, e
    assert {show(u): pstr(p) for u, p in A.items()} == {'231': '1 + q'}, A
    assert pstr(lam(K(_P1('231')))) == '1' and pstr(lam(K(w))) == '1 + q'
    w = _P1('34152')
    e = {show(u): pstr(p) for u, p in in_KL_basis(restrict(pr(K(w))), 4).items()}
    A = {show(u): pstr(p) for u, p in in_KL_basis(restrict(partial(K(w))), 4).items()}
    lv = {u: pstr(lam(K(_P1(u)))) for u in A}
    assert L(w) == 5 and L(_P1('3412')) == 4 and e == {'3412': '1'} and A == {'3412': '1'} and lv == {'3412': '1 + q'}
    assert pstr(lam(K(w))) == '1 + q'
    print('  Example 8.B: 2431: pr = K_231, partial = (1 + q) K_231, lambda_4 = 1 + q;  34152: pr =', e,
          ' partial =', A, ' lambda_4 =', lv, ' lambda_5 =', pstr(lam(K(w))))
    return e, A, lv


def check_symmetry(nmax):
    for n in range(2, min(nmax, 5) + 1):
        e = tuple(range(n))
        for x in itertools.permutations(range(n)):
            Tx = T(x); bx = bar(Tx)
            for a in range(1, n + 1):
                assert Phi(a, 0, e, bx) == pmul({1 - a: 1}, pbar(Phi(a, 0, e, Tx))), ('Proposition 8.15, v = 1', x, a)
                assert Phi(a, n - 1, e, bx) == pmul({a - 1: 1}, pbar(Phi(a, n - 1, e, Tx))), ('Proposition 8.15, v = n', x, a)
        for m in range(1, n + 1):                                  # the computation in the proof
            c = tuple(range(1, m)) + (0,)
            for d in itertools.permutations(range(n - m)):
                x = c + tuple(m + y for y in d)
                for a in range(1, n + 1):
                    want = {1 - a: (-1) ** (m - a) * sgn(d)} if m >= a else {}
                    assert Phi(a, 0, e, bar(T(x))) == want, ('proof of Proposition 8.15', x, a)
        for w in itertools.permutations(range(n)):
            for a in range(1, n + 1):
                for v, c2 in ((0, L(w) - a + 1), (n - 1, L(w) + a - 1)):
                    p = Phi(a, v, e, K(w))
                    assert not p or (min(p) + max(p) == c2 and all(p.get(k, 0) == p.get(c2 - k, 0) for k in p)), \
                        ('Proposition 8.15 at K_w', w, a, v)
        print(f'  n = {n}: Proposition 8.15 on every T_x and at every K_w')


# ---- the partial traces of Proposition 8.16; values are dicts {partition mu: polynomial}, in the basis h_mu -------

def sadd(a, b, s=None):
    out = dict(a)
    for mu, p in b.items():
        r = padd(out.get(mu, {}), p if s is None else pmul(p, s))
        if r:
            out[mu] = r
        else:
            out.pop(mu, None)
    return out


class PartialTraces:
    def __init__(self, n):
        self.n = n
        self.tr = {k: Traces(k) for k in range(2, n)}

    def ch(self, y):
        """ch(T_y) = sum_lambda phi^lambda_q(T_y) h_lambda."""
        k = len(y)
        if k == 0:
            return {(): {0: 1}}
        if k == 1:
            return {(1,): {0: 1}}
        t = self.tr[k]
        return {lam_: t.val[(y, lam_)] for lam_ in t.parts if t.val[(y, lam_)]}

    def B(self, r, A):
        n = self.n
        out = {}
        for d in coset_reps(n, r):
            if d[0] != 0:
                continue
            blk = levi_blocks(times_T(A, d), r).get(d, {})
            for (y2, y1), p in blk.items():
                l = dict(Phi_T(r, 0, tuple(range(r)), y2))
                if l:
                    out = sadd(out, self.ch(y1), pmul(p, l))
        return out


def check_partial_traces(nmax):
    here = os.path.dirname(os.path.abspath(__file__))
    import pickle, subprocess, tempfile
    for n in range(2, min(nmax, 5) + 1):
        PT = PartialTraces(n)
        perms = list(itertools.permutations(range(n)))
        for r in range(1, n + 1):
            if n <= 4:
                for x in perms:
                    Tx = T(x)
                    for i in range(1, n - 1):
                        assert PT.B(r, left_s(Tx, i)) == PT.B(r, times_s(Tx, i)), ('Proposition 8.16(1)', x, r, i)
            for m in range(1, n + 1):
                c = tuple(range(1, m)) + (0,)
                for d in itertools.permutations(range(n - m)):
                    x = c + tuple(m + y for y in d)
                    assert PT.B(r, T(x)) == (PT.ch(d) if m == r else {}), ('Proposition 8.16(2)', x, r)
        # second formula of (22) on the T basis: <h_mu, e_k> = [mu = (1^k)]
        e = tuple(range(n))
        for x in perms:
            Bx = {r: PT.B(r, T(x)).get((1,) * (n - r), {}) for r in range(1, n + 1)}
            for a in range(1, n + 1):
                alt = {}
                for r in range(a, n + 1):
                    alt = padd(alt, pmul({0: (-1) ** (r - a)}, Bx[r]))
                assert {k: v for k, v in alt.items() if v} == dict(Phi_T(a, 0, e, x)), ('equation (22), second formula', x, a)
        msg = f'  n = {n}: Proposition 8.16(1)' + ('' if n <= 4 else ' (not run)') + ', (2) and the second formula of (22) on the T basis'
        if n >= 3:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, 'p1.pkl')
                subprocess.run([sys.executable, 'pieces_char_k.py', '1', str(n), out],
                               cwd=os.path.join(here, 'hook_chain'), check=True, stdout=subprocess.DEVNULL)
                H = pickle.load(open(out, 'rb'))['h']

            def piece(w, a):
                """M_{c_a}(w) in the h basis."""
                word = show(w)
                key = next((k for k in H[word] if int(k.split(':')[0]) == a), None)
                res = {}
                for deg, cf in (H[word][key].items() if key else []):
                    for mu, cc in cf.items():
                        if int(cc):
                            res = sadd(res, {tuple(mu): {deg: int(cc)}})
                return res

            def parts(k):
                def gen(k, mx):
                    if k == 0:
                        yield ()
                    for a in range(min(k, mx), 0, -1):
                        for rest in gen(k - a, a):
                            yield (a,) + rest
                return list(gen(k, k))

            nonzero = 0
            for w in perms:
                Kw = K(w)
                for r in range(1, n + 1):
                    rhs = {}
                    for a in range(r, n + 1):
                        for mu, p in piece(w, a).items():
                            nu = tuple(sorted(mu + ((a - r,) if a > r else ()), reverse=True))
                            rhs = sadd(rhs, {nu: p})
                    got = PT.B(r, Kw)
                    assert got == rhs, ('Proposition 8.16(3)', w, r, got, rhs)
                    # Schur-positivity (part (4)): h_mu = sum_nu K_{nu,mu} s_nu
                    for nu in parts(n - r):
                        cf = {}
                        for mu, p in got.items():
                            kk = kostka(nu, mu) if mu else 1
                            if kk:
                                cf = padd(cf, pmul({0: kk}, p))
                        assert all(c > 0 for c in cf.values()), ('Proposition 8.16(4)', w, r, nu)
                    nonzero += bool(got)
            msg += f'; (3) and (4) at every K_w ({nonzero} non-zero values)'
        print(msg)


def main():
    sys.stdout.reconfigure(line_buffering=True)        # progress lines appear as they are printed, also in a log file
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmax', type=int, default=5)
    ap.add_argument('--find-interior', action='store_true',
                    help='recompute interior_vertex_coefficients.json (Remark 8.10) and exit')
    args = ap.parse_args()
    if args.find_interior:
        find_interior(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'interior_vertex_coefficients.json'))
        return
    nmax = args.nmax
    P = lambda s: tuple(int(a) - 1 for a in s)

    print('== Section 3: graded Billey-Braden (Theorem 3.1) ==')
    for n in range(2, nmax + 1):
        print(f'  n = {n}: {check_gbb(n)} non-zero multiplicities m^(v,c)_(u\',u), all in N[q]')
    # Example 3.A: n = 3, u = 321, the whole matrix iota(K_321); and the entry that is not symmetric
    u = P('321'); Ku = K(u)
    mat = {}
    for v in range(3):
        for c, h in iota(Ku, v).items():
            mat[(c, v)] = {show(up): pstr(m) for up, m in in_KL_basis(h, 2).items()}
    print('  Example 3.A, iota(K_321)_{c,v} in the basis K_{12}, K_{21}:')
    for c in range(3):
        print('    c =', c + 1, [mat.get((c, v), {}) for v in range(3)])
    exp = {(0, 0): {'21': '1'}, (1, 0): {'21': '1'}, (2, 0): {'21': '1'},
           (0, 1): {'21': 'q'}, (1, 1): {'21': 'q'}, (2, 1): {'21': 'q'},
           (0, 2): {'21': 'q^2'}, (1, 2): {'21': 'q^2'}, (2, 2): {'21': 'q^2'}}
    assert mat == exp, mat
    for n in range(2, nmax + 1):
        TR = {m: Traces(m) for m in range(1, n + 1)} if n <= 5 else None
        for k in range(1, n):
            cnt = 0
            for u in itertools.permutations(range(n)):
                M = levi_multiplicities(u, k)
                for (d, dp), coeffs in M.items():
                    for key, m in coeffs.items():
                        assert in_N(m), (u, d, dp, key, m)
                        cnt += 1
                if TR is None:
                    continue
                # Corollary 3.3 with tau'' = phi^mu, tau' = phi^nu: ch tau = m_mu m_nu
                Ku = K(u)
                for mu in TR[k].parts:
                    for nu in TR[n - k].parts:
                        lhs = {}
                        for kap, c in monomial_product(mu, nu, n).items():
                            lhs = padd(lhs, pmul({0: c}, TR[n].phi(kap, Ku)))
                        rhs = {}
                        for (d, dp), coeffs in M.items():
                            if d != dp:
                                continue
                            for (u2, u1), m in coeffs.items():
                                rhs = padd(rhs, pmul(m, pmul(TR[k].phi(mu, K(u2)), TR[n - k].phi(nu, K(u1)))))
                        strip = lambda P_: {e: c for e, c in P_.items() if c}
                        assert strip(lhs) == strip(rhs), (u, k, mu, nu, lhs, rhs)
            print(f'  n = {n}, k = {k}: {cnt} non-zero Levi multiplicities (Theorem 3.2), all in N[q]'
                  + ('; Corollary 3.3 checked on all pairs of monomial traces' if TR else ''))
    # Remark 3.4: n = 3, k = 2, u = 213; diagonal blocks K_21 (x) 1, 1, q and the h_2^perp coefficient 2 + 2q
    M = levi_multiplicities(P('213'), 2)
    diag = sorted((pstr(m), show(u2), show(u1)) for (d, dp), cf in M.items() if d == dp for (u2, u1), m in cf.items())
    assert diag == [('1', '12', '1'), ('1', '21', '1'), ('q', '12', '1')], diag
    triv = lambda A: {e: c for e, c in functools.reduce(padd, [pmul(pp, {L(x): 1}) for x, pp in A.items()], {}).items() if c}
    tot = {}
    for (d, dp), cf in M.items():
        if d == dp:
            for (u2, u1), m in cf.items():
                tot = padd(tot, pmul(m, triv(K(u2))))
    assert tot == {0: 2, 1: 2}, tot
    print('  Remark 3.4, n = 3, k = 2, u = 213: h_2^perp coefficient 2 + 2q')
    m2 = {(c, v): {show(up): pstr(mm) for up, mm in in_KL_basis(h, 1).items()}
          for v in range(2) for c, h in iota(K(P('21')), v).items()}
    assert m2 == {(0, 0): {'1': '1'}, (1, 0): {'1': '1'}, (0, 1): {'1': 'q'}, (1, 1): {'1': 'q'}}, m2
    print('  Example 3.A, iota(K_21) = [[1, q], [1, q]]')
    u = P('231'); Ku = K(u)
    mat = {}
    for v in range(3):
        for c, h in iota(Ku, v).items():
            mat[(c, v)] = {show(up): pstr(m) for up, m in in_KL_basis(h, 2).items()}
    print('  Example 3.A, iota(K_231)_{c,v}:')
    for c in range(3):
        print('    c =', c + 1, [mat.get((c, v), {}) for v in range(3)])
    exp231 = {(0, 0): {'21': '1'}, (1, 0): {'21': '1'},
              (0, 1): {'12': 'q'}, (1, 1): {'12': 'q'}, (2, 1): {'21': '1'},
              (0, 2): {'12': 'q^2'}, (1, 2): {'12': 'q^2'}, (2, 2): {'21': 'q'}}
    assert mat == exp231, mat

    print('== Section 4: per-vertex functionals ==')
    for n in range(2, min(nmax, 4) + 1):
        cnt = 0
        for b in range(1, n + 1):
            for v in range(n):
                for rho in good_rotations(n, v):
                    for x in itertools.permutations(range(n)):
                        assert Phi_closed(b, v, rho, T(x)) == dict(Phi_T(b, v, rho, x)), (n, b, v, rho, x)
                        cnt += 1
        print(f'  n = {n}: Definition 4.1 = recursion of Lemma 4.2 on T_x: {cnt} cases')
    for n in range(2, nmax + 1):
        cnt = pos = 0
        for b in range(1, n + 1):
            for v in range(n):
                for rho in good_rotations(n, v):
                    for x in itertools.permutations(range(n)):
                        assert at_one(dict(Phi_T(b, v, rho, x))) == F_q1(b, v, compose(rho, x))
                        cnt += 1
                        if L(x):
                            val = Phi(b, v, rho, K(x))
                            assert in_N(val), (n, b, v, rho, x, val)
                            pos += 1
        print(f'  n = {n}: Lemma 4.3 (q = 1) on {cnt} cases; Theorem 4.8 (N[q] on K_u, u != e) on {pos} cases')
    for n in range(2, nmax + 1):
        print(f'  n = {n}: Lemma 4.5: {check_bottom(n)} monotone paths act on N_1 by the rank-one formula, '
              f'every other u != e acts by 0')
    # Remark 4.4: Phi is not f o rho evaluated on T_x
    val = dict(Phi_T(2, 1, P('1234'), P('3214')))
    print('  Phi^(2)_{2,e}(T_3214) =', pstr(val), ' while f^(2)_2(3214) =', F_q1(2, 1, P('3214')))
    assert val == {0: 1, 1: -1} and F_q1(2, 1, P('3214')) == 0

    print('== Section 5: the traces theta_k and the graded Stembridge identity ==')
    for n in range(2, nmax + 1):
        Tr = Traces(n)
        e = tuple(range(n))
        bad = 0
        for x in itertools.permutations(range(n)):
            A = T(x)
            th = [theta(k, A) for k in range(1, n + 1)]
            eps = {0: (-1) ** L(x)}
            tot = {}
            for t in th:
                tot = padd(tot, t)
            assert tot == {0: n * eps[0]}, (x, tot)                                  # sum_k theta_k = n eps
            for k in range(1, n + 1):
                run = {0: n * eps[0]}
                for j in range(k):
                    run = padd(run, th[j], -1)
                if n <= 4:
                    assert trace_R(k, A) == run, (x, k)                              # Lemma 5.2
                want = {}
                for lam in Tr.parts:                                                 # Proposition 5.3
                    cf = coeff_pk_e(lam, k)
                    if cf:
                        want = padd(want, Tr.val[(x, lam)], (-1) ** (k - 1) * cf)
                assert th[k - 1] == want, (x, k, th[k - 1], want)
            for a in range(1, n + 1):                                                # Theorem 5.4
                s = {}
                for v in range(n):
                    s = padd(s, dict(Phi_T(a, v, e, x)))
                kap = n if a == 1 else 1
                tgt = {k: kap * c for k, c in Tr.val[(x, tuple([a] + [1] * (n - a)))].items()}
                bad += (s != tgt)
        assert bad == 0
        print(f'  n = {n}: sum theta_k = n eps, Lemma 5.2, Proposition 5.3 and Theorem 5.4 on every T_x')

    print('== Examples ==')
    # Example 6.A: n = 3, a = 2
    Tr = Traces(3); e = (0, 1, 2)
    tab = {}
    for u in itertools.permutations(range(3)):
        row = [pstr(Phi(2, v, e, K(u))) for v in range(3)]
        tot = pstr(Tr.phi((2, 1), K(u)))
        tab[show(u)] = (row, tot)
        print('  Example 6.A', show(u), row, 'sum =', tot)
    assert tab == {'123': (['0', '0', '0'], '0'), '132': (['0', '1', 'q'], '1 + q'),
                   '213': (['1', 'q', '0'], '1 + q'), '231': (['0', 'q', '0'], 'q'),
                   '312': (['0', 'q', '0'], 'q'), '321': (['0', '0', '0'], '0')}, tab
    # Example 6.B: n = 4, a = 3, vertex 1 and the totals
    Tr = Traces(4); e = (0, 1, 2, 3)
    got = {}
    for u in itertools.permutations(range(4)):
        val = Phi(3, 0, e, K(u))
        if val:
            got[show(u)] = pstr(val)
    print('  Example 6.B, Phi^(3)_{1,e}(K_u) != 0:', got)
    assert got == {'2314': '1', '3124': '1', '3214': '1 + q', '3241': 'q', '4213': 'q', '4231': 'q + q^2'}, got
    tot = {show(u): pstr(Tr.phi((3, 1), K(u))) for u in itertools.permutations(range(4))}
    want = {'3214': ('1 + 2q + 2q^2 + q^3', ['1 + q', 'q + q^2', 'q^2 + q^3', '0']),
            '4231': ('q + 3q^2 + 3q^3 + q^4', ['q + q^2', 'q^2 + q^3', 'q^2 + q^3', 'q^3 + q^4']),
            '3412': ('q + 2q^2 + q^3', ['0', 'q + q^2', 'q^2 + q^3', '0']),
            '4321': ('0', ['0', '0', '0', '0'])}
    for u in want:
        per = [pstr(Phi(3, v, e, K(P(u)))) for v in range(4)]
        s = {}
        for v in range(4):
            s = padd(s, Phi(3, v, e, K(P(u))))
        assert pstr(s) == tot[u] and (tot[u], per) == want[u], (u, tot[u], per)
        print(f'  Example 6.B, phi^(3,1)_q(K_{u}) =', tot[u], ' per vertex:', per)
    # Remark 6.1: the case a = 2 for every n <= nmax
    for n in range(3, nmax + 1):
        Tr = Traces(n)
        for u in itertools.permutations(range(n)):
            w = reduced_word(u)
            want = '1 + q' if len(w) == 1 else ('q' if len(w) == 2 and abs(w[0] - w[1]) == 1 else '0')
            assert pstr(Tr.phi(tuple([2] + [1] * (n - 2)), K(u))) == want, (u, want)
    print(f'  Remark 6.1: phi^(2,1^(n-2))_q(K_u) is 1 + q at s_k, q at s_k s_(k+-1), 0 otherwise, n <= {nmax}')
    # Remark 6.1: how many per-vertex values are not symmetric about l(u)/2
    for n in (4, 5, 6):                      # n = 6 is included for every nmax: these counts are printed in the paper
        e = tuple(range(n)); nz = ns = nu = 0
        for u in itertools.permutations(range(n)):
            for a in range(2, n + 1):
                for v in range(n):
                    val = Phi(a, v, e, K(u))
                    if not val:
                        continue
                    nz += 1
                    ns += any(val.get(k, 0) != val.get(L(u) - k, 0) for k in range(L(u) + 1)) or max(val) > L(u)
                    seq = [val.get(k, 0) for k in range(min(val), max(val) + 1)]
                    up = True; ok = True
                    for i in range(1, len(seq)):
                        if seq[i] > seq[i - 1] and not up:
                            ok = False
                        if seq[i] < seq[i - 1]:
                            up = False
                    nu += not ok
        print(f'  Remark 6.1, n = {n}: {nz} non-zero values Phi^(a)_(v,e)(K_u), {ns} not symmetric about l(u)/2, '
              f'{nu} not unimodal')
        assert (nz, ns) == {4: (110, 94), 5: (880, 726), 6: (7910, 7466)}[n] and nu == 0
    print('== Section 6: consequences (Corollaries 6.3-6.5) ==')
    for n in range(2, nmax + 1):
        cnt, ev, chi = check_consequences(n)
        print(f'  n = {n}: {cnt[0]} products s_mu m_hook, {cnt[1]} chain differences D_k, {cnt[2]} products s_mu p_k: '
              f'all in N[q] at every K_u')
        if n == 4:
            # Example 6.C
            D = {k: padd({lam: (k - 1) * c for lam, c in chi[tuple([k] + [1] * (4 - k))].items()},
                         chi[tuple([k - 1] + [1] * (5 - k))], -(5 - k)) for k in (2, 3, 4)}
            mn = padd(padd(chi[(3, 1)], chi[(2, 2)], -1), chi[(1, 1, 1, 1)], -1)
            got = {}
            for u in ('2134', '3214', '3412', '4231'):
                hooks = [pstr(ev(chi[lam], P(u))) for lam in ((4,), (3, 1), (2, 1, 1), (1, 1, 1, 1))]
                got[u] = (hooks, [pstr(ev(D[k], P(u))) for k in (4, 3, 2)], pstr(ev(mn, P(u))))
                print('  Example 6.C', u, 'chi^hook:', hooks, ' D_4, D_3, D_2:', got[u][1], ' s_11 p_2:', got[u][2])
            assert got == {
                '2134': (['1 + q', '2 + 2q', '1 + q', '0'], ['1 + q', '2 + 2q', '1 + q'], '1 + q'),
                '3214': (['1 + 2q + 2q^2 + q^3', '1 + 2q + 2q^2 + q^3', '0', '0'],
                         ['2 + 4q + 4q^2 + 2q^3', '2 + 4q + 4q^2 + 2q^3', '0'], '1 + 2q + 2q^2 + q^3'),
                '3412': (['1 + 4q + 6q^2 + 4q^3 + q^4', '2q + 4q^2 + 2q^3', '0', '0'],
                         ['3 + 10q + 14q^2 + 10q^3 + 3q^4', '4q + 8q^2 + 4q^3', '0'], 'q + 2q^2 + q^3'),
                '4231': (['1 + 4q + 7q^2 + 7q^3 + 4q^4 + q^5', 'q + 3q^2 + 3q^3 + q^4', '0', '0'],
                         ['3 + 11q + 18q^2 + 18q^3 + 11q^4 + 3q^5', '2q + 6q^2 + 6q^3 + 2q^4', '0'],
                         'q + 3q^2 + 3q^3 + q^4')}, got
    # Lemma 4.6: the explicit description of rho', and that it is a good rotation for v'
    cnt = 0
    for m in range(2, nmax + 1):
        for v in range(m):
            for rho in good_rotations(m, v):
                l = rho.index(v)
                for c in range(m):
                    if c == l:
                        assert closure(rho, v, c) is None
                        continue
                    rp, vp = closure(rho, v, c)
                    assert rp in good_rotations(m - 1, vp), (m, v, rho, c)
                    if l <= v:                                   # identity or down-rotation of [l, v]
                        want = list(range(m - 1))
                        if c > l:                                # down-rotation of [l, c-1], v' = c-1
                            want[l] = c - 1
                            for x in range(l + 1, c):
                                want[x] = x - 1
                            assert (rp, vp) == (tuple(want), c - 1), (m, v, rho, c, rp, vp)
                        else:                                    # up-rotation of [c, l-1], v' = c
                            want[l - 1] = c
                            for x in range(c, l - 1):
                                want[x] = x + 1
                            assert (rp, vp) == (tuple(want), c), (m, v, rho, c, rp, vp)
                    cnt += 1
    print(f"  Lemma 4.6: rho' is the stated good rotation for v' in {cnt} cases, m <= {nmax}")
    # proof of Lemma 4.5(2): u has an increasing subsequence of length m - 1 iff u = e or u is a monotone path
    def lis(u):
        best = []
        for i, a in enumerate(u):
            best.append(1 + max([best[j] for j in range(i) if u[j] < a], default=0))
        return max(best)
    for m in range(2, nmax + 1):
        for u in itertools.permutations(range(m)):
            assert (lis(u) >= m - 1) == (u == tuple(range(m)) or monotone_path(u) is not None), u
    print(f'  proof of Lemma 4.5(2): LIS(u) >= m - 1 iff u = e or u is a monotone path, m <= {nmax}')
    # after Corollary 6.5: the staircase (3,2,1) has exactly two addable dominoes
    assert sorted(border_strips((3, 2, 1), 2)) == [((3, 2, 1, 1, 1), 1), ((5, 2, 1), 0)]
    print('  after Corollary 6.5: s_321 p_2 = s_521 - s_32111')
    print('== Section 7: unimodality ==')
    check_unimodal_section(nmax)
    print('== Section 8: the end vertices ==')
    check_section8(nmax)
    check_interior(nmax)
    check_onerow(nmax)
    print('  Lemma 8.12, Theorem 8.13, Corollary 8.14 (reduction of the rank, one row)')
    check_rank_reduction(nmax)
    check_example()
    print('  Proposition 8.15 (symmetry at the end vertices)')
    check_symmetry(nmax)
    print('  Proposition 8.16 (partial traces)')
    check_partial_traces(nmax)
    print('all checks passed')


if __name__ == '__main__':
    main()
