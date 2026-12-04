"""Stalk traces on the strata at depth two: the counts N_v(x), for every v in S_n, of flags over a point x of Fl(1,2) in
relative position v to their image under a regular semisimple X, as polynomials in q, with no point counts.

For x = (l, P) with U = C[X]P of dimension m and two-rooted class kappa (the cycles through 0, 1 fill [m]), N_v(x) depends
only on (m, kappa) and is computed by
    the Deligne-Lusztig relation (s = s_i, i >= 2, 0-indexed):  l(svs) = l(v) - 2:  N_v = q N_svs + (q - 1) N_sv;
                                                                   l(svs) = l(v):      N_v = N_svs,
    which is the reduction of Proposition 7.7 (via Lemma 7.2 and Proposition 7.6), down to the base elements
    v = c (+) d, where the base formula of Lemma 7.5(2) gives
        N_v(x) = [kappa' = kappa and m' = m] * (n - m)! / prod mu_i! * (q - 1)^{(n - m) - l(mu)}
    (d of minimal length in its class of S_{n-m}, cycle type mu; the last factor is |Y_d| for split X on V/U).
`counts(n)` returns {v: {(m, kappa): polynomial in q as a tuple of integers, low degree first}}.
Character version (`char=True`): X split on U and of Frobenius type rho on V/U; the base value becomes the class function
rho |-> |Y_d(X_rho)|, the induction product over the blocks of d of rho' |-> prod_i (q^rho'_i - 1) / (q - 1).
`selftest` compares with tables of point counts over F_p at n = 5; those tables are not part of this supplement.

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, itertools, pickle
from math import factorial
from functools import lru_cache


def le(u, w):
    return all(a <= b for i in range(len(u)) for a, b in zip(sorted(u[:i + 1]), sorted(w[:i + 1])))


def root_class(v):
    c0 = [0]; x = v[0]
    while x != 0: c0.append(x); x = v[x]
    if 1 in c0: return ('s', c0.index(1), len(c0) - c0.index(1))
    c1 = [1]; x = v[1]
    while x != 1: c1.append(x); x = v[x]
    return ('d', len(c0), len(c1))


def ctype(v):
    seen = set(); out = []
    for i in range(len(v)):
        if i in seen: continue
        k = 0; x = i
        while x not in seen: seen.add(x); x = v[x]; k += 1
        out.append(k)
    return tuple(sorted(out))


length = lambda v: sum(1 for i in range(len(v)) for j in range(i + 1, len(v)) if v[i] > v[j])


def padd(a, b):
    m = max(len(a), len(b)); out = [0] * m
    for i, x in enumerate(a): out[i] += x
    for i, x in enumerate(b): out[i] += x
    while out and out[-1] == 0: out.pop()
    return tuple(out)


def pmul(a, b):
    if not a or not b: return ()
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): out[i + j] += x * y
    return tuple(out)


@lru_cache(None)
def class_minima(m):
    """{kappa: set of Bruhat-minimal elements of C(m, kappa)} for the generating classes of S_m"""
    C = {}
    for v in itertools.permutations(range(m)):
        k = root_class(v)
        if k[1] + k[2] == m: C.setdefault(k, []).append(v)
    return {k: {v for v in L if not any(u != v and le(u, v) for u in L)} for k, L in C.items()}


def partitions(k):
    def rec(k, mx):
        if k == 0: yield (); return
        for x in range(min(k, mx), 0, -1):
            for r in rec(k - x, x): yield (x,) + r
    return list(rec(k, k))


def zee(rho):
    z = 1
    for x in set(rho): z *= x ** rho.count(x) * factorial(rho.count(x))
    return z


def cf_mul(f, g):
    """induction product of class functions given by their values {cycle type: polynomial}"""
    out = {}
    for r, a in f.items():
        for t, b in g.items():
            tau = tuple(sorted(r + t, reverse=True)); c = zee(tau) // (zee(r) * zee(t))
            out[tau] = padd(out.get(tau, ()), tuple(c * x for x in pmul(a, b)))
    return out


@lru_cache(None)
def coxeter_cf(k):
    """rho |-> number of flags of F_q^k in Coxeter position to X of Frobenius type rho = prod (q^rho_i - 1) / (q - 1)^1
    (from the hook values chi_q(T_cox) = (-1)^j q^(k-1-j); for rho = 1^k this is (q - 1)^(k - 1))"""
    out = {}
    for rho in partitions(k):
        pol = (1,)
        for x in rho: pol = pmul(pol, (-1,) + (0,) * (x - 1) + (1,))
        # exact division by q - 1
        q = []; r = list(pol)
        for i in range(len(r) - 1, 0, -1): q.append(r[i]); r[i - 1] += r[i]
        assert r[0] == 0
        out[rho] = tuple(reversed(q))
    return out


def counts(n, char=False):
    """char = False: {v: {(m, kappa): polynomial}} for split X.
    char = True: {v: {(m, kappa): {rho: polynomial}}}, rho |- n - m the Frobenius type of X on V/U (X split on U)."""
    J = list(range(2, n - 1))
    lm = lambda i, v: tuple(i + 1 if x == i else i if x == i + 1 else x for x in v)
    def conj(i, v):
        w = list(lm(i, v)); w[i], w[i + 1] = w[i + 1], w[i]; return tuple(w)
    L = {v: length(v) for v in itertools.permutations(range(n))}
    N = {}

    def blocks(d):
        """d of minimal length in its class = a block sum of Coxeter elements: the block sizes"""
        out = []; start = 0; mx = -1
        for i, x in enumerate(d):
            mx = max(mx, x)
            if mx == i: out.append(i + 1 - start); start = i + 1
        return out

    def base(v):
        k = root_class(v); m = k[1] + k[2]
        assert set(v[:m]) == set(range(m)), ('not a block sum', v)
        c = v[:m]; d = tuple(x - m for x in v[m:]); mu = ctype(d)
        assert c in class_minima(m)[k], ('c not minimal in its class', v)
        assert length(d) == (n - m) - len(mu) and sorted(blocks(d)) == list(mu), ('d not a sum of Coxeter elements', v)
        cf = {(): (1,)}
        for x in blocks(d): cf = cf_mul(cf, coxeter_cf(x))
        return {(m, k): cf if char else cf[(1,) * (n - m)]}

    def lin(val, key, pol, fac):
        if char:
            t = val.setdefault(key, {})
            for rho, p_ in pol.items(): t[rho] = padd(t.get(rho, ()), pmul(fac, p_))
        else:
            val[key] = padd(val.get(key, ()), pmul(fac, pol))

    for v in sorted(L, key=L.get):                       # by length: everything shorter is known
        if v in N: continue
        comp = [v]; seen = {v}; red = None; i0 = 0
        while i0 < len(comp) and red is None:
            x = comp[i0]; i0 += 1
            for i in J:
                u = conj(i, x)
                if L[u] == L[x] - 2: red = (i, x, u); break
                if L[u] == L[x] and u not in seen: seen.add(u); comp.append(u)
        if red is None:
            val = base(v)
        else:
            i, x, u = red; val = {}
            for key, pol in N[u].items(): lin(val, key, pol, (0, 1))
            for key, pol in N[lm(i, x)].items(): lin(val, key, pol, (-1, 1))
            if char: val = {k: {r: p_ for r, p_ in t.items() if p_} for k, t in val.items()}
            val = {k: p_ for k, p_ in val.items() if p_}
            while i0 < len(comp):                         # the rest of the cyclic-shift class
                y = comp[i0]; i0 += 1
                for j in J:
                    u2 = conj(j, y)
                    if L[u2] == L[y] and u2 not in seen: seen.add(u2); comp.append(u2)
        for x in comp: N[x] = val
    return N


def selftest(DIR, NSDIR=None):
    n = 5; N = counts(n); ev = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
    tot = bad = 0
    for p in [11, 13, 17, 19, 23]:
        D = pickle.load(open(f'{DIR}/n5_p{p}.pkl', 'rb'))
        for key, rec in D.items():
            a, m, kap = key[:3]
            for v in N:
                tot += 1; bad += rec['N'].get(v, 0) != ev(N[v].get((m, kap), ()), p)
    print(f'n = 5: recursion against the count tables, every key and every v at 5 primes: {tot} values, {bad} differ')
    if NSDIR:
        import glob
        Nc = counts(n, char=True); tot = bad = 0
        for f in sorted(glob.glob(f'{NSDIR}/n5ns_*.pkl')):
            ct = [int(x) for x in f.split('n5ns_')[1].split('_')[0].split('-')]; p = int(f.split('_p')[1].split('.')[0])
            for key, rec in pickle.load(open(f, 'rb')).items():
                m, kap = key[3], key[4]
                if any(d != 1 for d in key[1]) or len(key[1]) != m: continue       # X split on U only
                rest = list(ct)
                for d in key[1]: rest.remove(d)
                rho = tuple(sorted(rest, reverse=True))
                for v in Nc:
                    tot += 1; bad += rec['N'].get(v, 0) != ev(Nc[v].get((m, kap), {}).get(rho, ()), p)
        print(f'n = 5, X split on U and of any Frobenius type outside: {tot} values of the non-split tables, {bad} differ')


if __name__ == '__main__':
    selftest(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    for n in (6, 7):
        N = counts(n)
        print(f'n = {n}: {len(N)} permutations, classes (m, kappa) occurring: {len({k for d in N.values() for k in d})}')
