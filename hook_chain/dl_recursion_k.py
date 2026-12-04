"""Stalk traces on the strata of the partial flags Fl(1, .., R) for any depth R: the analogue of dl_recursion.py.

For x in Fl(1..R) with U = C[X] F_R of dimension m and R-rooted class kappa (the class of the greedy R-Krylov flag,
Definition 7.3 and Lemma 7.4, under conjugation by the permutations fixing 0, .., R-1; canonical form `canon`),
N_v(x) = #{flags over x in position v} is computed by
    the relation (s = s_i, i >= R, 0-indexed):  l(svs) = l(v) - 2: N_v = q N_svs + (q - 1) N_sv;  l(svs) = l(v): N_v = N_svs
    (Proposition 7.7), down to base elements v = c (+) d (Proposition 7.6(3)), where Lemma 7.5(2) gives
        N_v(x) = [class of x = (m, c)] * |Y_d(split)|.
`counts(n, R)` returns {v: {(m, canon): polynomial in q, low degree first}}; it raises an AssertionError if a base class
is not of the form c (+) d, which would contradict Proposition 7.6. R = 2 reproduces dl_recursion.counts (checked in
__main__).

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, itertools
from math import factorial
from functools import lru_cache
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path[:0] = [_HERE]
from dl_recursion import le, length, ctype, padd, pmul, cf_mul, coxeter_cf


def canon(v, R):
    """(m, canonical representative in S_m) of the R-rooted class of v"""
    roots = range(min(R, len(v))); order = []
    for r in roots:
        x = r
        while x not in order: order.append(x); x = v[x]
    lab = {r: r for r in roots}; nxt = len(roots)
    for x in order:
        if x not in lab: lab[x] = nxt; nxt += 1
    c = [0] * len(order)
    for x in order: c[lab[x]] = lab[v[x]]
    return len(order), tuple(c)


@lru_cache(None)
def class_minima(m, R):
    C = {}
    for v in itertools.permutations(range(m)):
        mm, c = canon(v, R)
        if mm == m: C.setdefault(c, []).append(v)
    out = {}
    for c, L in C.items():
        L.sort(key=length); mn = []
        for v in L:
            if not any(le(u, v) for u in mn): mn.append(v)
        out[c] = set(mn)
    return out


def counts(n, R, char=False):
    """char = True: {v: {(m, canon): {rho: polynomial}}}, rho |- n - m the Frobenius type of X on V/U (as dl_recursion)"""
    J = list(range(R, n - 1))
    lm = lambda i, v: tuple(i + 1 if x == i else i if x == i + 1 else x for x in v)
    def conj(i, v):
        w = list(lm(i, v)); w[i], w[i + 1] = w[i + 1], w[i]; return tuple(w)
    L = {v: length(v) for v in itertools.permutations(range(n))}; N = {}; nbase = 0

    def blocks(d):
        out = []; start = 0; mx = -1
        for i, x in enumerate(d):
            mx = max(mx, x)
            if mx == i: out.append(i + 1 - start); start = i + 1
        return out

    def base(v):
        m, c = canon(v, R)
        assert set(v[:m]) == set(range(m)), ('not a block sum', v)
        d = tuple(x - m for x in v[m:]); mu = ctype(d) if d else ()
        assert v[:m] in class_minima(m, R)[c], ('c not minimal in its class', v)
        assert length(d) == (n - m) - len(mu) and sorted(blocks(d)) == list(mu), ('d not a sum of Coxeter elements', v)
        cf = {(): (1,)}
        for x in blocks(d): cf = cf_mul(cf, coxeter_cf(x))
        return {(m, c): cf if char else cf[(1,) * (n - m)]}

    def lin(val, key, pol, fac):
        if char:
            t = val.setdefault(key, {})
            for rho, p_ in pol.items(): t[rho] = padd(t.get(rho, ()), pmul(fac, p_))
        else:
            val[key] = padd(val.get(key, ()), pmul(fac, pol))

    for v in sorted(L, key=L.get):
        if v in N: continue
        comp = [v]; seen = {v}; red = None; i0 = 0
        while i0 < len(comp) and red is None:
            x = comp[i0]; i0 += 1
            for i in J:
                u = conj(i, x)
                if L[u] == L[x] - 2: red = (i, x, u); break
                if L[u] == L[x] and u not in seen: seen.add(u); comp.append(u)
        if red is None:
            val = base(v); nbase += 1
        else:
            i, x, u = red; val = {}
            for key, pol in N[u].items(): lin(val, key, pol, (0, 1))
            for key, pol in N[lm(i, x)].items(): lin(val, key, pol, (-1, 1))
            if char: val = {k: {r: p_ for r, p_ in t.items() if p_} for k, t in val.items()}
            val = {k: p_ for k, p_ in val.items() if p_}
            while i0 < len(comp):
                y = comp[i0]; i0 += 1
                for j in J:
                    u2 = conj(j, y)
                    if L[u2] == L[y] and u2 not in seen: seen.add(u2); comp.append(u2)
        for x in comp: N[x] = val
    counts.nbase = nbase
    return N


if __name__ == '__main__':
    from dl_recursion import counts as counts2, root_class
    for n in (4, 5):
        A = counts(n, 2); B = counts2(n)
        key = lambda m, c: (m, root_class(c))
        assert all({key(*k): p_ for k, p_ in A[v].items()} == B[v] for v in A), 'R = 2 differs from dl_recursion'
    print('R = 2: agrees with dl_recursion.counts at n = 4, 5')
    for R in (3, 4):
        for n in range(R + 1, 8 if R == 3 else 7):
            try:
                N = counts(n, R)
                print(f'R = {R}, n = {n}: {counts.nbase} base classes, all of the form c (+) d; classes occurring: {len({k for d in N.values() for k in d})}')
            except AssertionError as e: print(f'R = {R}, n = {n}: base form FAILS', e)
