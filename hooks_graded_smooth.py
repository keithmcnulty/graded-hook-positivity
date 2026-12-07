#!/usr/bin/env python3
"""Checks of the statements on smooth permutations: Lemma 3.5, Propositions 5.5 and 12.1, and Section 12 (Theorem 12.2,
Corollary 12.3, Remark 12.4, Example 12.A).  The third accompanying script of the paper; it imports
hooks_graded_examples.py.  All checks are exact.

Notation of the paper.  G_w: graph on [n] with edges {j<k}, t_jk <= w (Bruhat); it is the graph of the Hessenberg
function m_j = max(j, max{k : t_jk <= w}).  w is smooth iff it avoids 3412 and 4231.  For an orientation O: asc(O) =
number of edges directed from the smaller to the larger vertex, s(O) = number of sources, A_i(G) = acyclic orientations
with the single sink i, U_i(G) = sum of q^asc over A_i(G).

  * Propositions 5.5 and 12.1(1) (partial traces at every vertex): P_{r,v}(h) = sum_{I contains v, |I| = r} q^{rk_I(v)-1}
    (lambda_r (x) eps)(h_{I,I});  Phi^(a)_v = sum_{r>=a} (-1)^{r-a} P_{r,v} on every T_x (n <= 4), and
    P_{r,v}(K_w) in N[q] (n <= 5).
  * Lemma 3.5 (diagonal entries): (K_w)_{I,I} = q^gamma(I) K_{u_I} (x) K_{u_I^c}, u_I and u_I^c smooth with the induced
    graphs, at every smooth w (n <= 5).
  * Theorem 12.2 (orientation formula): (1), (3), (4) at every smooth w for n <= NMAX (default 6); (2) for n <= 5.
  * Corollary 12.3: (1) vertex values, Ch_w and the multiplicities M_{c_a}(w) depend only on G_w (n <= 5; M from
    hook_chain/pieces_char_k.py 1 n); (2) the product formula (n <= NMAX); (3) symmetry and unimodality of the values at
    the vertices 1 and n with the stated centres (n <= NMAX); (4) against the monomial characters (n <= 5).
  * Remark 12.4: (2) pr(K_w) = K_u and partial(K_w) = [d^-_n]_q K_u (n <= 5); (3) at every singular w with G_w connected
    the one-row identity fails, and no Hessenberg graph gives the vertex values of a singular w unless they all
    vanish (n <= NMAX).
  * Example 12.A: the values printed for 2341, 4123, 3412 and for the Hessenberg function (3,4,4,5,5); unimodality of every
    value for codominant w with connected graph, n <= SCAN (default 10, the range stated in the paper).

Usage:  python hooks_graded_smooth.py [--nmax 6] [--scan 10]   (the defaults give every range stated in the paper)
"""
import argparse, itertools, os, pickle, subprocess, sys, tempfile
from math import comb

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, '..')]
import hooks_graded_examples as H


def clean(p):
    return {k: v for k, v in p.items() if v}


def qint(k):
    return {j: 1 for j in range(k)}


# ---- graphs -----------------------------------------------------------------------------------------------------

def bruhat_le(x, w):
    n = len(w)
    return all(sum(1 for a in range(i + 1) if x[a] >= j) <= sum(1 for a in range(i + 1) if w[a] >= j)
               for i in range(n) for j in range(n))


def transposition(n, j, k):
    t = list(range(n)); t[j], t[k] = k, j
    return tuple(t)


def graph_m(w):
    """Hessenberg function (values 1..n) of G_w; asserts that G_w is the graph of this function."""
    n = len(w)
    below = {(j, k): bruhat_le(transposition(n, j, k), w) for j in range(n) for k in range(j + 1, n)}
    m = tuple(max([j] + [k for k in range(j + 1, n) if below[(j, k)]]) + 1 for j in range(n))
    assert all(m[j] <= m[j + 1] for j in range(n - 1)) and all(below[(j, k)] == (k < m[j]) for (j, k) in below), w
    return m


def edges(m):
    return [(j, k) for j in range(len(m)) for k in range(j + 1, m[j])]


def connected(m):
    return all(m[j] > j + 1 for j in range(len(m) - 1))


def hessenberg(n):
    def rec(j, prev, acc):
        if j == n:
            yield tuple(acc); return
        for mj in range(max(prev, j + 1), n + 1):
            yield from rec(j + 1, mj, acc + [mj])
    yield from rec(0, 1, [])


def codominant(m):
    used, w = set(), []
    for j in range(len(m)):
        x = max(y for y in range(m[j]) if y not in used)
        used.add(x); w.append(x)
    return tuple(w)


def induced_m(m, S):
    return tuple(sum(1 for y in S if y < m[x]) for x in S)


def contains(w, pat):
    return any(H.std(tuple(w[i] for i in I)) == pat for I in itertools.combinations(range(len(w)), len(pat)))


def smooth(w):
    return not (contains(w, (2, 3, 0, 1)) or contains(w, (3, 1, 2, 0)))


def unique_sink_orientations(m):
    """List of (sink, asc, number of sources) over the acyclic orientations of the graph of m with one sink."""
    n = len(m); E = edges(m); out = []
    for bits in itertools.product((0, 1), repeat=len(E)):
        arcs = [(j, k) if b else (k, j) for (j, k), b in zip(E, bits)]
        outdeg = [0] * n; indeg = [0] * n; adj = [[] for _ in range(n)]
        for x, y in arcs:
            outdeg[x] += 1; indeg[y] += 1; adj[x].append(y)
        sinks = [x for x in range(n) if outdeg[x] == 0]
        if len(sinks) != 1:
            continue
        deg = indeg[:]; st = [x for x in range(n) if deg[x] == 0]; seen = 0
        while st:
            x = st.pop(); seen += 1
            for y in adj[x]:
                deg[y] -= 1
                if deg[y] == 0:
                    st.append(y)
        if seen == n:
            out.append((sinks[0], sum(bits), sum(1 for x in range(n) if indeg[x] == 0)))
    return out


def theorem_values(m):
    """{(a, i): polynomial} predicted by Theorem 12.2 (orientation formula), parts (3) and (4), and a = 1 (eps)."""
    n = len(m); E = edges(m)
    out = {(a, i): {} for a in range(1, n + 1) for i in range(n)}
    if not E:
        for i in range(n):
            out[(1, i)] = {0: 1}
        return out
    iso = [x for x in range(n) if not any(x in e for e in E)]
    C = [x for x in range(n) if x not in iso]
    mC = induced_m(m, C)
    if not connected(mC):
        return out
    nc = len(C)
    for (sink, asc, s) in unique_sink_orientations(mC):
        for a in range(2, nc + 1):
            c = comb(s - 1, nc - a)
            if c:
                p = out[(a, C[sink])]
                p[asc] = p.get(asc, 0) + c
    return out


def U(m):
    n = len(m); out = [dict() for _ in range(n)]
    for (sink, asc, s) in unique_sink_orientations(m):
        out[sink][asc] = out[sink].get(asc, 0) + 1
    return out


# ---- the partial traces P_{r,v} -----------------------------------------------------------------------------------

def P_rv(A, r, v):
    n = len(next(iter(A))); e = tuple(range(r)); tot = {}
    for d in H.coset_reps(n, r):
        I = d[:r]
        if v not in I:
            continue
        blk = H.levi_blocks(H.times_T(A, d), r).get(d, {})
        val = {}
        for (y2, y1), p in blk.items():
            lam = dict(H.Phi_T(r, 0, e, y2))
            val = H.padd(val, H.pmul(p, lam), (-1) ** H.L(y1))
        tot = H.padd(tot, H.pmul({I.index(v): 1}, val))
    return clean(tot)


def symuni(p, twice_centre):
    if not p:
        return True
    lo, hi = min(p), max(p)
    c = [p.get(k, 0) for k in range(lo, hi + 1)]
    k = c.index(max(c))
    return (lo + hi == twice_centre and c == c[::-1] and min(c) > 0
            and all(c[j] <= c[j + 1] for j in range(k)) and all(c[j] >= c[j + 1] for j in range(k, len(c) - 1)))


def unimodal(p):
    if not p:
        return True
    lo, hi = min(p), max(p)
    c = [p.get(k, 0) for k in range(lo, hi + 1)]
    k = c.index(max(c))
    return min(c) > 0 and all(c[j] <= c[j + 1] for j in range(k)) and all(c[j] >= c[j + 1] for j in range(k, len(c) - 1))


# ---- checks -------------------------------------------------------------------------------------------------------

def check_vertex_partial(nmax):
    for n in range(1, min(nmax, 4) + 1):
        e = tuple(range(n))
        for x in itertools.permutations(range(n)):
            Tx = H.T(x)
            for v in range(n):
                P = {r: P_rv(Tx, r, v) for r in range(1, n + 1)}
                for a in range(1, n + 1):
                    tot = {}
                    for r in range(a, n + 1):
                        tot = H.padd(tot, P[r], (-1) ** (r - a))
                    assert clean(tot) == clean(dict(H.Phi_T(a, v, e, x))), ('partial traces at every vertex', x, v, a)
        print(f'  n = {n}: Phi^(a)_v = sum_r (-1)^(r-a) P_(r,v) on every T_x, every v and a')


def check_smooth(nmax):
    for n in range(2, nmax + 1):
        e = tuple(range(n))
        pieces = None
        if 3 <= n <= 5:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, 'p1.pkl')
                subprocess.run([sys.executable, 'pieces_char_k.py', '1', str(n), out], cwd=os.path.join(here, 'hook_chain'),
                               check=True, stdout=subprocess.DEVNULL,
                               env=dict(os.environ, PYTHONPATH=os.pathsep.join(
                                   [here, os.path.join(here, '..'), os.environ.get('PYTHONPATH', '')])))
                pieces = pickle.load(open(out, 'rb'))['h']
        tr = H.Traces(n) if n <= 5 else None
        table = {}
        for m in hessenberg(n):
            key = tuple(sorted((k, tuple(sorted(clean(p).items()))) for k, p in theorem_values(m).items()))
            table.setdefault(key, []).append(m)
        by_graph = {}
        ns = nblk = nsing = 0
        for w in itertools.permutations(range(n)):
            m = graph_m(w); Kw = H.K(w); E = edges(m)
            winv = tuple(sorted(range(n), key=lambda x: w[x]))
            assert graph_m(winv) == m
            assert len(E) >= H.L(w) and (len(E) == H.L(w)) == smooth(w), ('edges and smoothness', w)
            vals = {(a, i): clean(H.Phi(a, i, e, Kw)) for a in range(1, n + 1) for i in range(n)}
            if smooth(w):
                ns += 1
                pred = theorem_values(m)
                assert all(vals[k] == clean(pred[k]) for k in vals), ('Theorem, parts (3), (4)', w, m)
                Um = U(m)
                dminus = [sum(1 for (j, k) in E if k == kk) for kk in range(n)]
                prod = {0: 1}
                for k in range(1, n):
                    prod = H.pmul(prod, qint(dminus[k]))
                prod = clean(prod)
                assert (not prod) == (not connected(m))
                for i in range(n):
                    assert vals[(n, i)] == clean(Um[i]) == clean(H.pmul({i: 1}, prod)), ('Theorem 12.2(1), Corollary 12.3(2)', w, i)
                if connected(m):
                    for a in range(1, n + 1):
                        assert symuni(vals[(a, 0)], len(E) - a + 1) and symuni(vals[(a, n - 1)], len(E) + a - 1), \
                            ('Corollary 12.3(3)', w, a)
                if n <= 5:
                    # Lemma 3.5, Theorem 12.2(2), P in N[q], Remark 12.4(2)
                    for r in range(1, n + 1):
                        for d in H.coset_reps(n, r):
                            I, Ic = d[:r], d[r:]
                            blk = H.in_KL_basis_levi(H.levi_blocks(H.times_T(Kw, d), r).get(d, {}), r, n - r)
                            assert len(blk) == 1
                            (uI, uIc), p = next(iter(blk.items()))
                            gamma = sum(1 for (j, k) in E if j in Ic and k in I)
                            assert p == {gamma: 1} and smooth(uI) and smooth(uIc), ('Lemma', w, I)
                            assert graph_m(uI) == induced_m(m, I) and (not Ic or graph_m(uIc) == induced_m(m, Ic)), ('Lemma, graphs', w, I)
                            nblk += 1
                        for i in range(n):
                            want = {}
                            for d in H.coset_reps(n, r):
                                I, Ic = d[:r], d[r:]
                                if i not in I or any((j, k) in E for j in Ic for k in Ic):
                                    continue
                                gamma = sum(1 for (j, k) in E if j in Ic and k in I)
                                want = H.padd(want, H.pmul({gamma: 1}, U(induced_m(m, I))[I.index(i)]))
                            got = P_rv(Kw, r, i)
                            assert got == clean(want) and all(c > 0 for c in got.values()), ('Theorem 12.2(2)', w, r, i)
                    u = H.in_KL_basis(H.restrict(H.pr(Kw)), n - 1)
                    assert len(u) == 1 and next(iter(u.values())) == {0: 1}, ('Remark 12.4(2), pr', w)
                    uu = next(iter(u))
                    assert smooth(uu) and graph_m(uu) == induced_m(m, tuple(range(n - 1))) and H.L(w) - H.L(uu) == dminus[n - 1]
                    par = {x: clean(p) for x, p in H.partial(Kw).items() if clean(p)}
                    want = {x + (n - 1,): clean(H.pmul(p, qint(dminus[n - 1]))) for x, p in H.K(uu).items()} if dminus[n - 1] else {}
                    assert par == want, ('Remark 12.4(2), partial', w)
                    # Corollary 12.3(1): Ch_w (through the monomial characters) and the pieces; (4)
                    ch = tuple((lam, tuple(sorted(clean(tr.phi(lam, Kw)).items()))) for lam in tr.parts)
                    by_graph.setdefault(m, []).append((ch, pieces[H.show(w)] if pieces else None))
                    if connected(m):
                        for a in range(1, n + 1):
                            tot = {}
                            for i in range(n):
                                tot = H.padd(tot, pred[(a, i)])
                            lam = (a,) + (1,) * (n - a)
                            assert clean(tot) == clean(tr.phi(lam, Kw)) or a == 1, ('Corollary 12.3(4)', w, a)
            else:
                key = tuple(sorted((k, tuple(sorted(p.items()))) for k, p in vals.items()))
                nonzero = any(p for (a, i), p in vals.items() if a >= 2)
                assert not (nonzero and key in table), ('Remark 12.4(3): a Hessenberg graph matches a singular w', w)
                if connected(m):
                    tot = {}
                    for i in range(n):
                        tot = H.padd(tot, vals[(n, i)])
                    sumU = {}
                    for p in U(m):
                        sumU = H.padd(sumU, p)
                    assert clean(tot) != clean(sumU), ('Remark 12.4(3)', w)
                    nsing += 1
        for m, L in by_graph.items():
            assert all(x == L[0] for x in L), ('Corollary 12.3(1)', m)
        msg = f'  n = {n}: Theorem 12.2(1), (3), (4) and Corollary 12.3(2), (3) at all {ns} smooth w; Remark 12.4(3) at {nsing} singular w with connected graph'
        if n <= 5:
            msg += f'; Lemma 3.5 at {nblk} diagonal entries, Theorem 12.2(2), Remark 12.4(2), Corollary 12.3(1), (4)'
        print(msg)
        sys.stdout.flush()


def check_example(scan):
    e4 = tuple(range(4))
    def row(w, a):
        return [H.pstr(clean(H.Phi(a, i, tuple(range(len(w))), H.K(w)))) for i in range(len(w))]
    for w in [(1, 2, 3, 0), (3, 0, 1, 2)]:
        assert smooth(w) and graph_m(w) == (2, 3, 4, 4)
        assert row(w, 4) == ['1', 'q', 'q^2', 'q^3'] and row(w, 3) == ['0', 'q', 'q^2', '0'] and row(w, 2) == ['0'] * 4
    assert codominant((2, 3, 4, 4)) == (1, 2, 3, 0) and (3, 0, 1, 2) not in {codominant(m) for m in hessenberg(4)}
    assert sorted(o[:2] for o in unique_sink_orientations((2, 3, 4, 4))) == [(0, 0), (1, 1), (2, 2), (3, 3)]
    w = (2, 3, 0, 1)
    assert not smooth(w) and H.L(w) == 4 and graph_m(w) == (3, 4, 4, 4) and len(edges((3, 4, 4, 4))) == 5
    f4 = qint(4); one_q = {0: 1, 1: 1}
    tot = {}
    for p in U((3, 4, 4, 4)):
        tot = H.padd(tot, p)
    assert clean(tot) == clean(H.pmul(f4, H.pmul(one_q, one_q)))
    val = {}
    for i in range(4):
        val = H.padd(val, H.Phi(4, i, e4, H.K(w)))
    assert clean(val) == clean(H.pmul(f4, one_q))
    m = (3, 4, 4, 5, 5); w = codominant(m)
    assert H.show(w) == '34251' and [(j + 1, k + 1) for j, k in edges(m)] == [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 5)]
    assert row(w, 5) == ['1 + 2q + q^2', 'q + 2q^2 + q^3', 'q^2 + 2q^3 + q^4', 'q^3 + 2q^4 + q^5', 'q^4 + 2q^5 + q^6']
    assert row(w, 4) == ['q + q^2', '2q^2 + q^3', '2q^3 + q^4', 'q^3 + 2q^4 + q^5', '0']
    assert all(row(w, a) == ['0'] * 5 for a in (2, 3))
    print('  Example: 2341, 4123, 3412 and the Hessenberg function (3,4,4,5,5)')
    # unimodality of every vertex value at codominant w, from Theorem 12.2(2) and the partial traces
    for n in range(2, scan + 1):
        cnt = 0
        for m in hessenberg(n):
            if not connected(m):
                continue
            E = edges(m); Eset = set(E); R = {}
            for r in range(1, n + 1):
                for I in itertools.combinations(range(n), r):
                    Ic = [x for x in range(n) if x not in I]
                    if any((j, k) in Eset for j in Ic for k in Ic):
                        continue
                    mI = induced_m(m, I)
                    if not connected(mI):
                        continue
                    prod = {sum(1 for (j, k) in E if j in Ic and k in I): 1}
                    for k in range(1, r):
                        prod = H.pmul(prod, qint(sum(1 for j in range(k) if mI[j] > k)))
                    for rk, i in enumerate(I):
                        R[(r, i)] = H.padd(R.get((r, i), {}), H.pmul({rk: 1}, prod))
            for a in range(2, n + 1):
                for i in range(n):
                    p = {}
                    for r in range(a, n + 1):
                        p = H.padd(p, R.get((r, i), {}), (-1) ** (r - a))
                    p = clean(p)
                    assert unimodal(p), ('unimodality', m, a, i, p)
                    cnt += bool(p)
        print(f'  n = {n}: all {cnt} non-zero vertex values at codominant w with connected graph are unimodal')
        sys.stdout.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmax', type=int, default=6)
    ap.add_argument('--scan', type=int, default=10)
    args = ap.parse_args()
    print('Propositions 5.5 and 12.1(1) (partial traces at every vertex)')
    check_vertex_partial(args.nmax)
    print('Lemma 3.5, Theorem 12.2, Corollary 12.3, Remark 12.4')
    check_smooth(args.nmax)
    print('Example 12.A')
    check_example(args.scan)
    print('all checks passed')
