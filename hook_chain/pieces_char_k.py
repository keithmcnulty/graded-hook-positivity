"""The multiplicities M_c(w) of Theorem 7.13(1) at depth R, as graded characters, for every w in S_nn, nn <= n.

For each ambient nn = R, .., n: stalk characters St_w(m, kappa) in Lambda_{nn-m}[q] from dl_recursion_k.counts(char=True);
IC stalk characters I_{Z,c} in Lambda_{m - m_c}[q] of each support (Lemma 7.11), computed in the ambient group S_m where
its top class first appears and reused afterwards (Theorem 7.13(2)); multiplicities M_Z(w) in Lambda_{nn-m}[q] by peeling.
Checks printed: zero remainder, palindromy (Proposition 7.14(2)), Schur-positivity and h-positivity in every degree.
Output OUT.pkl: {'M': {nn: {w: {support: {rho: [coefficients in q, as strings]}}}} (p-basis), 'dim': {support: dim},
                 'h': {w: {support: {degree: {mu: coeff}}}} for nn = n}.  Supports are named 'm:c' with c the
                 canonical permutation of the class (the c of the paper).
Usage: pieces_char_k.py R n OUT.pkl

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, pickle
from fractions import Fraction
import numpy as np
R = int(sys.argv[1]); n = int(sys.argv[2]); OUT = sys.argv[3]
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path[:0] = [_HERE, _os.path.dirname(_HERE)]
from monimm.kl_fast import FastKL
from dl_recursion import partitions, zee, length as plen
from dl_recursion_k import counts, class_minima
# the Lambda[q] arithmetic and the basis changes of pieces_char.py (imported without running its main loop)
src = open(_os.path.join(_HERE, 'pieces_char.py')).read()
ns = dict(Fraction=Fraction, partitions=partitions, zee=zee, sp=__import__('sympy'),
          kostka=__import__('monimm.ordering', fromlist=['kostka']).kostka)
exec(compile(src[src.index('# ---- Lambda[q]'):src.index('ICs = {}')], 'pieces_char_part', 'exec'), ns)
trim, padd, pmul, ladd, lmul, lsplit, ldeg, lstr, to_h, h_to_s = (ns[k] for k in
    ('trim', 'padd', 'pmul', 'ladd', 'lmul', 'lsplit', 'ldeg', 'lstr', 'to_h', 'h_to_s'))
S = lambda v: ''.join(str(x + 1) for x in v); sname = lambda k: f'{k[0]}:{S(k[1])}'
ICs = {}; SUP = {}; DIM = {}; MALL = {}; HOUT = {}

def ambient(nn, final):
    N = counts(nn, R, char=True)
    strata = sorted({k for d in N.values() for k in d})
    for (m, c) in strata:
        if (m, c) not in DIM:
            L = {plen(x) for x in class_minima(m, R)[c]}; assert len(L) == 1; DIM[m, c] = L.pop()
    dim = DIM
    cols = [(c, rho) for c in strata for rho in partitions(nn - c[0])]; cidx = {x: i for i, x in enumerate(cols)}
    F = FastKL(nn); T = F.tables; E = (nn - R) * (nn - R - 1) // 2 + 1; D = F.polys.shape[1]
    Narr = np.zeros((T.N, len(cols) * E))
    for v, d in N.items():
        for c, t in d.items():
            for rho, pol in t.items(): Narr[T.rank[v], cidx[c, rho] * E: cidx[c, rho] * E + len(pol)] = pol
    perms = T.perms; length = {w: int(T.length[T.rank[w]]) for w in perms}; Stc = {}
    for w in perms:
        rw = T.rank[w]; a, m = F.start[rw], F.size[rw]
        Mx = (F.polys[F.pid[a:a + m]].astype(np.float64).T @ Narr[F.below[a:a + m]]).reshape(D, len(cols), E)
        out = np.zeros((len(cols), D + E))
        for d in range(D): out[:, d:d + E] += Mx[d]
        st = {}
        for (c, rho), i in cidx.items():
            if out[i].any(): st.setdefault(c, {})[rho] = trim([Fraction(int(round(x)), zee(rho)) for x in out[i]])
        Stc[w] = st
    supp = {w: frozenset(Stc[w]) for w in perms}
    images = sorted(set(supp.values()), key=lambda Z: (-max(dim[i] for i in Z), -len(Z), sorted(Z)))
    top = {Z: max(Z, key=lambda i: dim[i]) for Z in images}; viol = []
    for Z in sorted(images, key=lambda Z: dim[top[Z]]):
        t = top[Z]
        if t in SUP:
            assert SUP[t] == Z, ('an image changes with n', sname(t)); continue
        assert t[0] == nn, ('new support whose top class does not fill the ambient space', sname(t))
        gens = [w for w in perms if supp[w] == Z and ldeg(Stc[w][t]) == 0]
        assert gens, ('no generically finite generator', sname(t))
        u = min(gens, key=lambda w: (Stc[w][t][()][0], length[w], w)); c0 = Stc[u][t][()][0]
        ic = {t: {(): [Fraction(1)]}}; mult = {}
        subs = [Zp for Zp in images if Zp < Z]
        for i in sorted(Z - {t}, key=lambda i: -dim[i]):
            r = Stc[u].get(i, {})
            for Zp in subs:
                if Zp in mult and i in Zp: r = ladd(r, lmul(mult[Zp], ICs[top[Zp]][i]), -1)
            Zi = [Zp for Zp in subs if top[Zp] == i]; cod = dim[t] - dim[i]
            if Zi:
                sp_ = lsplit(r, cod)
                if sp_ is None: viol.append((sname(t), sname(i), 'degree > codim')); sp_ = (r, {})
                r, mult[Zi[0]] = sp_
            ic[i] = {rho: [x / c0 for x in c] for rho, c in r.items()}
            if 2 * ldeg(ic[i]) >= cod and ic[i]: viol.append((sname(t), sname(i), lstr(ic[i]), f'codim {cod}'))
        ICs[t] = ic; SUP[t] = Z
    bad = []; not_h = []; not_s = []; nsum = 0; MALL[nn] = {}
    order = sorted(images, key=lambda Z: -dim[top[Z]])
    for w in perms:
        rem = dict(Stc[w]); out = {}
        for Z in order:
            t = top[Z]
            if not Z <= supp[w] or not rem.get(t): continue
            M = rem[t]; k = nn - t[0]; nsum += 1; out[sname(t)] = M
            for i in Z: rem[i] = ladd(rem.get(i, {}), lmul(M, ICs[t][i]), -1)
            cen = length[w] - dim[t]
            if ldeg(M) > cen: bad.append((S(w), sname(t), f'degree > {cen}'))
            elif any([c[cen - j] if 0 <= cen - j < len(c) else 0 for j in range(cen + 1)] != list(c) + [0] * (cen + 1 - len(c)) for c in M.values()):
                bad.append((S(w), sname(t), 'not palindromic'))
            h = to_h(M, k)
            for d, hd in h.items():
                if any(c < 0 or c.denominator != 1 for c in h_to_s(hd, k).values()): not_s.append((S(w), sname(t), d))
                if any(c < 0 for c in hd.values()): not_h.append((S(w), sname(t), d, hd))
            if final: HOUT.setdefault(S(w), {})[sname(t)] = {d: {mu: str(c) for mu, c in hd.items()} for d, hd in h.items()}
        if any(rem.values()): bad.append((S(w), 'remainder'))
        MALL[nn][S(w)] = {z: {rho: [str(x) for x in c] for rho, c in M.items()} for z, M in out.items()}
    print(f'R = {R}, ambient n = {nn}: {len(strata)} classes, {len(images)} images, IC violations {len(viol)}; {nsum} summands; '
          f'failures {len(bad)}; (summand, degree) not Schur-positive {len(not_s)}, not h-positive {len(not_h)}', flush=True)
    for b in (viol + bad + not_h)[:6]: print('    ', str(b)[:300])

for nn in range(R, n + 1): ambient(nn, nn == n)
ICH = {sname(t): {sname(i): {d: {mu: str(c) for mu, c in hd.items()} for d, hd in to_h(x, t[0] - i[0]).items()} for i, x in ic.items() if x}
       for t, ic in ICs.items()}                               # IC stalk characters I_{Z,c}, h basis (used by stalk_two_part.py)
pickle.dump(dict(M=MALL, dim={sname(k): d for k, d in DIM.items()}, h=HOUT, IC=ICH), open(OUT, 'wb'))
