"""The transition characters B_{c -> c'} of Theorem 7.13(2) between depths R and R - 1 (Proposition 7.14(3)).

K3, K2 = outputs of pieces_char_k.py for depths R, R - 1 and the same n. For a depth-R support Z of span m and a
depth-(R-1) support Z' of span m' <= m, B_{Z -> Z'} in Lambda_{m-m'}[q] is computed in the ambient group S_m from a
generator u of Z (M_Z(u) a constant, all other depth-R summands of u smaller):
    B_{Z -> Z'} = ( M'_{Z'}(u) - sum_{Y != Z} B_{Y -> Z'} * M_Y(u) ) / M_Z(u),
and then the identity M'_{Z'}(w) = sum_Z B_{Z -> Z'} * M_Z(w) of Proposition 7.14(3) (products = induction products) is
TESTED for every w of every ambient group m <= nn <= n. Reported: failures; the B that are not h-positive in some degree;
the B that are not multiples of the trivial character, with their h-expansions. Writes K3_stepchar.pkl beside K3.
Usage: step_char.py n K3.pkl K2.pkl

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, pickle
from fractions import Fraction
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path[:0] = [_HERE, _os.path.dirname(_HERE)]
from dl_recursion import partitions, zee
n = int(sys.argv[1]); K3 = pickle.load(open(sys.argv[2], 'rb')); K2 = pickle.load(open(sys.argv[3], 'rb'))
src = open(_os.path.join(_HERE, 'pieces_char.py')).read()
ns = dict(Fraction=Fraction, partitions=partitions, zee=zee, sp=__import__('sympy'),
          kostka=__import__('monimm.ordering', fromlist=['kostka']).kostka)
exec(compile(src[src.index('# ---- Lambda[q]'):src.index('ICs = {}')], 'pieces_char_part', 'exec'), ns)
ladd, lmul, to_h, ldeg = ns['ladd'], ns['lmul'], ns['to_h'], ns['ldeg']
load = lambda M: {z: {rho: [Fraction(x) for x in c] for rho, c in m.items()} for z, m in M.items()}
span = lambda z: int(z.split(':')[0]); d3 = K3['dim']; B = {}; fails = 0; tests = 0
for nn in range(min(K3["M"]), n + 1):
    M3 = {w: load(x) for w, x in K3['M'][nn].items()}; M2 = {w: load(x) for w, x in K2['M'][nn].items()}
    new = sorted({z for x in M3.values() for z in x if span(z) == nn}, key=lambda z: d3[z])
    targets = sorted({z for x in M2.values() for z in x})
    for Z in new:
        gens = [w for w in M3 if Z in M3[w] and all(d3[Y] < d3[Z] for Y in M3[w] if Y != Z) and len(M3[w][Z][()]) == 1]
        assert gens, ('no generator with a constant multiplicity', Z)
        u = min(gens, key=lambda w: (M3[w][Z][()][0], w)); c0 = M3[u][Z][()][0]
        for Zp in targets:
            r = M2[u].get(Zp, {})
            for Y, x in M3[u].items():
                if Y != Z and (Y, Zp) in B: r = ladd(r, lmul(B[Y, Zp], x), -1)
            if r: B[Z, Zp] = {rho: [y / c0 for y in c] for rho, c in r.items()}
    for w in M3:
        for Zp in targets:
            r = M2[w].get(Zp, {})
            for Y, x in M3[w].items():
                if (Y, Zp) in B: r = ladd(r, lmul(B[Y, Zp], x), -1)
            tests += 1; fails += bool(r)
print(f'n <= {n}: {len(B)} non-zero step characters; identity tested on {tests} (w, Z\'), failing: {fails}')
neg = []; nontriv = []; H = {}
for (Z, Zp), b in sorted(B.items()):
    k = span(Z) - span(Zp); h = to_h(b, k); H[Z, Zp] = h
    if any(c < 0 or c.denominator != 1 for hd in h.values() for c in hd.values()): neg.append((Z, Zp, h))
    if any(len(mu) > 1 for hd in h.values() for mu in hd): nontriv.append((Z, Zp, h))
fmt = lambda h: ' + '.join(f"q^{d}(" + ' + '.join(f"{c}h{''.join(map(str, mu)) or '0'}" for mu, c in sorted(hd.items(), reverse=True)) + ')' for d, hd in sorted(h.items()))
print(f'step characters not h-positive (in N) in some degree: {len(neg)};  not multiples of a trivial character: {len(nontriv)}')
for Z, Zp, h in neg[:10]: print('   NOT h-positive:', Z, '->', Zp, fmt(h))
from collections import Counter
print('non-trivial ones by (span of Z, span of Z\'):', dict(Counter((span(Z), span(Zp)) for Z, Zp, h in nontriv)))
print('all entries by (span of Z, span of Z\'):      ', dict(Counter((span(Z), span(Zp)) for Z, Zp in B)))
for Z, Zp, h in nontriv[:40]: print('   ', Z, '->', Zp, ':', fmt(h))
pickle.dump({k: {d: {mu: str(c) for mu, c in hd.items()} for d, hd in h.items()} for k, h in H.items()}, open(sys.argv[2].replace('.pkl', '_stepchar.pkl'), 'wb'))
