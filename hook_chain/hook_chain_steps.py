"""The terms of the hook formula (16) (Theorem 7.20), and Proposition 7.19.

Notation: depth-k supports Z (span m), multiplicities M^(k)_Z(w) in Lambda_{n-m}[q], transition characters
B_{Z -> Z'} in Lambda_{m-m'}[q] (Z of depth k+1, Z' of depth k). Let id_k = 'k:12..k' be the depth-k support of the
torus-fixed flags; id_0 = point, B_{Z -> id_0} := [m]_q h_m. Telescoping Proposition 7.14(3) gives (16):

    c_{(a,1^b),w}(q) = sum_{k=0}^{b} sum_{Z of depth k+1} [h_{(a,1^{m-k-a})}] B_{Z -> id_k}(q) * <M^(k+1)_Z(w), e_{n-m}>(q),

with first factor beta_c(q) and second factor varsigma_c(w)(q) (Z = 'm:c').
TESTS printed: (16) against the hook values of hooks_table.py (computed independently from class polynomials); every
term in N[q], symmetric about l(w)/2 and unimodal; Proposition 7.19 (the transition characters into id_k are
multiples of the trivial character); every support has a generator with small LIS (Proposition 7.15).
With HOOK_TERMS=path in the environment, every term is also written to path as one JSON object per line.
Usage: hook_chain_steps.py n hooks_n.npz K1.pkl K2.pkl .. KR.pkl   (transition pickles K{k}_stepchar.pkl beside them)

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, pickle, os, json
_DUMP = open(os.environ['HOOK_TERMS'], 'w') if os.environ.get('HOOK_TERMS') else None
from fractions import Fraction
import numpy as np
n = int(sys.argv[1]); H = np.load(sys.argv[2], allow_pickle=True); Ks = [pickle.load(open(f, 'rb')) for f in sys.argv[3:]]
Bs = [None] + [pickle.load(open(f.replace('.pkl', '_stepchar.pkl'), 'rb')) for f in sys.argv[4:]]     # Bs[k]: depth k+1 -> k
span = lambda z: int(z.split(':')[0]); idk = lambda k: f"{k}:{''.join(map(str, range(1, k + 1)))}"
sgn = lambda r: (-1) ** (sum(r) - len(r)); trim = lambda p: p[:max((i + 1 for i, x in enumerate(p) if x), default=0)]
hook = lambda a, m: (a,) + (1,) * (m - a)
def pm(p, q):
    out = [0] * (len(p) + len(q) - 1) if p and q else []
    for i, x in enumerate(p):
        for j, y in enumerate(q): out[i + j] += x * y
    return out
pa = lambda p, q: trim([(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(max(len(p), len(q)))])
def sym_uni(p):
    nz = [i for i, x in enumerate(p) if x]; c = p[nz[0]:nz[-1] + 1]; up = True; uni = True
    for x, y in zip(c, c[1:]):
        if y > x and not up: uni = False
        if y < x: up = False
    return c == c[::-1] and uni and all(x >= 0 and Fraction(x).denominator == 1 for x in c), nz[0] + nz[-1]
hc = lambda h, mu: trim([Fraction(h.get(d, {}).get(mu, 0)) for d in range(max(h) + 1)]) if h else []
esign = lambda mz: trim([sum(sgn(r) * Fraction(c[i]) for r, c in mz.items() if i < len(c)) for i in range(max(len(c) for c in mz.values()))])

# (I): the step characters into id_k
for k in range(1, len(Ks)):
    into = {Z: h for (Z, Zp), h in Bs[k].items() if Zp == idk(k)}
    nontriv = [Z for Z, h in into.items() if any(len(mu) > 1 for hd in h.values() for mu in hd)]
    other = sum(1 for (Z, Zp), h in Bs[k].items() if Zp != idk(k) and any(len(mu) > 1 for hd in h.values() for mu in hd))
    bad = [Z for Z, h in into.items() if not sym_uni(hc(h, (span(Z) - k,)))[0]] if not nontriv else '-'
    print(f'step {k + 1} -> {k}: {len(into)} step characters into {idk(k)}, not trivial: {len(nontriv)} (non-trivial ones into other supports: {other});'
          f' beta_Z not symmetric unimodal: {len(bad)}')

# (T)
perms = [''.join(str(int(x) + (0 if H['perms'].min() else 1)) for x in p) for p in H['perms']]; idx = {w: i for i, w in enumerate(perms)}
parts = [eval(s) for s in H['parts']]; L = H['length']; R = len(Ks)
for b in range(0, R):
    a = n - b; row = parts.index(hook(a, n)); fails = 0; terms = badterms = 0
    for w in Ks[0]['M'][n]:
        tot = []; lw = int(L[idx[w]])
        for k in range(0, b + 1):
            for Z, mz in Ks[k]['M'][n][w].items():
                m = span(Z)
                if m - k < a: continue
                if k == 0: first = [1] * a if m == a else []
                else: first = hc(Bs[k].get((Z, idk(k)), {}), hook(a, m - k))
                if not first: continue
                t = pm(first, esign(mz))
                if t:
                    ok, c = sym_uni(t); terms += 1; badterms += not (ok and c == lw)
                    if _DUMP: _DUMP.write(json.dumps(dict(n=n, a=a, b=b, w=w, k=k, Z=Z, beta=[str(x) for x in first], varsigma=[str(x) for x in esign(mz)], term=[str(x) for x in t])) + '\n')
                    tot = pa(tot, t)
        fails += trim([int(v) for v in H['C'][row, idx[w]]]) != [int(v) for v in tot]
    print(f'hook ({a},1^{b}): (T) fails at {fails} of {len(Ks[0]["M"][n])} w; {terms} non-zero terms, not (N[q], symmetric about l(w)/2, unimodal): {badterms}')

# (G): every depth-R support of span m occurs in some w in S_m with LIS(w) <= R.  With Haiman's cell lemma (s_mu in Ch_w
# only if l(mu) <= LIS(w)) and Ch_w >= A_{id_k} * B_{Z -> id_k} * M_Z(w) (all factors genuine characters, A_{id_k} = h_{1^k}
# contains s_{1^k}), this forces l(mu) <= R - k = 1 for every s_mu in B_{Z -> id_k}: hypothesis (I).
def lis(w):
    t = []
    import bisect
    for x in w:
        i = bisect.bisect_left(t, x)
        if i == len(t): t.append(x)
        else: t[i] = x
    return len(t)
for R, K in enumerate(Ks, 1):
    sup = {}
    for m, Mm in K['M'].items():
        for w, x in Mm.items():
            for Z in x:
                if span(Z) == m: sup[Z] = min(sup.get(Z, 99), lis([int(c) for c in w]))
    print(f'depth {R}: {len(sup)} supports of span <= {n}; with no generator of LIS <= {R}: {sum(v > R for v in sup.values())}')
