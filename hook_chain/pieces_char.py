"""Shared routines for the decomposition of Theorem 7.13 at depth two (symmetric functions over Z[q], IC stalk
characters, peeling); pieces_char_k.py and step_char.py import its middle part
(from the Lambda[q] section marker to the start of the IC computation) by source slicing.

Setting. X is split on U = C[X]P (dim m) and has Frobenius type rho |- n - m on V/U. The trace of Frobenius on the stalk
of Pi_{2*} IC(Y_w) at a point of the stratum (m, kappa) is
    St_w(m, kappa)(rho) = sum_v P_{v,w}(q) N_v(m, kappa)(rho)(q)          (dl_recursion.counts(n, char=True)),
a class function of S_{n-m} with values in Z[q], stored by its Frobenius characteristic (p-basis).
The supports are the closures of the strata (Lemma 7.11, Corollary 7.8). A summand supported on Z (top class of span
m) with multiplicity M in Lambda_{n-m}[q] contributes M * I_{Z,i} to the stalk on a stratum i of Z, where the IC stalk
character I_{Z,i} in Lambda_{m - m_i}[q] does not depend on n (Theorem 7.13(2): independence of the ambient rank). So
I_{Z,i} is computed once in S_m, from a generator u (Proposition 7.15) with a constant top stalk, and then the
multiplicities M_Z(w) of Theorem 7.13(1) are peeled from the top for every w in S_n.
Consistency checks printed: zero remainder after peeling; every M_Z(w) palindromic about (l(w) - dim Z)/2
(Proposition 7.14(2)); Schur-positive in every degree (Proposition 7.14(1)); h-positivity.
Standalone usage: pieces_char.py n STRATA.pkl OUT.pkl [DIR w ...]  (the optional comparison with point-count tables at
n = 5 needs tables that are not part of this supplement).

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, pickle, itertools, os
from fractions import Fraction
import numpy as np
import sympy as sp
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from monimm.kl_fast import FastKL
from monimm.ordering import kostka
from dl_recursion import counts, partitions, zee

n = int(sys.argv[1]); SD = pickle.load(open(sys.argv[2], 'rb')); OUT = sys.argv[3]
extra = sys.argv[4:]; NSDIR = extra.pop(0) if extra and os.path.isdir(extra[0]) else None
S = lambda v: ''.join(str(x + 1) for x in v)
sname = lambda k: f'{k[2][0]}{k[2][1:]}/m={k[1]}/a={k[0]}'

# ---- Lambda[q]: {partition: [Fraction coefficients in q]} in the p-basis ----
def trim(c):
    c = list(c)
    while c and c[-1] == 0: c.pop()
    return c
def padd(a, b, s=1):
    m = max(len(a), len(b)); out = [Fraction(0)] * m
    for i, x in enumerate(a): out[i] += x
    for i, x in enumerate(b): out[i] += s * x
    return trim(out)
def pmul(a, b):
    if not a or not b: return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): out[i + j] += x * y
    return out
def ladd(F, G, s=1):
    out = dict(F)
    for r, c in G.items():
        t = padd(out.get(r, []), c, s)
        if t: out[r] = t
        else: out.pop(r, None)
    return out
def lmul(F, G):
    out = {}
    for r, a in F.items():
        for t, b in G.items():
            tau = tuple(sorted(r + t, reverse=True)); c = padd(out.get(tau, []), pmul(a, b))
            if c: out[tau] = c
            else: out.pop(tau, None)
    return out
def lsplit(F, c):
    """coefficientwise: the part of degree >= c/2 mirrored about c/2 (a multiplicity), and the rest; None if degree > c"""
    M = {}; R = {}
    for r, x in F.items():
        m = [Fraction(0)] * (c + 1)
        for j, y in enumerate(x):
            if 2 * j > c:
                if j > c: return None
                m[j] = y; m[c - j] = y
            elif 2 * j == c: m[j] = y
        rest = padd(x, m, -1)
        if trim(m): M[r] = trim(m)
        if rest: R[r] = rest
    return R, M
ldeg = lambda F: max((len(c) - 1 for c in F.values()), default=-1)
def lstr(F):
    ps = lambda c: '+'.join((f'{x}' if i == 0 else (('' if x == 1 else f'{x}') + ('q' if i == 1 else f'q^{i}'))) for i, x in enumerate(c) if x != 0)
    return ' + '.join(f"({ps(c)})p{''.join(map(str, r)) or '0'}" for r, c in sorted(F.items())) or '0'

# ---- bases: p -> h and h -> s, degree by degree ----
_tr = {}
def to_h(F, k):
    """{degree: {mu: coefficient of h_mu}} of F in Lambda_k[q]"""
    if k not in _tr:
        P = partitions(k); hk = lambda j: {r: [Fraction(1, zee(r))] for r in partitions(j)}
        rows = []
        for mu in P:
            h = {(): [Fraction(1)]}
            for x in mu: h = lmul(h, hk(x))
            rows.append([h.get(r, [Fraction(0)])[0] for r in P])
        A = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in row] for row in rows])    # h_mu = sum A[mu, rho] p_rho
        _tr[k] = (P, A.T.inv())
    P, Ainv = _tr[k]; out = {}
    for d in range(ldeg(F) + 1):
        vec = sp.Matrix([sp.Rational(F[r][d].numerator, F[r][d].denominator) if r in F and d < len(F[r]) else 0 for r in P])
        co = Ainv * vec
        if any(x != 0 for x in co): out[d] = {mu: Fraction(int(x.p), int(x.q)) for mu, x in zip(P, co) if x != 0}
    return out
def h_to_s(hd, k):
    out = {}
    for mu, c in hd.items():
        for lam in partitions(k):
            kk = kostka(lam, mu)
            if kk: out[lam] = out.get(lam, 0) + kk * c
    return {l: c for l, c in out.items() if c}

ICs = {}          # support (its top stratum key) -> {stratum key: I in Lambda_{m - m_i}[q]}
SUP = {}          # support (top stratum key) -> frozenset of stratum keys
BZ = {}           # (support, a) -> B_(Z,a) in Lambda_(m - a) (q = 1), the step to depth one, see `ambient`
AZ = {}           # support (top stratum key) -> A_Z in Lambda_m (q = 1), see `ambient`
def ambient(nn, final):
    strata = sorted([k for k in SD if k[1] <= nn], key=lambda k: (-SD[k]['dim'], -k[0], -k[1], str(k[2])))
    dim = {k: SD[k]['dim'] for k in strata}
    N = counts(nn, char=True)
    classes = sorted({(k[1], k[2]) for k in strata})
    assert {c for d in N.values() for c in d} <= set(classes), 'a class of the recursion has no stratum'
    cols = [(c, rho) for c in classes for rho in partitions(nn - c[0])]; cidx = {x: i for i, x in enumerate(cols)}
    F = FastKL(nn); T = F.tables; E = (nn - 2) * (nn - 3) // 2 + 1; D = F.polys.shape[1]
    Narr = np.zeros((T.N, len(cols) * E))
    for v, d in N.items():
        for c, t in d.items():
            for rho, pol in t.items(): Narr[T.rank[v], cidx[c, rho] * E: cidx[c, rho] * E + len(pol)] = pol
    perms = T.perms; length = {w: int(T.length[T.rank[w]]) for w in perms}
    Stc = {}
    for w in perms:
        rw = T.rank[w]; a, m = F.start[rw], F.size[rw]
        M = (F.polys[F.pid[a:a + m]].astype(np.float64).T @ Narr[F.below[a:a + m]]).reshape(D, len(cols), E)
        out = np.zeros((len(cols), D + E))
        for d in range(D): out[:, d:d + E] += M[d]
        st = {}
        for (c, rho), i in cidx.items():
            if out[i].any(): st.setdefault(c, {})[rho] = trim([Fraction(int(round(x)), zee(rho)) for x in out[i]])
        Stc[w] = st
    St = lambda w, k: Stc[w].get((k[1], k[2]), {})
    supp = {w: frozenset(k for k in strata if (k[1], k[2]) in Stc[w]) for w in perms}
    images = sorted(set(supp.values()), key=lambda Z: (-max(dim[i] for i in Z), -len(Z), sorted(map(str, Z))))
    top = {Z: max(Z, key=lambda i: dim[i]) for Z in images}
    viol = []
    for Z in sorted(images, key=lambda Z: dim[top[Z]]):
        t = top[Z]
        if t in SUP:
            assert SUP[t] == Z, ('an image changes with n', sname(t))
            continue
        assert t[1] == nn, ('new support whose top class does not fill the ambient space', sname(t))
        gens = [w for w in perms if supp[w] == Z and ldeg(St(w, t)) == 0]
        assert gens, ('no generically finite generator', sname(t))
        u = min(gens, key=lambda w: (St(w, t)[()][0], length[w], w)); c0 = St(u, t)[()][0]
        ic = {t: {(): [Fraction(1)]}}; mult = {}
        subs = [Zp for Zp in images if Zp < Z]
        for i in sorted(Z - {t}, key=lambda i: -dim[i]):
            r = St(u, i)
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
    print(f'ambient n = {nn}: {len(strata)} strata, {len(images)} images, IC violations {len(viol)}', flush=True)
    for v in viol[:6]: print('   IC:', v)
    bad = []; pieces = {}; Mraw = {}; not_h1 = []; not_hq = []; not_s = []; nontriv = 0; nsum = 0
    order = sorted(images, key=lambda Z: -dim[top[Z]])
    for w in perms:
        rem = {k: St(w, k) for k in supp[w]}; out = {}; Mraw[w] = {}
        for Z in order:
            t = top[Z]
            if not Z <= supp[w] or not rem.get(t): continue
            M = rem[t]; k = nn - t[1]; nsum += 1; Mraw[w][t] = {r: [sum(c)] for r, c in M.items() if sum(c)}
            for i in Z: rem[i] = ladd(rem[i], lmul(M, ICs[t][i]), -1)
            cen = length[w] - dim[t]
            if ldeg(M) > cen: bad.append((S(w), sname(t), f'degree > {cen}', lstr(M)))
            elif any([c[cen - j] if 0 <= cen - j < len(c) else 0 for j in range(cen + 1)] != list(c) + [0] * (cen + 1 - len(c)) for c in M.values()):
                bad.append((S(w), sname(t), f'not palindromic about {cen}/2', lstr(M)))
            h = to_h(M, k); out[sname(t)] = h
            h1 = {}
            for d, hd in h.items():
                for mu, c in hd.items(): h1[mu] = h1.get(mu, 0) + c
                sd = h_to_s(hd, k)
                if any(c < 0 or c.denominator != 1 for c in sd.values()): not_s.append((S(w), sname(t), d, sd))
                if any(c < 0 for c in hd.values()): not_hq.append((S(w), sname(t), d, hd))
            if any(c < 0 for c in h1.values()): not_h1.append((S(w), sname(t), {m_: c for m_, c in h1.items() if c}))
            if any(len(mu) > 1 and c for mu, c in h1.items()): nontriv += 1
        left = {sname(i): lstr(r) for i, r in rem.items() if r}
        if left: bad.append((S(w), 'remainder', left))
        pieces[w] = out
    # ---- the total character at q = 1:  ch C'_w(1) = sum_v P_{v,w}(1) p_{type(v)} = sum_Z A_Z * M_Z(w)(1),  A_Z in Lambda_m ----
    # A_Z = the character (q = 1) of the intersection cohomology of the support in its own ambient space U; it is
    # computed from the generator of Z in S_m and then the identity is TESTED at every w of every larger ambient group.
    ch = {}
    for w in perms:
        rw = T.rank[w]; a, m = F.start[rw], F.size[rw]; c = {}
        for rv, pid in zip(F.below[a:a + m], F.pid[a:a + m]):
            r = T.parts[T.ctype[rv]]; c[r] = c.get(r, 0) + int(F.values_at_one[pid])
        ch[w] = {tuple(r): [Fraction(x)] for r, x in c.items()}
    for Z in sorted(images, key=lambda Z: dim[top[Z]]):
        t = top[Z]
        if t in AZ: continue
        u = min((w for w in perms if supp[w] == Z and ldeg(St(w, t)) == 0), key=lambda w: (St(w, t)[()][0], length[w], w))
        r = ch[u]
        for t2, M in Mraw[u].items():
            if t2 != t: r = ladd(r, lmul(AZ[t2], M), -1)
        AZ[t] = {rho: [x / Mraw[u][t][()][0] for x in c] for rho, c in r.items()}
    chbad = 0
    for w in perms:
        r = ch[w]
        for t2, M in Mraw[w].items(): r = ladd(r, lmul(AZ[t2], M), -1)
        chbad += bool(r)
    print(f"   total character: ch C'_w(1) = sum_Z A_Z * M_Z(w)(1) fails at {chbad} of {len(perms)} w", flush=True)
    # ---- the step from depth two to depth one (q = 1) ----
    # Depth-one pieces (the vertex-1 functions = Abreu-Nigro's V_1 pieces at q = 1, paper/rooted_an.tex): for a = 1..n,
    #     rho_a(w) = sum_v P_{v,w}(1) (-1)^(L - a) e_(L - a) p_nu  in Lambda_(n - a),   L = the length of the cycle of v through 1,
    # nu = the type of the other cycles.  TEST: rho_a(w) = sum_Z B_(Z,a) * M_Z(w)(1) with B_(Z,a) in Lambda_(m - a) fixed
    # by the generator of Z in S_m; and is B_(Z,a) a non-negative multiple of the trivial character h_(m - a)?
    def e_p(k):
        return {r: [Fraction((-1) ** (k - len(r)), zee(r))] for r in partitions(k)}
    rho = {}
    for w in perms:
        rw = T.rank[w]; a0, m0 = F.start[rw], F.size[rw]; acc = {}
        for rv, pid in zip(F.below[a0:a0 + m0], F.pid[a0:a0 + m0]):
            v = perms[rv]; cyc = [0]; x = v[0]
            while x != 0: cyc.append(x); x = v[x]
            L = len(cyc); rest = [i for i in range(nn) if i not in cyc]; seen = set(); nu = []
            for i in rest:
                if i in seen: continue
                k = 0; x = i
                while x not in seen: seen.add(x); x = v[x]; k += 1
                nu.append(k)
            key = (L, tuple(sorted(nu, reverse=True))); acc[key] = acc.get(key, 0) + int(F.values_at_one[pid])
        out = {}
        for (L, nu), c in acc.items():
            for a in range(1, L + 1):
                term = lmul(e_p(L - a), {nu: [Fraction((-1) ** (L - a) * c)]})
                out[a] = ladd(out.get(a, {}), term)
        rho[w] = out
    for Z in sorted(images, key=lambda Z: dim[top[Z]]):
        t = top[Z]
        if (t, 1) in BZ: continue
        u = min((w for w in perms if supp[w] == Z and ldeg(St(w, t)) == 0), key=lambda w: (St(w, t)[()][0], length[w], w))
        for a in range(1, nn + 1):
            r = rho[u].get(a, {})
            for t2, M in Mraw[u].items():
                if t2 != t and BZ.get((t2, a)): r = ladd(r, lmul(BZ[t2, a], M), -1)
            BZ[t, a] = {r_: [x / Mraw[u][t][()][0] for x in c] for r_, c in r.items()}
    rbad = 0
    for w in perms:
        for a in range(1, nn + 1):
            r = rho[w].get(a, {})
            for t2, M in Mraw[w].items():
                if BZ.get((t2, a)): r = ladd(r, lmul(BZ[t2, a], M), -1)
            rbad += bool(r)
    print(f"   depth one: rho_a(w) = sum_Z B_(Z,a) * M_Z(w)(1) fails at {rbad} of {len(perms) * nn} (w, a)", flush=True)
    if not final: return
    # B and A from the IC stalks alone:  B_(Z,a) = sum over the classes c in Z of I_(Z,c)(1) * E_c^(a),  A_Z = sum_c I_(Z,c)(1) * E_c,
    #   E_c^(a) = (-1)^(m-a) e_(m-a) for c = s(d1, d2), m = d1 + d2;   (-1)^(L1-a) e_(L1-a) p_(L2) for c = d(L1, L2), a <= L1;
    #   E_c = p_m, resp. p_(L1) p_(L2)   (the values at q = 1 of the plane counts, resp. point counts, of the open strata).
    # This is the identity rho_a(w) = sum_c E_c^(a) St_w(c)(1), which holds term by term in v, combined with the peeling.
    fbad = 0
    for t, ic in ICs.items():
        seen = {}
        for i, I in ic.items(): seen.setdefault((i[1], i[2]), {r: [sum(c)] for r, c in I.items() if sum(c)})
        for a in list(range(1, t[1] + 1)) + [0]:
            tot = {}
            for (mc, kap), I1 in seen.items():
                L = mc if kap[0] == 's' else kap[1]
                if a == 0: E = {tuple(sorted([mc] if kap[0] == 's' else [kap[1], kap[2]], reverse=True)): [Fraction(1)]}
                elif a > L: continue
                else:
                    E = {r: [(-1) ** (L - a) * c[0]] for r, c in e_p(L - a).items()}
                    if kap[0] == 'd': E = lmul(E, {(kap[2],): [Fraction(1)]})
                tot = ladd(tot, lmul(I1, E))
            fbad += bool(ladd(tot, AZ[t] if a == 0 else BZ.get((t, a), {}), -1))
    print(f'B_(Z,a) and A_Z recomputed from the IC stalk characters and the open-stratum characters: {fbad} disagree')
    nontrivB = []; negB = []
    print('multiplicities B_(Z,a) of the step to depth one, in the h-basis (support: a -> B):')
    for t in sorted(AZ, key=lambda t: (t[1], sname(t))):
        row = []
        for a in range(1, t[1] + 1):
            B = BZ.get((t, a))
            if not B: continue
            h = to_h(B, t[1] - a).get(0, {})
            if any(c < 0 or c.denominator != 1 for c in h.values()): negB.append((sname(t), a, h))
            if set(h) != {(t[1] - a,) if t[1] > a else ()}: nontrivB.append((sname(t), a, h))
            row.append(f"{a} -> " + ' + '.join(f"{c}*h{''.join(map(str, mu))}" for mu, c in sorted(h.items(), reverse=True)))
        if t[1] >= nn - 1: print(f'      {sname(t)}:  ' + ';  '.join(row))
    print(f'B_(Z,a) not in N * (h-basis): {len(negB)};  B_(Z,a) not a multiple of the trivial character h_(m-a): {len(nontrivB)}')
    for b in (negB + nontrivB)[:10]: print('     ', b)
    AH = {sname(t): to_h(A, t[1]).get(0, {}) for t, A in AZ.items()}
    notA = {z: h for z, h in AH.items() if any(c < 0 for c in h.values())}
    print(f'characters A_Z of the supports: {len(AH)}; NOT h-positive: {len(notA)}')
    for z, h in sorted(AH.items(), key=lambda t: (int(t[0].split("m=")[1][0]), t[0])):
        print(f"      A[{z}] = " + ' + '.join(f"{c}*h{''.join(map(str, mu))}" for mu, c in sorted(h.items(), reverse=True)))
    badw = sorted({b[0] for b in bad})
    print(f'n = {nn}: {nsum} summands over {len(perms)} w; w with a failure (remainder, degree, palindromy): {len(badw)}')
    for b in bad[:8]: print('   ', str(b)[:400])
    print(f'summands with a non-trivial character at q = 1: {nontriv}')
    print(f'summands with a degree that is not Schur-positive (must be 0): {len(not_s)}')
    for b in not_s[:5]: print('   ', b)
    print(f'TEST  summands NOT h-positive at q = 1: {len(not_h1)}   (w involved: {len({b[0] for b in not_h1})})')
    for b in not_h1[:12]: print('   ', b)
    print(f'TEST  (summand, degree) NOT h-positive: {len(not_hq)}   (summands involved: {len({b[:2] for b in not_hq})})')
    for b in not_hq[:12]: print('   ', b)
    ser = lambda h: {d: {mu: str(c) for mu, c in hd.items()} for d, hd in h.items()}
    pickle.dump(dict(pieces={S(w): {z: ser(h) for z, h in o.items()} for w, o in pieces.items()}, failures=bad,
                     not_h_q1=not_h1, not_h_graded=not_hq, not_schur=not_s, A=AH,
                     IC={sname(t): {sname(i): lstr(x) for i, x in ic.items()} for t, ic in ICs.items()},
                     ICh={sname(t): {sname(i): {d: {mu: str(c) for mu, c in hd.items()} for d, hd in to_h(x, t[1] - i[1]).items()}
                                     for i, x in ic.items()} for t, ic in ICs.items()},
                     B={(sname(t), a): {mu: str(c) for mu, c in to_h(B, t[1] - a).get(0, {}).items()} for (t, a), B in BZ.items() if B}),
               open(OUT, 'wb'))
    if NSDIR and nn == 5:
        hchar = pickle.load(open(f'{NSDIR}/n5_hchar.pkl', 'rb')); agree = differ = undet = 0; ex = []
        for w in perms:
            for z, h in pieces[w].items():
                kap, m_, a_ = z.split('/'); t = next(t for t in SUP if sname(t) == z)
                key = (S(w), f"{kap}, {m_}, {a_}, dim {dim[t]}")
                h1 = {}
                for hd in h.values():
                    for mu, c in hd.items(): h1[mu] = h1.get(mu, 0) + c
                h1 = {mu: c for mu, c in h1.items() if c}
                old = hchar.get(key, 'missing')
                if old is None: undet += 1
                elif old != 'missing' and {mu: Fraction(str(c)) for mu, c in old.items() if c} == h1: agree += 1
                else:
                    differ += 1
                    if len(ex) < 5: ex.append((key, old, h1))
        print(f'against n5_hchar.pkl (characters_n5.py, from F_p counts): agree {agree}, differ {differ}, undetermined there {undet}')
        for e in ex: print('   ', e)
    for ws in extra:
        w = tuple(int(c) - 1 for c in ws)
        print(f'  {ws} (length {length[w]}):')
        for z, h in pieces[w].items(): print(f'      {z}: ', {d: {"h" + "".join(map(str, mu)): str(c) for mu, c in hd.items()} for d, hd in h.items()})

for nn in range(2, n + 1): ambient(nn, nn == n)
