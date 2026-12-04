"""Reproduces the computations behind Example 7.B and Remark 7.22 (the hook formula (16) and Proposition 7.19).

What is computed, for each n (all permutations w in S_n):

  (n runs from 3, the case of Example 7.A, to --nmax.)
  1. hook_chain/hooks_table.py: the graded hook values phi_q^{(a,1^b)}(K_w), from the Kazhdan-Lusztig engine of the
     main supplement (run_kl_graded.py; class polynomials of Geck-Pfeiffer), independently of the decomposition below.
  2. hook_chain/pieces_char_k.py R n: for R = 1, .., Rmax, the multiplicities M_c(w) of the decomposition of the
     push-forward of IC(Y_w) to the partial flags of depth R (Theorem 7.13), as graded characters, by the recursion in
     the proof of Proposition 7.7 from the base formula (stalk traces on the strata, peeled off by IC stalks).
  3. hook_chain/step_char.py: the transition characters B_{c -> c'} between depths R and R - 1 (Proposition 7.14(3)).
  4. hook_chain/hook_chain_steps.py: every term beta_c * varsigma_c(w) of (16), and the checks:
       - (16) reproduces the values of step 1 at every w;
       - every term is in N[q], symmetric about l(w)/2, and unimodal;
       - Proposition 7.19 (step characters into the torus-fixed flags are trivial; every support has a generator of
         small LIS).

Asserted: no failure of any check, the factors of Example 7.A (n = 3), the total number 27,433 of non-zero terms quoted in Remark 7.22 (n = 7 with b <= 2
and n = 6 with b <= 3; see TERM_COUNT below for exactly what is counted), and the five rows of the table of Example 7.B
(n = 4, a = 3) factor by factor.

Usage (from this directory):   python hook_formula_check.py [--nmax 7] [--keep DIR]
Run times (4 cores): n <= 6 under 2 minutes; n <= 7 about 10 minutes (dominated by pieces_char_k.py at n = 7).
The default --nmax 7 reproduces Remark 7.22; --nmax 6 is a quick check (it asserts Example 7.B and the n <= 6 counts).
"""
import argparse, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
HC = os.path.join(HERE, 'hook_chain')
PY = sys.executable

# Example 7.B: (w, k, c, beta_c, varsigma_c(w)) with polynomials as coefficient lists from q^0.
EXAMPLE_7B = [('3214', 0, '231', [1, 1, 1], [1, 1]),
              ('3412', 1, '3412', [0, 0, 1], [1]),
              ('3412', 1, '1342', [1, 1, 1], [0, 1]),
              ('4231', 0, '231', [1, 1, 1], [0, 1, 1]),
              ('4231', 1, '3241', [0, 0, 1], [1, 1])]
# Remark 7.22: 'confirmed for every w with n <= 7 and b <= 2, and with n <= 6 and b = 3: there are 27,433 non-zero terms'.
# The count is the number of non-zero terms of (16) over all w and the hooks (n - b, 1^b) with b <= 2 at n = 7
# (3,447 + 12,695 + 8,662) and with b <= 3 at n = 6 (461 + 1,378 + 686 + 104).  The smaller n are checked as well but not
# included in that number.  It is checked below only when --nmax >= 7.
TERM_COUNT = 27433


def run(args, env=None, log=None):
    r = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if log:
        log.write(f'$ {" ".join(args)}\n{r.stdout}{r.stderr}\n')
    if r.returncode:
        sys.exit(f'FAILED: {" ".join(args)}\n{r.stdout[-2000:]}{r.stderr[-2000:]}')
    return r.stdout


def check_example_7a(work, terms):
    """Example 7.A (n = 3, a = 2): beta_21 = 1 + q; beta_132 = 1 + q, beta_231 = beta_312 = q, beta_321 = 0 (the
    transition characters into the torus-fixed lines id_1 = '1:1', as multiples of h_2); M_21(213) = h_1 and no other w
    has a summand supported on the coordinate lines '2:21'; the terms of (16) for a = 2 are the four of the example."""
    import pickle
    B = pickle.load(open(os.path.join(work, 'K2_n3_stepchar.pkl'), 'rb'))
    beta = {c: coeffs([h.get(d, {}).get((2,), 0) for d in range(max(h) + 1)]) if h else []
            for c in ('132', '231', '312', '321') for h in [B.get((f'3:{c}', '1:1'), {})]}
    assert beta == {'132': [1, 1], '231': [0, 1], '312': [0, 1], '321': []}, beta
    K1 = pickle.load(open(os.path.join(work, 'K1_n3.pkl'), 'rb'))['h']
    assert {w for w, x in K1.items() if '2:21' in x} == {'213'} and K1['213']['2:21'] == {0: {(1,): '1'}}, K1
    rows = {(r['w'], r['Z'], tuple(coeffs(r['beta'])), tuple(coeffs(r['varsigma']))) for r in map(json.loads, open(terms)) if r['a'] == 2}
    assert rows == {('213', '2:21', (1, 1), (1,)), ('132', '3:132', (1, 1), (1,)),
                    ('231', '3:231', (0, 1), (1,)), ('312', '3:312', (0, 1), (1,))}, rows


def coeffs(p):
    out = [int(x) for x in p]
    while out and out[-1] == 0:
        out.pop()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nmax', type=int, default=7)
    ap.add_argument('--keep', help='directory for the intermediate tables (default: a temporary directory)')
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp(prefix='hook_chain_')
    os.makedirs(work, exist_ok=True)
    log = open(os.path.join(work, 'hook_formula_check.log'), 'w')
    counts = {}
    for n in range(3, a.nmax + 1):
        # b <= 3 needs depth 4; the remark goes to b = 3 only for n <= 6.
        Rmax = min(4 if n <= 6 else 3, n - 1)  # hooks (a,1^b) with a >= 2 only
        hooks = os.path.join(work, f'hooks_n{n}.npz')
        run(['hook_chain/hooks_table.py', str(n), hooks], log=log)
        Ks = []
        for R in range(1, Rmax + 1):
            K = os.path.join(work, f'K{R}_n{n}.pkl')
            out = run(['hook_chain/pieces_char_k.py', str(R), str(n), K], log=log)
            Ks.append(K)
        for R in range(2, Rmax + 1):
            out = run(['hook_chain/step_char.py', str(n), Ks[R - 1], Ks[R - 2]], log=log)
            m = re.search(r'not h-positive \(in N\) in some degree: (\d+)', out)
            assert m and m.group(1) == '0', f'n = {n}, step {R} -> {R - 1}: a step character is not h-positive'
        terms = os.path.join(work, f'terms_n{n}.jsonl')
        out = run(['hook_chain/hook_chain_steps.py', str(n), hooks] + Ks, env={'HOOK_TERMS': terms}, log=log)
        # (16) at every w, every term in N[q], symmetric about l(w)/2, unimodal
        for line in out.splitlines():
            m = re.match(r'hook \((\d+),1\^(\d+)\): \(T\) fails at (\d+) of (\d+) w; (\d+) non-zero terms, not .*: (\d+)', line)
            if m:
                aa, b, fails, nw, nt, bad = map(int, m.groups())
                assert fails == 0, f'(16) fails at {fails} w for the hook ({aa},1^{b}), n = {n}'
                assert bad == 0, f'{bad} terms not in N[q] / symmetric / unimodal for ({aa},1^{b}), n = {n}'
                counts[(n, b)] = nt
            m = re.match(r'step (\d+) -> (\d+): (\d+) step characters into \S+, not trivial: (\d+) .*not symmetric unimodal: (\d+)', line)
            if m:
                assert m.group(4) == '0' and m.group(5) == '0', f'Proposition 7.19 fails at n = {n}: {line}'
            m = re.match(r'depth (\d+): (\d+) supports .* no generator of LIS <= \d+: (\d+)', line)
            if m:
                assert m.group(3) == '0', f'generator condition fails at n = {n}: {line}'
        print(f'  n = {n}: (16) holds at all {nw} w for b <= {Rmax - 1}; every term in N[q], symmetric about l(w)/2, '
              f'unimodal; Proposition 7.19 holds; terms by b: {[counts[(n, b)] for b in range(Rmax)]}', flush=True)
        if n == 3:
            check_example_7a(work, terms)
            print('  Example 7.A: beta_21, beta_132, beta_231, beta_312, beta_321, M_21(213) and the four terms reproduced', flush=True)
        if n == 4:
            rows = [json.loads(x) for x in open(terms)]
            for w, k, c, beta, vs in EXAMPLE_7B:
                hit = [r for r in rows if r['a'] == 3 and r['w'] == w and r['k'] == k and r['Z'].split(':')[1] == c]
                assert len(hit) == 1, (w, k, c)
                assert coeffs(hit[0]['beta']) == beta and coeffs(hit[0]['varsigma']) == vs, (w, c, hit[0])
            print('  Example 7.B: all five rows (c, beta_c, varsigma_c(w)) reproduced', flush=True)
    if a.nmax >= 7:
        total = sum(counts[(7, b)] for b in range(3)) + sum(counts[(6, b)] for b in range(4))
        assert total == TERM_COUNT, f'Remark 7.22 says {TERM_COUNT} terms; computed {total}'
        print(f'  Remark 7.22: {total} non-zero terms (n = 7 with b <= 2, n = 6 with b <= 3), as stated')
    print('all checks passed')


if __name__ == '__main__':
    main()
