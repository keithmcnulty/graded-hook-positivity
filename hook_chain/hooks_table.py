"""Hook values phi_q^{(a,1^b)}(K_w) for every w in S_n, from the Kazhdan-Lusztig engine run_kl_graded.py (class
polynomials of Geck and Pfeiffer), independently of Section 7. Writes an .npz table read by hook_chain_steps.py.
Usage: hooks_table.py n [OUT.npz]

Part of the code accompanying "A proof of Haiman's conjecture for hook shapes" (Section 7). Numbers such as
"Proposition 7.7" refer to that paper. Run everything through ../hook_formula_check.py, which calls these scripts in
order and asserts their output."""
import sys, numpy as np, time
import os; sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from run_kl_graded import run
n = int(sys.argv[1])
K, C, bound = run(n)
T = K.tables
parts = [tuple(int(x) for x in p) for p in T.parts]
hooks = [i for i, p in enumerate(parts) if all(x == 1 for x in p[1:])]
np.savez_compressed(sys.argv[2] if len(sys.argv) > 2 else f'hooks_n{n}.npz', C=C[hooks], parts=np.array([str(parts[i]) for i in hooks]),
                    perms=T.perms, length=T.length)
print('bound', bound, 'saved', flush=True)
