import sys; sys.path.insert(0, '.')
from mcp1d import *
FD = {p: F_dctif(p) for p in range(16)}
def run(rho, sp, snr, se, Q, delta):
    m = Model(rho, sp, snr, delta, se); D = m.nn
    bi = [((p / 16, q / 16), [FD[p], FD[q]]) for p in Q for q in Q]
    G2 = opt_common_gain(m, bi, [1] * len(bi))
    Fp = opt_per_phase_bi(m, Q)
    r = np.zeros(4)
    for (phis, Fd) in bi:
        p, q = round(phis[0] * 16), round(phis[1] * 16)
        r += [rate_wf(m.ee(phis, np.asarray(Fd)), D), rate_wf(m.ee(phis, np.asarray(Fd) * G2), D),
              rate_wf(m.ee(phis, np.stack([Fp[p], Fp[q]])), D), rate_wf(m.ee(phis, opt_free(m, phis)), D)]
    r /= len(bi)
    d = 100 * -np.diff(r) / r[0]
    return m.alias, r[0], d
print("Q sp snr se | alias% | R_D | 공통G  위상별(독립)  위상쌍(결합)   [% of R_D]")
for Q, delta in (([0, 4, 8, 12], 0.25), (list(range(16)), 1 / 16)):
  for sp in [0.6, 0.3, 0.0]:
    for snr in [30, 38]:
      for se in [0.05, 0.15]:
        al, r0, d = run(0.95, sp, snr, se, Q, delta)
        if r0 < 1e-3: continue
        print(len(Q), sp, snr, se, '|', round(100*al, 2), '|', round(r0, 3), '|', *[round(x, 2) for x in d])
