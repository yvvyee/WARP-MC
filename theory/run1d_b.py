import sys; sys.path.insert(0, '.')
from mcp1d import *
FD = {p: F_dctif(p) for p in range(16)}
ONE = np.ones(L, complex)
Q = [0, 4, 8, 12]
def pops(ideal):
    f = (lambda p: ONE) if ideal else (lambda p: FD[p])
    uni = [((p / 16,), [f(p)]) for p in Q]
    bi = [((p / 16, q / 16), [f(p), f(q)]) for p in Q for q in Q]
    return uni, bi

def run(rho, sp, snr, se, delta=0.25, pbi=0.5):
    m = Model(rho, sp, snr, delta, se); D = m.nn
    uni, bi = pops(False); uniI, biI = pops(True)
    wts = [(1 - pbi) / 4] * 4 + [pbi / 16] * 16
    G1 = opt_common_gain(m, uni + bi, wts)
    res = {}
    for name, pop, popI in (('uni', uni, uniI), ('bi', bi, biI)):
        G2 = opt_common_gain(m, pop, [1] * len(pop))
        G2i = opt_common_gain(m, popI, [1] * len(popI))
        r = np.zeros(5)
        for (phis, Fd), (_, Fi) in zip(pop, popI):
            Fd = np.asarray(Fd); Fi = np.asarray(Fi)
            r += [rate_wf(m.ee(phis, Fd), D), rate_wf(m.ee(phis, Fd * G1), D),
                  rate_wf(m.ee(phis, Fd * G2), D), rate_wf(m.ee(phis, Fi * G2i), D),
                  rate_wf(m.ee(phis, opt_free(m, phis)), D)]
        r /= len(pop)
        if r[0] < 1e-3: res[name] = None; continue
        d = 100 * -np.diff(r) / r[0]
        res[name] = (r[0], 100 * (r[0] - r[4]) / r[0], *d)
    return m.alias, res

print("sp snr se | alias% | pop R_D tot% | A(ref) B(mode) C1(shift근사) C2(에일리어싱)")
for sp in [0.6, 0.3, 0.15, 0.0]:
  for snr in [30, 38]:
    for se in [0.05, 0.15]:
      al, res = run(0.95, sp, snr, se)
      for k, v in res.items():
        if v is None: print(sp, snr, se, '|', k, 'R_D≈0'); continue
        print(sp, snr, se, '|', round(100*al, 2), '|', k, round(v[0], 3), round(v[1], 2), '|', *[round(x, 2) for x in v[2:]])
