import sys; sys.path.insert(0, '.')
from mcp1d import *
FD = {p: F_dctif(p) for p in range(16)}
# 위상쌍 결합 최적 대비 위상별 독립 최적의 초과 오차를, 위상 차 |p-q|/16 별로 평균
for sp, snr, se in ((0.3, 30, 0.05), (0.0, 38, 0.05), (0.3, 38, 0.15)):
    m = Model(0.95, sp, snr, 1/16, se); D = m.nn
    Q = list(range(16)); Fp = opt_per_phase_bi(m, Q)
    acc = {}
    for p in Q:
        for q in Q:
            phis = (p/16, q/16)
            ri = rate_wf(m.ee(phis, np.stack([Fp[p], Fp[q]])), D)
            rj = rate_wf(m.ee(phis, opt_free(m, phis)), D)
            # 결합 최적에서 에일리어싱 항 잔여: 오차 PSD 중 m!=0 기여를 직접 계산하지 않고 율 차만 기록
            dd = min((p - q) % 16, (q - p) % 16)
            acc.setdefault(dd, []).append((ri, rj))
    print(f"sp={sp} snr={snr} se={se}: 위상차 d/16 -> (R_indep - R_joint)/R_indep %, 이론 인자 sin^2(pi d)")
    for dd in sorted(acc):
        a = np.array(acc[dd]); g = 100*(a[:,0]-a[:,1]).sum()/a[:,0].sum()
        print(f"  {dd:2d}  {g:6.2f}   {np.sin(np.pi*dd/16)**2:.3f}")
