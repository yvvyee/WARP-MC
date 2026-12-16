"""1차원 움직임 보상 예측 모델 (에일리어싱, 변위 오차, 참조 잡음, N=1/2 가설).

연속 신호 PSD: S(W) = 2a/(a^2+W^2) * exp(-(W sp)^2)   (지수 자기상관 x 가우시안 광학 저역통과)
표본화 후 기저대역 w 에서 접힘 성분 m: Phi_m(w) = S(w + 2 pi m),  m = -M..M
가설 i 의 상대 필터 F_i(w), 위상 phi_i, 변위 오차 Delta_i (독립, 특성함수 P)
  kappa_{m,i} = exp(-j 2 pi m phi_i),  P_m = P(w + 2 pi m)
오차 PSD (N 가설 평균):
  Phi_ee = sum_m Phi_m |.|^2 기대값 + (1/N^2) sum_i |F_i|^2 Phi_nn
"""
import numpy as np

LUMA = np.array([
    [0, 0, 0, 64, 0, 0, 0, 0], [0, 1, -3, 63, 4, -2, 1, 0], [-1, 2, -5, 62, 8, -3, 1, 0],
    [-1, 3, -8, 60, 13, -4, 1, 0], [-1, 4, -10, 58, 17, -5, 1, 0], [-1, 4, -11, 52, 26, -8, 3, -1],
    [-1, 3, -9, 47, 31, -10, 4, -1], [-1, 4, -11, 45, 34, -10, 4, -1], [-1, 4, -11, 40, 40, -11, 4, -1],
    [-1, 4, -10, 34, 45, -11, 4, -1], [-1, 4, -10, 31, 47, -9, 3, -1], [-1, 3, -8, 26, 52, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1], [0, 1, -4, 13, 60, -8, 3, -1], [0, 1, -3, 8, 62, -5, 2, -1],
    [0, 1, -2, 4, 63, -3, 1, 0]], float) / 64.0
K = np.arange(8) - 3
L = 1024
w = (np.arange(L) - L // 2 + 0.5) * 2 * np.pi / L
MS = np.arange(-4, 5)


def F_dctif(p):
    phi = p / 16.0
    return (LUMA[p][None, :] * np.exp(1j * w[:, None] * (K[None, :] - phi))).sum(1)


class Model:
    def __init__(self, rho, sp, snr_db, delta, se):
        a = -np.log(rho)
        W = w[None, :] + 2 * np.pi * MS[:, None]
        S = 2 * a / (a**2 + W**2) * np.exp(-(W * sp) ** 2)
        S /= S.sum(0).mean()                      # 표본 신호 분산 = 1
        self.Phi = S                              # (m, w)
        self.nn = 10 ** (-snr_db / 10)
        sinc = np.sinc(W * delta / (2 * np.pi))   # 균일 반올림 오차 [-delta/2, delta/2]
        self.P = sinc * np.exp(-(W * se) ** 2 / 2)
        self.alias = 1 - S[MS == 0].sum() / S.sum()

    def kappa(self, phi):
        return np.exp(-2j * np.pi * MS[:, None] * phi)

    # ---- 오차 PSD 의 이차형식 계수 ----
    # Phi_ee = c - 2 Re{ b^T F } + F^H A F  (F = [F_1..F_N] at each w)
    def quad(self, phis):
        N = len(phis)
        kap = [self.kappa(f) for f in phis]
        c = self.Phi.sum(0)
        b = np.stack([(self.Phi * k * self.P).sum(0) / N for k in kap])         # (N, w)
        A = np.zeros((N, N, L), complex)
        for i in range(N):
            for j in range(N):
                if i == j:
                    A[i, j] = (self.Phi.sum(0) + self.nn) / N**2
                else:
                    A[i, j] = (self.Phi * np.conj(kap[i]) * kap[j] * np.abs(self.P) ** 2).sum(0) / N**2
        return c, b, A

    def ee(self, phis, F):
        c, b, A = self.quad(phis)
        F = np.asarray(F)
        return (c - 2 * np.real((b * F).sum(0))
                + np.real(np.einsum('iw,ijw,jw->w', np.conj(F), A, F)))


def rate_wf(Pee, D):
    lo, hi = 1e-14, Pee.max() * 2
    for _ in range(100):
        th = np.sqrt(lo * hi)
        if np.mean(np.minimum(th, Pee)) > D:
            hi = th
        else:
            lo = th
    return np.mean(np.maximum(0, 0.5 * np.log2(Pee / th)))


def opt_common_gain(m, configs, weights):
    """F_i = F_D(phi_i) * G(w), G 하나를 모든 구성에 공통으로. 가중 평균 오차 최소화."""
    num = np.zeros(L, complex)
    den = np.zeros(L)
    for (phis, Fd), wt in zip(configs, weights):
        c, b, A = m.quad(phis)
        Fd = np.asarray(Fd)
        num += wt * np.conj((b * Fd).sum(0))
        den += wt * np.real(np.einsum('iw,ijw,jw->w', np.conj(Fd), A, Fd))
    return num / den


def opt_free(m, phis):
    """구성별 완전 최적 (N=2 는 두 필터를 결합 최적)."""
    c, b, A = m.quad(phis)
    N = len(phis)
    F = np.zeros((N, L), complex)
    for k in range(L):
        F[:, k] = np.linalg.solve(A[:, :, k], np.conj(b[:, k]))
    return F


def opt_per_phase_bi(m, Q):
    """양방향: 각 가설 필터가 자기 위상에만 의존 (F_p), 모든 쌍 (p,q) 의 오차 합 최소화."""
    n = len(Q)
    idx = {p: k for k, p in enumerate(Q)}
    Atot = np.zeros((n, n, L), complex)
    btot = np.zeros((n, L), complex)
    for p in Q:
        for q in Q:
            c, b, A = m.quad((p / 16, q / 16))
            ii = [idx[p], idx[q]]
            for a_ in range(2):
                btot[ii[a_]] += b[a_]
                for b_ in range(2):
                    Atot[ii[a_], ii[b_]] += A[a_, b_]
    F = np.zeros((n, L), complex)
    for k in range(L):
        F[:, k] = np.linalg.solve(Atot[:, :, k], np.conj(btot[:, k]))
    return {p: F[idx[p]] for p in Q}
