"""yvvyee: LDP 단방향 NN 몫의 분해 — 참조 향상(위상 무관) 대 위상 인지 보간 (측정 전용, 오프라인).

입력: dump_int/*.dmp (기존 레코드 330 + 가설 0 참조 정수 창 20x20, 좌상단 = 정수 MV 위치 - 8)
  REF : 정수 창 + QP -> 향상된 정수 12x12 (위치 -4..+7) -> 블록 자신의 위상으로 고정 DCTIF -> 4x4
        위상 정보를 입력으로 받지 않는다. 참조 프레임 전처리(인루프 필터)와 같은 구조.
  INT : 정수 창 + QP + 위상 -> DCTIF(원 정수 창) 결과에 대한 4x4 잔차
같은 망 크기, 같은 CTU 체커보드 2겹 교차검증.
"""
import glob, os, sys, json, time
import numpy as np
import torch
import torch.nn as nn

RUN = os.path.dirname(os.path.abspath(__file__))
dev = torch.device('cuda')
SEED = int(os.environ.get('SEED', '0'))
CH = int(os.environ.get('CH', '64')); DEPTH = int(os.environ.get('DEPTH', '8')); EPOCHS = int(os.environ.get('EPOCHS', '8'))
TAG = f's{SEED}_c{CH}_d{DEPTH}_e{EPOCHS}'
torch.manual_seed(SEED); np.random.seed(SEED)
LUMA = np.array([[0,0,0,64,0,0,0,0],[0,1,-3,63,4,-2,1,0],[-1,2,-5,62,8,-3,1,0],[-1,3,-8,60,13,-4,1,0],[-1,4,-10,58,17,-5,1,0],
                 [-1,4,-11,52,26,-8,3,-1],[-1,3,-9,47,31,-10,4,-1],[-1,4,-11,45,34,-10,4,-1],[-1,4,-11,40,40,-11,4,-1],
                 [-1,4,-10,34,45,-11,4,-1],[-1,4,-10,31,47,-9,3,-1],[-1,3,-8,26,52,-11,4,-1],[0,1,-5,17,58,-10,4,-1],
                 [0,1,-4,13,60,-8,3,-1],[0,1,-3,8,62,-5,2,-1],[0,1,-2,4,63,-3,1,0]], np.float32) / 64
ALT = np.array([0, 3, 9, 20, 20, 9, 3, 0], np.float32) / 64

parts, seqs = [], []
for f in sorted(glob.glob(f'{RUN}/dump_int/*.dmp')):
    a = np.fromfile(f, dtype=np.int16).reshape(-1, 730)
    parts.append(a); seqs += [os.path.basename(f).split('_')[1]] * len(a)
A = np.concatenate(parts); SEQ = np.array(seqs)
N = len(A)
fold = (((A[:, 3] >> 7) + (A[:, 4] >> 7)) & 1)
fx = A[:, 5].astype(np.int64); fy = A[:, 6].astype(np.int64)
T = A[:, 298:314].reshape(-1, 4, 4).astype(np.float32)
D = A[:, 10:154].reshape(-1, 12, 12)[:, 4:8, 4:8].astype(np.float32) / 4   # 덤프 DCTIF (C0)
Wn = A[:, 330:].reshape(-1, 20, 20)
print('records', N, flush=True)


def kernels(idx, alt):
    hx = np.where((alt[:, None]) & (fx[idx] == 8)[:, None], ALT[None], LUMA[fx[idx]])
    hy = np.where((alt[:, None]) & (fy[idx] == 8)[:, None], ALT[None], LUMA[fy[idx]])
    return torch.from_numpy(hx).to(dev), torch.from_numpy(hy).to(dev)


def dctif(E, hx, hy):
    """E: (n,12,12) 정수 위치 -4..+7. 반환 (n,4,4)."""
    tmp = torch.stack([sum(hx[:, k, None, None] * E[:, :, c + 1 + k][:, :, None] for k in range(8))[:, :, 0] for c in range(4)], 2)  # (n,12,4)
    out = torch.stack([sum(hy[:, k, None] * tmp[:, r + 1 + k, :] for k in range(8)) for r in range(4)], 1)  # (n,4,4)
    return out


# 대체 반화소 필터 사용 여부: 원 정수 창의 DCTIF 가 덤프 C0 와 일치하는 쪽
ALTF = np.zeros(N, bool)
for i in range(0, N, 200000):
    j = np.arange(i, min(N, i + 200000))
    E = torch.from_numpy(Wn[j][:, 4:16, 4:16].astype(np.float32)).to(dev)
    dn = (dctif(E, *kernels(j, np.zeros(len(j), bool))) - torch.from_numpy(D[j]).to(dev)).abs().amax((1, 2))
    da = (dctif(E, *kernels(j, np.ones(len(j), bool))) - torch.from_numpy(D[j]).to(dev)).abs().amax((1, 2))
    ALTF[j] = (da < dn).cpu().numpy()
print('대체 필터 추정 비율 %.3f' % ALTF.mean(), flush=True)
_mx = 0.0
for i in range(0, N, 200000):
    j = np.arange(i, min(N, i + 200000))
    E = torch.from_numpy(Wn[j][:, 4:16, 4:16].astype(np.float32)).to(dev)
    _mx = max(_mx, float((dctif(E, *kernels(j, ALTF[j])) - torch.from_numpy(D[j]).to(dev)).abs().max()))
print('원 정수 창 DCTIF 와 덤프 C0 최대 차 %.3f' % _mx, flush=True)


class Net(nn.Module):
    def __init__(self, cin, ch=64, depth=8):
        super().__init__()
        L = [nn.Conv2d(cin, ch, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            L += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        L += [nn.Conv2d(ch, 1, 3, padding=1)]
        self.f = nn.Sequential(*L)

    def forward(self, x):
        return self.f(x)[:, 0]


def inputs(idx, phase):
    w = torch.from_numpy(Wn[idx].astype(np.float32)).to(dev) / 1023.0
    qp = torch.from_numpy(A[idx, 1].astype(np.float32)).to(dev)[:, None] / 63.0
    side = [qp]
    if phase:
        f = torch.from_numpy(np.stack([fx[idx], fy[idx]], 1).astype(np.float32)).to(dev) * (2 * np.pi / 16)
        side += [torch.sin(f), torch.cos(f), torch.from_numpy(ALTF[idx].astype(np.float32)).to(dev)[:, None]]
    s = torch.cat(side, 1)[:, :, None, None].expand(-1, -1, 20, 20)
    return torch.cat([w[:, None], s], 1)


def predict(net, idx, mode):
    x = inputs(idx, mode in ('INT', 'REFP'))
    if mode in ('REF', 'REFP'):
        E = torch.from_numpy(Wn[idx].astype(np.float32)).to(dev) + net(x) * 1023.0
        return dctif(E[:, 4:16, 4:16], *kernels(idx, ALTF[idx]))
    c0 = torch.from_numpy(D[idx]).to(dev)
    return c0 + net(x)[:, 8:12, 8:12] * 1023.0


def run(mode, epochs=None, bs=2048):
    epochs = epochs or EPOCHS
    pred = np.array(D, copy=True)
    for f in (0, 1):
        tr = np.where(fold == f)[0]; te = np.where(fold != f)[0]
        net = Net(2 if mode == 'REF' else 7, ch=CH, depth=DEPTH).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // bs + 1))
        t0 = time.time()
        for ep in range(epochs):
            perm = np.random.permutation(tr); tot = 0
            for i in range(0, len(perm), bs):
                j = perm[i:i + bs]
                out = predict(net, j, mode)
                loss = (((out - torch.from_numpy(T[j]).to(dev)) / 1023.0) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item() * len(j)
            print(f'  {mode} fold{f} ep{ep} mse {tot / len(tr) * 1023 ** 2:.2f} {time.time() - t0:.0f}s', flush=True)
        net.eval()
        with torch.no_grad():
            for i in range(0, len(te), 16384):
                j = te[i:i + 16384]
                pred[j] = predict(net, j, mode).cpu().numpy()
    return pred


def rel(p, m):
    e0 = ((T[m] - D[m]) ** 2).sum(); e1 = ((T[m] - p[m]) ** 2).sum()
    return float(100 * (e1 / e0 - 1))


if __name__ == '__main__':
    res = {}
    for mode in os.environ.get('MODES', 'REF,INT').split(','):
        p = run(mode)
        np.save(f'{RUN}/eval/{mode.lower()}_pred_{TAG}.npy', p.astype(np.float32))
        res[mode] = {'ALL': rel(p, np.ones(N, bool))}
        for s in np.unique(SEQ):
            res[mode][s] = rel(p, SEQ == s)
        print(mode, json.dumps({k: round(v, 3) for k, v in res[mode].items()}, ensure_ascii=False), flush=True)
    json.dump(res, open(f"{RUN}/eval/nl_ref_{os.environ.get('MODES', 'REF,INT').replace(',', '_')}_{TAG}.json", 'w'), indent=1)
