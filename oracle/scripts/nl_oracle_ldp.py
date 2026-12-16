"""yvvyee: stage 2b 비선형 오라클 측정 (측정 전용, 오프라인).

입력: dump/*.dmp (DecPatchDump 레코드). 같은 입력(가설별 DCTIF 12x12 창)으로
  LIN  : 위상쌍 클래스별 선형 필터 (출력 화소마다 9x9 창, 기본 QP별 적합, 닫힌 해)
  NN   : 합성곱 신경망 (위상, QP 를 입력으로, 모든 QP 공통)
를 CTU(128) 체커보드 2겹 교차검증으로 적합하고, 시험 겹의 예측 SSE 를 DCTIF(C0) 대비로 보고한다.
"""
import glob, os, sys, time, json
import numpy as np
import torch
import torch.nn as nn

REC = 10 + 2 * 144 + 32
RUN = os.path.dirname(os.path.abspath(__file__))
dev = torch.device('cuda')
SEED = int(os.environ.get('SEED', '0'))
CH = int(os.environ.get('CH', '64')); DEPTH = int(os.environ.get('DEPTH', '8'))
TAG = f"s{SEED}_c{CH}_d{DEPTH}_{'noph' if os.environ.get('NO_PHASE') else 'ph'}"
torch.manual_seed(SEED)
np.random.seed(SEED)


SEQN = []


def load():
    parts, qps, cls = [], [], []
    seqs = []
    for f in sorted(glob.glob(f'{RUN}/dump/*.dmp')):
        tag = os.path.basename(f)[:-4]
        a = np.fromfile(f, dtype=np.int16).reshape(-1, REC)
        parts.append(a)
        qps.append(np.full(len(a), int(tag.split('_q')[-1]), np.int16))
        cls.append(np.full(len(a), 'BCD'.index(tag[0]), np.int8))
        sn = tag.split('_')[1]
        if sn not in SEQN: SEQN.append(sn)
        seqs.append(np.full(len(a), SEQN.index(sn), np.int16))
    global SEQ
    SEQ = np.concatenate(seqs)
    return np.concatenate(parts), np.concatenate(qps), np.concatenate(cls)


A, BQP, CLS = load()
st = A[:, 0].astype(np.int64)
fold = (((A[:, 3] >> 7) + (A[:, 4] >> 7)) & 1).astype(np.int64)
fr = A[:, 5:9].astype(np.int64)
H0 = A[:, 10:154].reshape(-1, 12, 12).astype(np.float32) / 4
H1 = A[:, 154:298].reshape(-1, 12, 12).astype(np.float32) / 4
T = A[:, 298:314].reshape(-1, 4, 4).astype(np.float32)
V = A[:, 314:330].reshape(-1, 4, 4).astype(np.float32)
bi = st > 0
C0 = np.where(bi[:, None, None], (H0[:, 4:8, 4:8] + H1[:, 4:8, 4:8]) / 2, H0[:, 4:8, 4:8])
ph0 = (fr[:, 0] >> 2) * 4 + (fr[:, 1] >> 2)
ph1 = np.where(bi, (fr[:, 2] >> 2) * 4 + (fr[:, 3] >> 2), 0)
pcls = np.where(bi, ph0 * 16 + ph1, ph0)
print('records', len(A), 'per stratum', np.bincount(st), flush=True)


def sse(pred, m):
    return float(((T[m] - pred[m]) ** 2).sum())


# ------------------------------------------------------------------ LIN (닫힌 해)
def lin_features(idx, win):
    """출력 4x4 각 화소의 win x win 창 (가설별), (n*16, 2*win*win)."""
    r = win // 2
    h0 = torch.from_numpy(H0[idx]).to(dev)
    h1 = torch.from_numpy(H1[idx]).to(dev)
    feats = []
    for h in (h0, h1):
        u = h.unfold(1, win, 1).unfold(2, win, 1)  # (n, 12-win+1, 12-win+1, win, win)
        o = 4 - r
        u = u[:, o:o + 4, o:o + 4]                  # 출력 4x4 위치
        feats.append(u.reshape(len(idx), 16, win * win))
    X = torch.cat(feats, 2) * 0.5                   # 양방향 평균 척도
    return X.reshape(-1, X.shape[-1])


def lin_eval(win, lam_rel=1e-2, min_per=100):
    pred = np.array(C0, copy=True)
    d = 2 * win * win
    g0 = torch.zeros(d, device=dev)
    c = (win // 2) * win + win // 2
    g0[c] = 1; g0[win * win + c] = 1
    for q in (22, 27, 32, 37):
        for s in (0, 1, 2):
            base = (BQP == q) & (st == s)
            for k in np.unique(pcls[base]):
                m = base & (pcls == k)
                for f in (0, 1):
                    tr = np.where(m & (fold == f))[0]
                    te = np.where(m & (fold != f))[0]
                    if len(te) == 0:
                        continue
                    if len(tr) * 16 < min_per * d:
                        continue                    # DCTIF 유지
                    X = lin_features(tr, win)
                    if s == 0:
                        X = X * 2                   # 단방향: 가설 하나, 척도 1
                    y = torch.from_numpy(T[tr]).to(dev).reshape(-1)
                    Ag = X.T @ X
                    b = X.T @ y
                    gg = g0.clone()
                    if s == 0:
                        gg[win * win:] = 0
                    lam = lam_rel * torch.diagonal(Ag).mean()
                    gsol = torch.linalg.solve(Ag + lam * torch.eye(d, device=dev), b + lam * gg)
                    Xt = lin_features(te, win)
                    if s == 0:
                        Xt = Xt * 2
                    pred[te] = (Xt @ gsol).reshape(-1, 4, 4).cpu().numpy()
    return pred


# ------------------------------------------------------------------ NN
class Net(nn.Module):
    def __init__(self, ch=64, depth=8, extra=0):
        super().__init__()
        layers = [nn.Conv2d(2 + 11 + extra, ch, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        layers += [nn.Conv2d(ch, 1, 3, padding=1)]
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)[:, 0, 4:8, 4:8]


def nn_inputs_v(idx):
    x = nn_inputs(idx)
    v = torch.zeros(len(idx), 1, 12, 12, device=dev)
    v[:, 0, 4:8, 4:8] = torch.from_numpy(V[idx]).to(dev) / 1023.0
    return torch.cat([x, v], 1)


def nn_inputs(idx):
    h0 = torch.from_numpy(H0[idx]).to(dev) / 1023.0
    h1 = torch.from_numpy(H1[idx]).to(dev) / 1023.0
    b = torch.from_numpy(bi[idx]).to(dev).float()
    h1 = torch.where(b[:, None, None] > 0, h1, h0)
    f = torch.from_numpy(fr[idx]).to(dev).float().clamp(min=0) * (2 * np.pi / 16)
    sc = torch.stack([torch.sin(f[:, 0]), torch.cos(f[:, 0]), torch.sin(f[:, 1]), torch.cos(f[:, 1]),
                      torch.sin(f[:, 2]), torch.cos(f[:, 2]), torch.sin(f[:, 3]), torch.cos(f[:, 3])], 1)
    qp = torch.from_numpy(A[idx, 1].astype(np.float32)).to(dev)[:, None] / 63.0
    s = torch.from_numpy(st[idx]).to(dev).float()
    sf = torch.stack([(s == 1).float(), (s == 2).float()], 1)
    if os.environ.get('NO_PHASE'):
        sc = torch.zeros_like(sc)   # 절제: 위상 입력 제거
    side = torch.cat([sc, qp, sf], 1)[:, :, None, None].expand(-1, -1, 12, 12)
    return torch.cat([h0[:, None], h1[:, None], side], 1)


def nn_eval(epochs, bs=2048, lr=1e-3, useV=False):
    base = V if useV else C0
    inp = nn_inputs_v if useV else nn_inputs
    pred = np.array(base, copy=True)
    c0 = torch.from_numpy(base).to(dev) / 1023.0
    tgt = torch.from_numpy(T).to(dev) / 1023.0
    for f in (0, 1):
        tr = np.where(fold == f)[0]
        te = np.where(fold != f)[0]
        net = Net(ch=CH, depth=DEPTH, extra=1 if useV else 0).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // bs + 1))
        t0 = time.time()
        for ep in range(epochs):
            perm = np.random.permutation(tr)
            tot = 0.0
            for i in range(0, len(perm), bs):
                j = perm[i:i + bs]
                x = inp(j)
                jt = torch.from_numpy(j).to(dev)
                out = c0[jt] + net(x)
                loss = ((out - tgt[jt]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(j)
            print(f'  fold{f} ep{ep} train mse {tot / len(tr) * 1023 ** 2:.3f}  {time.time() - t0:.0f}s', flush=True)
        net.eval()
        with torch.no_grad():
            for i in range(0, len(te), 16384):
                j = te[i:i + 16384]
                jt = torch.from_numpy(j).to(dev)
                pred[j] = ((c0[jt] + net(inp(j))) * 1023.0).cpu().numpy()
        torch.save(net.state_dict(), f'{RUN}/eval/nn{"v" if useV else ""}{"_noph" if os.environ.get("NO_PHASE") else ""}_s{SEED}_fold{f}.pt')
    return pred


def report(name, pred, out):
    rows = []
    for q in (22, 27, 32, 37, None):
        for s in (0, 1, 2):
            for c in (0, 1, 2, None):
                m = (st == s)
                if q is not None: m &= (BQP == q)
                if c is not None: m &= (CLS == c)
                if m.sum() == 0: continue
                e0 = sse(C0, m)
                rows.append(dict(model=name, qp=q, stratum=s, cls=None if c is None else 'BCD'[c], n=int(m.sum()),
                                 rel=100 * (sse(pred, m) / e0 - 1), vtm=100 * (sse(V, m) / e0 - 1)))
    for k, sn in enumerate(SEQN):
        for s_ in (0, 1, 2):
            m = (st == s_) & (SEQ == k)
            if m.sum() == 0: continue
            e0 = sse(C0, m)
            rows.append(dict(model=name, qp=None, stratum=s_, cls='seq:' + sn, n=int(m.sum()),
                             rel=100 * (sse(pred, m) / e0 - 1), vtm=100 * (sse(V, m) / e0 - 1)))
    out.extend(rows)
    for r in rows:
        if r['qp'] is None and r['cls'] is None:
            print(f"{name:8s} stratum {r['stratum']} n={r['n']:8d} rel {r['rel']:+.3f}%  (VTM {r['vtm']:+.3f}%)", flush=True)


if __name__ == '__main__':
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    res = []
    mode = sys.argv[2] if len(sys.argv) > 2 else 'all'
    report('C0', C0, res)
    report('VTM', V, res)
    if mode == 'all':
        for win in (5, 9):
            t0 = time.time()
            report(f'LIN{win}', lin_eval(win), res)
            print(f'LIN{win} {time.time() - t0:.0f}s', flush=True)
        report('NN', nn_eval(epochs), res)
        json.dump(res, open(f'{RUN}/eval/nl_oracle.json', 'w'), indent=1)
    elif mode == 'robust':
        report('NN', nn_eval(epochs), res)
        json.dump(res, open(f'{RUN}/eval/robust_{TAG}_e{epochs}.json', 'w'), indent=1)
    elif mode == 'perseq':
        pr = nn_eval(epochs)
        np.save(f'{RUN}/eval/nn_pred.npy', pr.astype(np.float32))
        report('NN', pr, res)
        json.dump(res, open(f'{RUN}/eval/nl_oracle_perseq.json', 'w'), indent=1)
    elif mode == 'seed':
        report(f'NN_s{SEED}', nn_eval(epochs), res)
        json.dump(res, open(f'{RUN}/eval/nl_oracle_s{SEED}.json', 'w'), indent=1)
    elif mode == 'nophase':
        report('NN_noph', nn_eval(epochs), res)
        json.dump(res, open(f'{RUN}/eval/nl_oracle_noph.json', 'w'), indent=1)
    else:
        report('NNV', nn_eval(epochs, useV=True), res)
        json.dump(res, open(f'{RUN}/eval/nl_oracle_v.json', 'w'), indent=1)
