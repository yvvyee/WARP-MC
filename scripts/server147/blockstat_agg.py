#!/usr/bin/env python3
# yvvyee: aggregate VTM block statistics (D_BLOCK_STATISTICS_CODED, MVs written in 1/16 sample units) into luma-area counters.
# usage: blockstat_agg.py <stats file or fifo> <tag> ; prints one line "tag key=value ..."
import sys, re, collections
pat = re.compile(r'BlockStat: POC (\d+) @\(\s*(-?\d+),\s*(-?\d+)\) \[\s*(\d+)x\s*(\d+)\] (\w+)=(.*)')
KEEP = {'PredMode','SkipFlag','MergeFlag','MergeType','MMVDMergeFlag','AffineFlag','CiipFlag','MVL0','MVL1','IMVMode','AffineMVL0','AffineMVL1'}
A = collections.Counter()
cus = {}
size = None
def phase(v):
    x, y = v
    fx, fy = x & 15, y & 15
    if fx == 0 and fy == 0: return 'int'
    if fx % 8 == 0 and fy % 8 == 0: return 'half'
    if fx % 4 == 0 and fy % 4 == 0: return 'quarter'
    return 'sixteenth'
def flush():
    pic_inter = any(c.get('PredMode') == '0' for c in cus.values())
    for (x, y, w, h), c in cus.items():
        if 'PredMode' not in c: continue
        a = w * h
        A['area'] += a
        if pic_inter: A['area_interpic'] += a
        pm = c['PredMode']
        if pm != '0':
            A['intra' if pm == '1' else 'other'] += a
            continue
        A['inter'] += a
        skip = c.get('SkipFlag') == '1'
        merge = skip or c.get('MergeFlag') == '1'
        A['skip' if skip else ('merge' if merge else 'amvp')] += a
        # SbTMVP is signalled as a subblock merge (MergeType 1). GEO blocks carry AffineFlag=0 and no MVL0/MVL1 line.
        if c.get('MergeType') == '1':
            A['sbtmvp'] += a; continue
        if c.get('AffineFlag') == '1':
            A['affine'] += a; continue
        mvs = [c[k] for k in ('MVL0', 'MVL1') if k in c]
        if not mvs:
            A['geo'] += a; continue
        A['trans'] += a
        if c.get('CiipFlag') == '1': A['trans_ciip'] += a
        if c.get('MMVDMergeFlag') == '1': A['trans_mmvd'] += a
        A['trans_bi' if len(mvs) == 2 else 'trans_uni'] += a
        ph = [phase(v) for v in mvs]
        if all(p == 'int' for p in ph): A['trans_allint'] += a
        else: A['trans_frac'] += a
        if any(p == 'int' for p in ph) and any(p != 'int' for p in ph): A['trans_mixed'] += a
        for p in ph: A['hyp_' + p] += a
        A['hyp'] += a * len(mvs)
        for v in mvs: A['mvabs16'] += a * (abs(v[0]) + abs(v[1]))
        if not merge:
            A['amvp_trans'] += a
            A['amvp_imv' + c.get('IMVMode', 'x')] += a
    cus.clear()
cur = None
for line in open(sys.argv[1], 'r', errors='replace'):
    if line[0] == '#':
        m = re.search(r'Sequence size: \[\s*(\d+)x\s*(\d+)\]', line)
        if m: size = (int(m.group(1)), int(m.group(2)))
        continue
    m = pat.match(line)
    if not m: continue
    key = m.group(6)
    if key not in KEEP: continue
    poc = m.group(1)
    if poc != cur:
        if cur is not None: flush(); A['pics'] += 1
        cur = poc
    k = (int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
    val = m.group(7).strip()
    if key in ('MVL0', 'MVL1'):
        n = re.findall(r'-?\d+', val); val = (int(n[0]), int(n[1]))
    cus.setdefault(k, {})[key] = val
if cur is not None: flush(); A['pics'] += 1
A['w'], A['h'] = size if size else (0, 0)
print(sys.argv[2], ' '.join('%s=%d' % (k, A[k]) for k in sorted(A)))
