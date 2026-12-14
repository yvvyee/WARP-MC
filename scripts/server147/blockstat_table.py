#!/usr/bin/env python3
# yvvyee: summarize blockstat_agg.py outputs (one line per bitstream) by class, configuration and mode.
# usage: blockstat_table.py all.txt [--seq CLASS] [--qp]
import sys, collections
rows = []
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) < 5: continue
    mode, cfg, name = p[0], p[1], p[2]
    d = collections.defaultdict(int, {k: int(v) for k, v in (x.split('=') for x in p[3:])})
    cls = name.split('_')[0]; seq = name.split('_')[1]; qp = name.rsplit('_q', 1)[1]
    rows.append((cls, cfg, mode, seq, qp, d))
def metrics(d):
    P = lambda a, b: 100.0 * d[a] / d[b] if d[b] else float('nan')
    return [P('inter', 'area'), P('intra', 'area'), P('skip', 'inter'), P('merge', 'inter'), P('amvp', 'inter'),
            P('affine', 'inter'), P('sbtmvp', 'inter'), P('geo', 'inter'), P('trans', 'inter'),
            P('trans_frac', 'area'), P('trans_frac', 'trans'), P('trans_bi', 'trans'),
            P('hyp_int', 'hyp'), P('hyp_half', 'hyp'), P('hyp_quarter', 'hyp'), P('hyp_sixteenth', 'hyp'),
            d['mvabs16'] / 16.0 / d['hyp'] if d['hyp'] else float('nan')]
H = ['inter/A', 'intra/A', 'skip/I', 'merge/I', 'amvp/I', 'aff/I', 'sbt/I', 'geo/I', 'trans/I',
     'tfrac/A', 'tfrac/T', 'bi/T', 'h_int', 'h_half', 'h_qtr', 'h_16th', '|mv|']
mode_seq = '--seq' in sys.argv; byqp = '--qp' in sys.argv
selcls = sys.argv[sys.argv.index('--seq') + 1] if mode_seq else None
g = collections.defaultdict(list)
for cls, cfg, mode, seq, qp, d in rows:
    if mode_seq and cls != selcls: continue
    key = (cls, cfg) + ((seq,) if mode_seq else ()) + ((qp,) if byqp else ()) + (mode,)
    g[key].append(metrics(d))
print('%-34s n ' % 'group' + ' '.join('%7s' % h for h in H))
for k in sorted(g):
    v = g[k]; m = [sum(x[i] for x in v) / len(v) for i in range(len(H))]
    print('%-34s %-2d' % (' '.join(k), len(v)) + ' '.join('%7.2f' % x for x in m))
