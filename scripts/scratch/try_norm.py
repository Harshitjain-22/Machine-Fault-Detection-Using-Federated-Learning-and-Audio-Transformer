"""Ad-hoc: density-normalised kNN scores and feature ensembles (scores on test, exploration only)."""
import sys; from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / 'src'), str(R / 'scripts')]
import numpy as np
from run_week2 import load_embeddings
from msguard.dcase import list_clips
from msguard.knn import DomainKNN, _min_dist
from msguard.metrics import dcase_section_metrics, harmonic_mean
M = ['fan', 'valve', 'bearing']; EMBS = ['melx', 'clf_s0', 'clf_s1', 'clf_s2']
def loo(b):
    d2 = (b**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * b @ b.T; np.fill_diagonal(d2, np.inf)
    return np.sqrt(np.maximum(d2, 0)).min(1)
cache, meta = {}, {}
for m in M:
    cl = list_clips(R / 'data' / 'raw', m)
    tr = {d: [i for i, c in enumerate(cl) if c.split == 'train' and c.domain == d] for d in ('source', 'target')}
    te = [i for i, c in enumerate(cl) if c.split == 'test']
    meta[m] = (np.array([cl[i].anomaly for i in te]), np.array([cl[i].domain for i in te]))
    for e in EMBS:
        E = load_embeddings(m, cl, e); knn = DomainKNN(1, 'source').fit({d: E[tr[d]] for d in tr})
        z = (E[te] - knn.mu) / knn.sd
        cache[(m, e)] = {d: (_min_dist(b, z, 1), np.median(loo(b))) for d, b in knn.banks.items()}
    print('cached', m, flush=True)
def score(m, e, norm):
    return np.min([s / (med if norm else 1) for s, med in cache[(m, e)].values()], 0)
for embs in (['melx'], ['clf_s0'], ['clf_s1'], ['clf_s2'], ['melx', 'clf_s0'], EMBS):
    for norm in (0, 1):
        allv, out = [], []
        for m in M:
            ss = [score(m, e, norm) for e in embs]
            s = ss[0] if len(ss) == 1 else sum((x - x.mean()) / x.std() for x in ss)
            met = dcase_section_metrics(s, *meta[m]); allv += met.values()
            out.append(m + ' ' + ' '.join(f'{v:.3f}' for v in met.values()))
        print(f"{'+'.join(embs):28s} norm={norm} hmean {harmonic_mean(allv):.4f} | " + ' | '.join(out), flush=True)
