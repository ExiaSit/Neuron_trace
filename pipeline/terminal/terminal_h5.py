"""Functions bound to the current section by transfer.bind."""
def items(tr, f):
    p = tr.parent
    nc = np.bincount(p[1:], minlength=len(p))
    tails = []
    frows = []
    fp = BASEMODEL.predict_proba(f)[:, 1]
    reduced = np.c_[f[:, :38], f[:, 119:134], fp]
    for tip in np.flatnonzero((nc == 0) & (p >= 0)):
        chain = []
        u = tip
        while u != 0:
            chain.append(u)
            u = p[u]
            if nc[u] != 1:
                break
        ch = np.asarray(chain)
        lens = np.cumsum(tr.length[ch])
        step = np.unique(np.minimum(len(ch), 1 + np.searchsorted(lens, [5, 10, 18, 32, 60, 2000.0])))
        for k in step:
            if lens[k - 1] < 3.0:
                continue
            pts = ch[:k]
            w = tr.length[pts]
            features = reduced[pts]
            v = np.average(features, weights=w, axis=0)
            extra = np.column_stack([features[:, 19], features[:, 22], features[:, 30], features[:, 38], features[:, 40], features[:, -1]])
            context = [np.log1p(w.sum()), np.log1p(lens[-1]), k / len(ch), np.linalg.norm(tr.x[tip] - tr.x[p[ch[k - 1]]]) / (0.1 + w.sum()), len(ch)]
            frows.append(np.r_[context, v, features[0, :15], reduced[p[ch[k - 1]], :15], np.percentile(extra, [10, 50, 85], axis=0).ravel(), reduced[tip, -1]])
            tails.append(pts)
    return (np.asarray(frows, dtype='f4'), tails)
