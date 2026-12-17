"""Functions bound to the current section by transfer.bind."""
def cell(i):
    c = ids[i]
    output = NEW / (c + '.npz')
    if output.exists():
        return
    tr, sw = swc_tree(SOURCE / (c + '.swc'), cohort[i])
    x = tr.x
    ds, ix = CLOUD.query(x, k=20)
    sample = LOGIT[ix].astype('f')
    w = np.exp(-0.5 * (ds / 2.8) ** 2)
    val = (sample * w).sum(1) / np.maximum(0.0001, w.sum(1))
    peak = (np.exp(-0.5 * (ds / 1.8) ** 2) / (1 + np.exp(-np.clip(sample, -20, 20)))).max(1)
    a = sample[:, 0]
    flat = [a, val, peak, np.min(ds, 1), np.max(sample, 1), np.min(sample, 1)]
    for kd, xx in RIDGES:
        d, j = kd.query(x, k=6)
        dt = xx[j[:, [-1]]] - xx[j[:, [0]]]
        axis = normal(dt[:, 0, :])
        fit = np.abs((axis * tr.tangent).sum(1))
        dif = np.clip(d[:, 0], 0, 50)
        flat.extend((np.log1p(dif), fit, np.exp(-dif / 3) * fit))
    vals = np.column_stack([1 / (1 + np.exp(-np.clip(a, -20, 20))), 1 / (1 + np.exp(-np.clip(val, -20, 20))), peak, flat[8], flat[11], flat[14]])
    cx, _, _, _, _ = contexts(tr.parent, tr.length, tr.x, vals)
    d = np.load(OLD / (c + '.npz'))
    f = np.column_stack([d['features'], *flat, vals, cx]).astype('f2')
    assert np.isfinite(f).all()
    np.savez_compressed(output, features=f, native=d['native'])
