"""Functions bound to the current section by transfer.bind."""
def gray(q):
    ix = np.clip(np.rint(q).astype('i'), 0, SH - 1)
    return H5[ix[:, 2], ix[:, 1], ix[:, 0]].astype('f4')

def normal(x):
    return x / np.maximum(1e-08, np.linalg.norm(x, axis=-1, keepdims=True))

def feat_one(i):
    cid = ids[i]
    f = OUT / (cid + '.npz')
    if f.is_file():
        return
    tr, sw = swc_tree(SOURCE / (cid + '.swc'), cohort[i])
    x, par, l = (tr.x, tr.parent, tr.length)
    d, k = SKDT.query(x)
    keys = CC[k]
    pq = np.c_[keys % SH[0], keys // SH[0] % SH[1], keys // (SH[0] * SH[1])]
    s = tr.tangent
    turn1 = normal(np.cross(s, np.eye(3)[np.argmin(np.abs(s), axis=1)]))
    turn2 = np.cross(s, turn1)
    core = gray(pq)
    se3 = []
    m = 8
    for rad in [1.1, 2.1, 4.0, 7.0]:
        vals = np.stack([gray(pq + rad * (np.cos(th) * turn1 + np.sin(th) * turn2) / PITCH) for th in np.arange(m) * np.pi * 2 / m])
        se3.append((vals.mean(0), vals.min(0), vals.max(0)))
    back = se3[-1][0]
    sc = np.sqrt(np.maximum(30, back))
    ff = [np.log1p(core), np.log1p(back), (core - back) / sc]
    for a, b, c in se3:
        ff.extend(((a - back) / sc, (b - back) / sc, (c - back) / sc))
    for rad in [2.0, 5.0]:
        u = gray(pq + rad * s / PITCH)
        v = gray(pq - rad * s / PITCH)
        ff.extend(((np.minimum(u, v) - back) / sc, (np.maximum(u, v) - back) / sc))
    dself, jself = REFSK[i].query(x)
    lo = x.min(0) - 35
    hi = x.max(0) + 35
    ix = np.flatnonzero(((BASE_P >= lo) & (BASE_P <= hi)).all(1) & (BASE_ID != i))
    do = cKDTree(BASE_P[ix]).query(x)[0] if len(ix) else np.full(len(x), 100.0)
    dg, index = GRID.query(x)
    col = PPOST[:, i]
    arr = np.zeros(len(GRID.data), 'f4')
    arr[col.indices] = col.data
    prob = arr[index]
    r = np.linalg.norm(x - SEED[i], axis=1)
    sd, sid = SEEDS.query(x, k=2)
    df = np.where(sid[:, 0] == i, sd[:, 1], sd[:, 0])
    hdegree = DEG[k]
    ds, ix = SKDT.query(x, k=12)
    dens = (ds < 4).sum(1)
    vals = np.column_stack([np.exp(-dself / 4.5), np.exp(-do / 4.5), np.exp(-dg / 5.0), prob, np.tanh((core - back) / (4 * sc)), np.tanh((se3[1][0] - back) / (3 * sc)), np.tanh(V0[k] / 4), np.log1p(hdegree) / 3, np.log1p(tr.rad) / 2])
    cx, dl, bl, bc, turn = contexts(par, l, x, vals)
    distal = np.zeros(len(x))
    longest = np.zeros(len(x))
    tip = np.ones(len(x))
    for j in range(len(x) - 1, 0, -1):
        p = par[j]
        distal[p] += l[j] + distal[j]
        longest[p] = max(longest[p], longest[j] + l[j])
        tip[p] = 0
    align = np.abs((normal(x - SEED[i]) * s).sum(1))
    a0 = np.clip(r / (dl + 1), 0, 3)
    tangent_to_native = np.minimum(REFSK[i].query(x + 7.0 * s)[0], REFSK[i].query(x - 7.0 * s)[0])
    feat = np.column_stack([np.clip(d, 0, 12), np.log1p(dself), np.log1p(do), np.log1p(dg), np.log1p(r), np.log1p(df), align, a0, np.log1p(dl), np.log1p(bl), np.log1p(bc), turn / (bc + 2.0), np.log1p(distal), np.log1p(longest), tip, np.log1p(tr.rad), hdegree, np.minimum(dens, 12), np.log1p(tangent_to_native), *ff, vals, cx])
    feat = np.clip(feat, -150, 150)
    assert np.isfinite(feat).all()
    np.savez_compressed(f, features=feat.astype('f2'), native=dself.astype('f2'))
