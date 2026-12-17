"""Functions bound to the current section by transfer.bind."""
def sample_tree(a, x, p, c, step):
    delta = x[c] - x[p]
    length = np.linalg.norm(delta, axis=1)
    n = np.maximum(1, np.ceil(length / step).astype(int))
    j = np.repeat(np.arange(len(c)), n)
    f = (np.arange(len(j)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[j]
    return x[p[j]] + delta[j] * f[:, None]

def interp_tree(a, x, p, c):
    d = x[c] - x[p]
    l = np.linalg.norm(d, axis=1)
    n = np.maximum(1, np.ceil(l / 1.65).astype(int))
    j = np.repeat(np.arange(len(c)), n - 1)
    k = np.arange(len(j)) - np.repeat(np.cumsum(n - 1) - (n - 1), n - 1) + 1
    t = k / n[j]
    mid = x[p[j]] + d[j] * t[:, None]
    local = a[p[j], 2:5] * (1 - t[:, None]) + a[c[j], 2:5] * t[:, None]
    rad = a[p[j], 5] * (1 - t) + a[c[j], 5] * t
    src = np.r_[np.arange(len(x)), c[j]]
    v = np.vstack([x, mid])
    m = n - 1
    first = np.cumsum(m) - m + len(x)
    last = np.cumsum(m) - 1 + len(x)
    edge0 = np.r_[p[m == 0], p[m > 0], (np.arange(len(j)) + len(x))[k < n[j] - 1], last[m > 0]]
    edge1 = np.r_[c[m == 0], first[m > 0], (np.arange(len(j)) + len(x) + 1)[k < n[j] - 1], c[m > 0]]
    return (v, np.vstack([a[:, 2:5], local]), np.r_[a[:, 5], rad], src, edge0, edge1)

def propose(i, base, ori, tree, foreign, donor):
    cid = ids[i]
    path = Path(cohort[i]['input']) if donor == 'app2' else DIRS[donor] / (cid + '.swc')
    if not path.is_file():
        return None
    a, x, p, c = nodes(path, i)
    if not len(c):
        return None
    x, local, rad, src, e0, e1 = interp_tree(a, x, p, c)
    db = tree.query(x)[0]
    dn, j = ori.query(x)
    seeds = np.flatnonzero(dn < 2.75)
    if not len(seeds):
        return None
    l = np.linalg.norm(x[e1] - x[e0], axis=1)
    ok = l > 1e-05
    e0, e1, l = (e0[ok], e1[ok], l[ok])
    s = len(x)
    g = coo_matrix((np.r_[l, l, 0.08 + dn[seeds] * 1.2], (np.r_[e0, e1, np.full(len(seeds), s)], np.r_[e1, e0, seeds])), shape=(s + 1, s + 1)).tocsr()
    distance, parent = dijkstra(g, indices=s, limit=145.0, return_predecessors=True)
    distance = distance[:-1]
    parent = parent[:-1]
    root = parent == s
    parent[root] = -1
    used = np.flatnonzero(np.isfinite(distance))
    inside = np.zeros(s, bool)
    inside[used] = True
    cs = used[parent[used] >= 0]
    children = np.bincount(parent[cs], minlength=s)
    if not len(cs):
        return None
    bounds = np.floor(distance[cs] / 10) != np.floor(distance[parent[cs]] / 10)
    dest = cs[(db[cs] >= 3.1) & ((children[cs] != 1) | bounds)]
    if not len(dest):
        return None
    dp, ix = native.query(x)
    need = np.asarray(post[ix, i].toarray()).ravel()
    confidence = np.clip(need / np.maximum(0.01, top[ix]), 0, 1)
    known = dp < 5.0
    owner = np.where(known, confidence, 0.48)
    flank = foreign.query(x)[0] if foreign is not None else np.full(s, 30.0)
    danger = (flank < 3.3) & (owner < 0.77)
    high_risk = (flank < 2.5) & (owner < 0.5)
    opt = (nn.query(x)[0] < 2.6) | (rawkd.query(x)[0] < 1.8) & (mask.query(x)[0] < 3.0)
    multi = (nn.query(x)[0] < 2.2) & (rawkd.query(x)[0] < 2.3)
    result = []
    for t in dest:
        chain = []
        v = t
        while parent[v] >= 0:
            chain.append(v)
            v = parent[v]
        if not root[v]:
            continue
        chain = np.asarray([v, *reversed(chain)])
        away = db[chain] > 3.7
        if away.sum() < 4:
            continue
        outside = chain[away]
        leng = np.linalg.norm(np.diff(x[chain], axis=0), axis=1)
        effective = leng[away[1:]].sum()
        if effective < 6.0 or db[t] < 4.1:
            continue
        spatial = np.linalg.norm(x[t] - x[v])
        quality = float(np.mean(opt[outside]))
        ownership = float(np.mean(owner[outside]))
        risk = float(np.mean(danger[outside]))
        r2 = float(np.mean(high_risk[outside]))
        novel = float(np.mean(away))
        net = float(np.sum(known[outside]) / len(outside))
        distal = outside[-max(2, len(outside) // 3):]
        distal_score = float(np.mean(opt[distal]))
        distal_owner = float(np.mean(owner[distal]))
        shape = spatial / max(0.1, leng.sum())
        if quality < 0.35 or ownership < 0.3 or distal_score < 0.3 or (shape < 0.29) or (risk > 0.55) or (r2 > 0.35) or (novel < 0.48):
            continue
        rank = (quality + 0.15 * np.mean(multi[outside])) * (0.45 + 0.55 * ownership) * (0.4 + 0.6 * novel) * effective ** 0.45 * (1.0 - risk * 0.5)
        result.append((rank, chain, quality, ownership, risk, r2, effective, distal_score, distal_owner, novel, net, int(j[v])))
    return dict(name=donor, options=result, x=x, local=local, rad=rad, src=src, sw=a, db=db)

def cell(i):
    cid = ids[i]
    a, x, p, c = nodes(BASE / (cid + '.swc'), i)
    q = globalq[owners == i]
    if not len(q):
        return ({}, [])
    lo = q.min(0) - 165
    hi = q.max(0) + 165
    select = np.asarray(global_tree.query_ball_point((lo + hi) * 0.5, np.linalg.norm(hi - lo) * 0.5), int)
    local = globalq[select]
    other = select[(owners[select] != i) & np.all((local >= lo) & (local <= hi), axis=1)]
    foreign = cKDTree(globalq[other]) if len(other) else None
    tree = cKDTree(q)
    ori = cKDTree(x)
    paths = [v for name in DONORS if (v := propose(i, a, ori, tree, foreign, name)) is not None]
    ranked = sorted(((d, z) for d, rec in enumerate(paths) for z in rec['options']), key=lambda b: -b[1][0])
    audits = {}
    counts = {}
    for mode, (opt, own, tail, minlen, risk) in MODES.items():
        rows = a.tolist()
        maxid = int(a[:, 0].max())
        book = set()
        seen = {}
        records = []
        for di, z in ranked:
            score, ch, quality, owner, danger, verybad, length, distal, dt_owner, novel, known, attach = z
            b = paths[di]
            donor = b['name']
            original_ambiguous = donor in ('app2', '8398')
            if quality < opt or owner < own + 0.03 * original_ambiguous or dt_owner < tail or (danger > risk) or (verybad > risk * 0.65) or (distal < opt - 0.13) or (length < minlen):
                continue
            parent = int(a[attach, 0])
            chids = [(di, int(v)) for v in ch]
            common = [j for j, k in enumerate(chids) if k in seen]
            if common:
                j = common[-1]
                parent = seen[chids[j]]
                ch = ch[j + 1:]
            if len(ch) < 3:
                continue
            free = b['db'][ch] > 3.5
            pc = b['x'][ch][free]
            if len(pc) < 4:
                continue
            keyarr = np.floor(pc / 2.4 + 0.5).astype(int)
            stale = np.array([tuple(k) in book for k in keyarr])
            novel_n = ~stale
            if novel_n.sum() < 4 or stale.mean() > 0.13 or stale[-1]:
                continue
            first = maxid + 1
            attach_id = parent
            for v in ch:
                maxid += 1
                rows.append([maxid, 3, *b['local'][v], b['rad'][v], parent])
                parent = maxid
                seen[di, int(v)] = maxid
            for offset in OFFSETS:
                book.update(map(tuple, keyarr + offset))
            records.append(dict(source=donor, original_ids=b['sw'][b['src'][ch], 0].astype(int).tolist(), first=first, last=maxid, attach=attach_id, optical=quality, owner=owner, endpoint_owner=dt_owner, competing_fraction=danger, gain_length_um=float(length)))
        dest = OUT / mode / (cid + '.swc')
        np.savetxt(dest, rows, fmt=['%d', '%d', '%.8f', '%.8f', '%.8f', '%.5f', '%d'])
        audits[mode] = records
        counts[mode] = [len(records), len(rows) - len(a)]
    (OUT / 'audit' / (cid + '.json')).write_text(json.dumps(audits, separators=(',', ':')))
    return (cid, counts)
