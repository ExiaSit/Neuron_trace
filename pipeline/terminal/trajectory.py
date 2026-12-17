"""Functions bound to the current section by transfer.bind."""
@njit(cache=True)
def contexts(p, L, X, values):
    n, m = values.shape
    out = np.zeros((n, m * 8), np.float32)
    length = np.zeros(n)
    pathlen = np.zeros(n)
    turn = np.zeros(n)
    bcount = np.zeros(n)
    dg = np.zeros(n, np.int32)
    for j in range(1, n):
        dg[p[j]] += 1
    for j in range(1, n):
        u = p[j]
        length[j] = length[u] + L[j]
        bcount[j] = bcount[u] + int(dg[u] >= 2)
        pathlen[j] = L[j] if dg[u] != 1 else L[j] + pathlen[u]
        turn[j] = turn[u]
        v = p[u]
        if v >= 0:
            d = X[j] - X[u]
            prev = X[u] - X[v]
            angle = 1.0 - np.dot(d, prev) / (max(0.001, L[j]) * max(0.001, L[u]))
            turn[j] += max(0.0, angle) * (0.3 + 1.8 * int(dg[u] > 1))
    for k, scale in enumerate([10.0, 35.0, 95.0, 240.0]):
        off = k * 2 * m
        mass = np.zeros(n)
        for j in range(n):
            u = p[j]
            dec = np.exp(-L[j] / scale) if u >= 0 else 0.0
            for h in range(m):
                out[j, off + h] = (out[u, off + h] * dec if u >= 0 else 0.0) + (1 - dec) * values[j, h]
            mass[j] = max(0.05, min(4.0, L[j]))
            out[j, off + m:off + 2 * m] = values[j] * mass[j]
        for j in range(n - 1, 0, -1):
            u = p[j]
            dec = np.exp(-L[j] / scale)
            out[u, off + m:off + 2 * m] += dec * out[j, off + m:off + 2 * m]
            mass[u] += mass[j] * dec
        for j in range(n):
            out[j, off + m:off + 2 * m] /= mass[j]
    return (out, length, pathlen, bcount, turn)
