"""OSPA and matching details for dash-end timestamps in milliseconds."""

OSPA_C = 450


def _assign(cost):
    """Min-cost assignment (Hungarian, O(n^2 m)) for an n x m matrix, n <= m.
    Returns the matched column for each row."""
    n, m = len(cost), len(cost[0])
    INF = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    col = [0] * n
    for j in range(1, m + 1):
        if p[j]:
            col[p[j] - 1] = j - 1
    return col


def ospa(true_f, pred_f, c=OSPA_C):
    """OSPA (order 1) between true and predicted dash-END times (ms):
    [sum over optimally matched pairs of min(|err|, c) + c * |#true - #pred|] / max(#true, #pred).
    0 = perfect, c = useless. Breakdown: hits (matched with |err| < c), misses,
    extras, and the abs errors of the hits."""
    m, n = len(true_f), len(pred_f)
    if m == 0 and n == 0:
        return 0.0, dict(hits=0, misses=0, extras=0, errs=[])
    if m == 0 or n == 0:
        return float(c), dict(hits=0, misses=m, extras=n, errs=[])
    a, b = (true_f, pred_f) if m <= n else (pred_f, true_f)
    cost = [[min(abs(x - y), c) for y in b] for x in a]
    col = _assign(cost)
    d = [cost[i][col[i]] for i in range(len(a))]
    errs = [x for x in d if x < c]
    val = (sum(d) + c * abs(m - n)) / max(m, n)
    return val, dict(hits=len(errs), misses=m - len(errs), extras=n - len(errs), errs=errs)
