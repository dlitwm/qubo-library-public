import math
from itertools import product

import networkx as nx
import numpy as np

rng = np.random.default_rng


def _count_triangles(G: nx.Graph) -> int:
    try:
        return sum(nx.triangles(G).values()) // 3
    except Exception:
        tri = 0
        for i in G.nodes():
            nbrs = set(G.neighbors(i))
            for j in nbrs:
                if j <= i:
                    continue
                for k in nbrs.intersection(G.neighbors(j)):
                    if k <= j:
                        continue
                    tri += 1
        return tri


def _ensure_regular_degree(n: int, d: int, auto_fix: bool = True) -> tuple[int, int]:
    """
    Ensure a d-regular graph on n nodes can exist.
    Return (d_used, delta), where delta = d_used - d.
    Raise ValueError if auto_fix is false and n*d is odd.
    """
    if not (0 <= d <= n - 1):
        raise ValueError(f"d must be in [0, {n-1}]; got d={d}")
    if (n * d) % 2 == 0:
        return d, 0
    if not auto_fix:
        raise ValueError(f"n*d must be even (n={n}, d={d})")
    # Adjust the degree by the smallest possible amount.
    if d + 1 <= n - 1:
        return d + 1, +1
    if d - 1 >= 0:
        return d - 1, -1
    raise ValueError(f"No valid degree for n={n} and d={d}")


def random_regular_pos_adj(
    n=100,
    d=3,
    wmin=0.0,
    wmax=1.0,
    seed=0,
    tries=200,
    forbid_bipartite=True,
    auto_fix=True,
):
    assert wmin <= wmax
    r = rng(seed)
    d_used, delta = _ensure_regular_degree(n, d, auto_fix=auto_fix)

    bestG, best_tri = None, 10**9
    for _ in range(tries):
        G = nx.random_regular_graph(d_used, n, seed=int(r.integers(1 << 30)))
        if forbid_bipartite and nx.is_bipartite(G):
            continue
        tri = _count_triangles(G)
        if tri < best_tri:
            bestG, best_tri = G, tri
        if tri == 0:
            break
    if bestG is None:
        bestG = G
        best_tri = _count_triangles(G)

    W = np.zeros((n, n), dtype=float)
    for u, v in bestG.edges():
        W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))
    np.fill_diagonal(W, 0.0)
    info = {
        "n": n,
        "d_original": d,
        "d_used": d_used,
        "d_delta": delta,
        "triangles": best_tri,
        "bipartite": nx.is_bipartite(bestG),
    }
    return W, info


def torus_pos_with_diagonals_adj(n=100, diag_prob=0.3, wmin=0.0, wmax=1.0, seed=0):
    """
    2D torus with additional diagonals and nonnegative real weights.
    """
    assert wmin <= wmax
    r = rng(seed)
    m = max(3, round(math.sqrt(n)))
    G2 = nx.grid_2d_graph(m, m, periodic=True)
    mapping = {node: i for i, node in enumerate(G2.nodes())}
    G = nx.relabel_nodes(G2, mapping)
    N = m * m
    W = np.zeros((N, N), dtype=float)

    # Base edges
    for u, v in G.edges():
        W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))

    # Diagonals
    nodes2d = [(i // m, i % m) for i in range(N)]
    pos2idx = {p: i for i, p in enumerate(nodes2d)}
    for rr in range(m):
        for cc in range(m):
            if r.random() < diag_prob:
                u = pos2idx[(rr, cc)]
                v = pos2idx[((rr + 1) % m, (cc + 1) % m)]
                if u != v:
                    W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))
            if r.random() < diag_prob:
                u = pos2idx[(rr, cc)]
                v = pos2idx[((rr + 1) % m, (cc - 1) % m)]
                if u != v:
                    W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))
    np.fill_diagonal(W, 0.0)
    info = {"n": N, "m": m, "diag_prob": diag_prob}
    return W, info


def planted_bisection_pos_adj(
    n=100,
    d=3,
    wmin=0.0,
    wmax=1.0,
    eta=0.45,
    jitter=0.0,
    seed=1,
    tries=200,
    forbid_bipartite=True,
):
    """
    Planted structure with nonnegative real weights:
    - Cross-partition edges: wmax; within-partition edges: wmin.
    - Swap categories with probability eta (noise).
    - Optionally add jitter in [-jitter, +jitter], then clip to [wmin, wmax].
    """
    assert n % 2 == 0 and 0 <= eta <= 0.5 and wmin <= wmax
    r = rng(seed)

    bestG, best_tri = None, 10**9
    for _ in range(tries):
        G = nx.random_regular_graph(d, n, seed=int(r.integers(1 << 30)))
        if forbid_bipartite and nx.is_bipartite(G):
            continue
        tri = _count_triangles(G)
        if tri < best_tri:
            bestG, best_tri = G, tri
        if tri == 0:
            break
    if bestG is None:
        bestG = G
        best_tri = _count_triangles(G)

    sigma = np.ones(n, dtype=int)
    sigma[n // 2 :] = -1
    W = np.zeros((n, n), dtype=float)
    for u, v in bestG.edges():
        base = wmax if sigma[u] != sigma[v] else wmin
        if r.random() < eta:
            base = wmin if base == wmax else wmax
        if jitter > 0.0:
            base = np.clip(base + float(r.uniform(-jitter, jitter)), wmin, wmax)
        W[u, v] = W[v, u] = float(base)
    np.fill_diagonal(W, 0.0)
    info = {
        "n": n,
        "d": d,
        "eta": eta,
        "wmin": wmin,
        "wmax": wmax,
        "triangles": best_tri,
        "bipartite": nx.is_bipartite(bestG),
    }
    return W, info


def lexico_blowup_pos_adj(
    n_base=25,
    d=3,
    t=4,
    wmin=0.0,
    wmax=1.0,
    seed=2,
    minimize_triangles=True,
    forbid_bipartite=True,
):
    """
    Lexicographic blow-up (G composed with I_t) with nonnegative real weights.
    Each base edge receives one uniform weight and generates t*t edges.
    """
    assert wmin <= wmax
    r = rng(seed)
    bestG, best_tri = None, 10**9
    tries = 200 if minimize_triangles else 1
    for _ in range(tries):
        G = nx.random_regular_graph(d, n_base, seed=int(r.integers(1 << 30)))
        if forbid_bipartite and nx.is_bipartite(G):
            continue
        tri = _count_triangles(G)
        if tri < best_tri:
            bestG, best_tri = G, tri
        if tri == 0:
            break
    if bestG is None:
        bestG = G
        best_tri = _count_triangles(G)

    n = n_base * t
    W = np.zeros((n, n), dtype=float)
    for u, v in bestG.edges():
        w = float(r.uniform(wmin, wmax))
        for a, b in product(range(t), range(t)):
            iu = u * t + a
            jv = v * t + b
            W[iu, jv] = W[jv, iu] = w
    np.fill_diagonal(W, 0.0)
    info = {
        "n": n,
        "d_eff": d * t,
        "t": t,
        "triangles_base": best_tri,
        "bipartite_base": nx.is_bipartite(bestG),
    }
    return W, info


def chimera_pos_broken_bipartite(L=3, add_intra=0.1, wmin=0.0, wmax=1.0, seed=3):
    """
    Chimera topology (C_L) with nonnegative real weights and extra intra-side edges
    (which break bipartiteness).
    """
    assert wmin <= wmax
    r = rng(seed)

    def node_id(rw, cl, side, k):
        return 8 * (rw * L + cl) + (k if side == 0 else 4 + k)

    n = 8 * L * L
    W = np.zeros((n, n), dtype=float)

    # Standard couplings (bipartite)
    for rw in range(L):
        for cl in range(L):
            # Intra-cell: K_{4,4}
            for a in range(4):
                for b in range(4):
                    u = node_id(rw, cl, 0, a)
                    v = node_id(rw, cl, 1, b)
                    W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))
            # Vertical couplings (left side)
            if rw + 1 < L:
                for k in range(4):
                    u = node_id(rw, cl, 0, k)
                    v = node_id(rw + 1, cl, 0, k)
                    W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))
            # Horizontal couplings (right side)
            if cl + 1 < L:
                for k in range(4):
                    u = node_id(rw, cl, 1, k)
                    v = node_id(rw, cl + 1, 1, k)
                    W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))

    # Additional intra-side edges (break bipartiteness)
    ids_left = [
        node_id(rw, cl, 0, k) for rw in range(L) for cl in range(L) for k in range(4)
    ]
    ids_right = [
        node_id(rw, cl, 1, k) for rw in range(L) for cl in range(L) for k in range(4)
    ]

    def add_intras(ids):
        m = len(ids)
        num = max(1, int(add_intra * m)) if add_intra > 0 else 0
        for _ in range(num):
            u_idx, v_idx = int(r.integers(0, m)), int(r.integers(0, m))
            if u_idx == v_idx:
                continue
            u, v = ids[u_idx], ids[v_idx]
            if u == v:
                continue
            W[u, v] = W[v, u] = float(r.uniform(wmin, wmax))

    add_intras(ids_left)
    add_intras(ids_right)

    np.fill_diagonal(W, 0.0)
    info = {"n": n, "L": L, "add_intra": add_intra}
    return W, info


def _jit(rng, base, jitter, wmin, wmax):
    if jitter <= 0:
        return base
    return float(np.clip(base + rng.uniform(-jitter, jitter), wmin, wmax))


def complete_bimodal_iid(n, p_high=0.5, wmin=0.0, wmax=1.0, jitter=0.0, seed=None):
    rng = np.random.default_rng(seed)
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            base = wmax if rng.random() < p_high else wmin
            w = _jit(rng, base, jitter, wmin, wmax)
            W[i, j] = W[j, i] = w
    return W


def complete_lognormal_iid(
    n, wmin=0.0, wmax=1.0, sigma=2.0, quantile_clip=0.995, seed=None
):
    """
    Complete graph with strongly varying positive i.i.d. weights.

    Weights are sampled from a lognormal distribution and then scaled to
    [wmin, wmax] using a high quantile. This produces heavy tails without
    allowing individual outliers to dominate the instance.
    """
    assert wmin <= wmax
    assert sigma > 0
    assert 0 < quantile_clip <= 1

    rng = np.random.default_rng(seed)
    num_edges = n * (n - 1) // 2
    raw = rng.lognormal(mean=0.0, sigma=sigma, size=num_edges)
    scale = np.quantile(raw, quantile_clip)
    if scale <= 0:
        scale = np.max(raw)
    if scale <= 0:
        scaled = np.zeros_like(raw)
    else:
        scaled = np.clip(raw / scale, 0.0, 1.0)
    weights = wmin + (wmax - wmin) * scaled

    W = np.zeros((n, n), dtype=float)
    upper_i, upper_j = np.triu_indices(n, k=1)
    W[upper_i, upper_j] = weights
    W[upper_j, upper_i] = weights
    return W


def complete_circulant_two_level(
    n, frac_high=0.5, wmin=0.0, wmax=1.0, jitter=0.0, seed=None
):
    rng = np.random.default_rng(seed)
    high = set()
    for d in range(1, (n // 2) + 1):
        if rng.random() < frac_high:
            high.add(d)
            high.add((n - d) % n)
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = (j - i) % n
            base = wmax if d in high else wmin
            W[i, j] = W[j, i] = _jit(rng, base, jitter, wmin, wmax)
    return W


def complete_hierarchical(
    n, levels=5, wmin=0.0, wmax=1.0, decay=0.7, jitter=0.02, seed=None
):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    splits, groups = [], [idx]
    for _ in range(levels):
        new_groups = []
        for g in groups:
            m = len(g)
            if m <= 1:
                new_groups.append(g)
                continue
            cut = m // 2
            G1, G2 = g[:cut], g[cut:]
            new_groups += [G1, G2]
            splits.append((set(G1), set(G2)))
        groups = new_groups
    a = [decay**ell for ell in range(levels)]
    W = np.zeros((n, n), dtype=float)
    for (S, T), a_l in zip(splits, a):
        for u in S:
            for v in T:
                W[u, v] += a_l
                W[v, u] += a_l
    if W.max() > 0:
        W = (W / W.max()) * (wmax - wmin) + wmin
    for i in range(n):
        for j in range(i + 1, n):
            W[i, j] = W[j, i] = _jit(rng, W[i, j], jitter, wmin, wmax)
    np.fill_diagonal(W, 0.0)
    return W


def complete_frustrated_triangles(
    n, heavy_frac=0.3, overlap=0.8, wmin=0.0, wmax=1.0, jitter=0.02, seed=None
):
    rng = np.random.default_rng(seed)
    m_heavy = max(1, int(heavy_frac * n))
    W = np.full((n, n), wmin, dtype=float)
    np.fill_diagonal(W, 0.0)
    weights = np.ones(n, dtype=float)
    for _ in range(m_heavy):
        alpha = 1.0 / max(1e-9, (1 - overlap))
        probs = weights**alpha
        probs /= probs.sum()
        tri = rng.choice(n, 3, replace=False, p=probs)
        i, j, k = tri
        for u, v in [(i, j), (j, k), (i, k)]:
            W[u, v] = W[v, u] = wmax
        weights[tri] *= 1.2
    if jitter > 0:
        for i in range(n):
            for j in range(i + 1, n):
                W[i, j] = W[j, i] = _jit(rng, W[i, j], jitter, wmin, wmax)
    return W
