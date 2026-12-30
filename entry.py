"""Railway designer: slime-mould growth + greedy coverage, detour and cut-off repair.

    python entry.py city.json network.json

Strategy: grow a mesh with the tube-flow model (as blob.py), then spend the
remaining "budget" where it buys the three tests: coverage branches into
uncovered population, chords that shorten peak-to-peak trips, and bypasses
that take bridges off the counted peaks.
"""
import json, sys, math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import dijkstra, connected_components

# ---- growth (same model as blob.py) -------------------------------------
FOOD, FLOW, SEED, MU, STEPS, DT, HALF = 110, 3.0, 1, 1.8, 240, 0.5, 30.0


def food(people, peaks):
    X, F = np.array(people, float), np.array(peaks, float)
    for x in X[np.argsort(-X[:, 2], kind="stable")]:
        if len(F) >= FOOD:
            break
        if np.hypot(*(F - x[:2]).T).min() > 1.4:
            F = np.vstack([F, x[:2]])
    return F


def grow(P):
    k, rng = len(P), np.random.default_rng(SEED)
    pts = [(x, y) for r, y in enumerate(np.arange(-HALF, HALF + 1, 3 ** .5 / 2))
           for x in np.arange(-HALF + (r % 2) / 2, HALF + 1, 1.0)]
    pts = np.clip(np.array(pts) + rng.uniform(-.25, .25, (len(pts), 2)), -HALF, HALF)
    X = np.vstack([P, pts[cKDTree(P).query(pts)[0] > .5]]); n = len(X)
    e = np.array(sorted({(min(a, b), max(a, b)) for t in Delaunay(X).simplices for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}))
    L = np.hypot(*(X[e[:, 0]] - X[e[:, 1]]).T); e, L = e[L < 2.5], L[L < 2.5]
    D, (i, j), g = 1 + .01 * rng.standard_normal(len(e)), e.T, n - 1
    B = np.zeros((g, k)); B[:k] = -FLOW / (k - 1); B[np.arange(k), np.arange(k)] = FLOW
    leak = coo_matrix((np.full(g, 1e-12), (range(g), range(g))), shape=(g, g))
    for _ in range(STEPS):
        w = D / L
        A = coo_matrix((np.r_[-w, -w, w, w], (np.r_[i, j, i, j], np.r_[j, i, i, j])), shape=(n, n)).tocsr()[:g, :g]
        p = np.zeros((n, k)); p[:g] = splu((A + leak).tocsc()).solve(B)
        q = np.abs(w[:, None] * (p[i] - p[j])) ** MU
        D = D + DT * ((q / (1 + q)).mean(axis=1) - D)
    return X, e[D > 1e-3]


# ---- helpers -------------------------------------------------------------
def seg_samples(p, q, ds=0.12):
    d = math.dist(p, q)
    m = max(2, int(d / ds) + 1)
    return p[None, :] + (q - p)[None, :] * (np.linspace(0, 1, m)[:, None])


def build_graph(X, edges):
    """Return (data, indices, indptr) csr for scipy csgraph, weights = km."""
    n = len(X)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    w = np.concatenate([np.hypot(*(X[edges[:, 0]] - X[edges[:, 1]]).T)] * 2)
    from scipy.sparse import csr_matrix
    return csr_matrix((w, (src, dst)), shape=(n, n))


def add_node(X, edges, p):
    X.append(list(p))
    return len(X) - 1


# ---- main ----------------------------------------------------------------
def main():
    city = json.load(open(sys.argv[1]))
    people = np.array(city["people"], float)
    peaks = np.array(city["peaks"], float)
    n_peaks = len(peaks)

    Xf, ef = grow(food(people, peaks))
    X = [tuple(r) for r in Xf]
    edges = [tuple(int(v) for v in r) for r in ef]

    # --- coverage booster -------------------------------------------------
    # sample track points per edge; cell covered if within 1 km of a sample
    rng = np.random.default_rng(7)
    people_xy, pop = people[:, :2], people[:, 2]
    tree_pts = []          # flat sample points
    edge_of = []           # edge index for each sample (for splitting later, unused now)
    for ei, (a, b) in enumerate(edges):
        tree_pts.append(seg_samples(np.array(X[a]), np.array(X[b])))
    TP = np.vstack(tree_pts)
    covered = cKDTree(TP).query(people_xy)[0] <= 1.0
    cov_pop = pop[covered].sum() / pop.sum()

    # candidate spurs: from nearest track point to each uncovered cell
    un_idx = np.where(~covered & (pop > 150))[0]
    if len(un_idx):
        # anchors: nearest sample point on track for each uncovered cell
        d, si = cKDTree(TP).query(people_xy[un_idx])
        anchors = TP[si]
        cells = people_xy[un_idx]
        # direction: from anchor through cell, extended ~1.2 km past it
        dirs = cells - anchors
        nrm = np.linalg.norm(dirs, axis=1, keepdims=True); nrm[nrm == 0] = 1
        dirs = dirs / nrm
        ext = 2.6
        ends = cells + dirs * ext
        starts = anchors - dirs * 0.3   # start slightly before the cell side
        ends = np.clip(ends, -30.0, 30.0)
        starts = np.clip(starts, -30.0, 30.0)
        # dedupe roughly by rounding endpoints
        cand = {}
        for s, t in zip(starts, ends):
            key = (round(s[0]), round(s[1]), round(t[0]), round(t[1]))
            if key not in cand:
                cand[key] = (s, t)
        cands = list(cand.values())
        # precompute covered-cell sets per candidate
        ctree = cKDTree(people_xy)
        cand_cells = []
        for s, t in cands:
            sp = seg_samples(s, t)
            ids = set()
            for p in sp:
                ids.update(ctree.query_ball_point(p, 1.0))
            cand_cells.append(sorted(ids))
        covered_flag = covered.copy()
        # greedy: add best gain/length until marginal ratio too low
        budget_ratio = 3600.0   # people gained per km of track, tuned on practice cities
        cov_cap = 0.81
        added = 0
        while added < 140 and cov_pop < cov_cap:
            best, best_score = -1, budget_ratio
            if pop[covered_flag].sum() / pop.sum() >= cov_cap:
                break
            gains = np.zeros(len(cands))
            for ci, ids in enumerate(cand_cells):
                if not ids:
                    continue
                g = pop[ids][~covered_flag[ids]].sum()
                if g <= 0:
                    continue
                ln = math.dist(*cands[ci])
                sc = g / ln
                if sc > best_score:
                    best_score, best = sc, ci
            if best < 0:
                break
            s, t = cands[best]
            # attach: split the edge nearest the start point, or link to nearest node
            # find nearest existing node to s
            dnodes = cKDTree(np.array(X)).query(s)[0]
            ni = int(dnodes[0]) if np.ndim(dnodes) else int(dnodes)
            # actually query returns (dist, idx)
            dist_arr, idx_arr = cKDTree(np.array(X)).query(s)
            ni = int(idx_arr)
            a = add_node(X, edges, s)
            b = add_node(X, edges, t)
            edges.append((ni, a)); edges.append((a, b))
            # mark newly covered cells
            for cid in cand_cells[best]:
                covered_flag[cid] = True
            # also mark cells near the whole spur
            sp = seg_samples(np.array(X[a]), np.array(X[b]))
            ids2 = set()
            for p in sp:
                ids2.update(ctree.query_ball_point(p, 1.0))
            covered_flag[list(ids2)] = True
            cand_cells[best] = []
            added += 1
        cov_pop = pop[covered_flag].sum() / pop.sum()

    # --- graph for detour / cut-off --------------------------------------
    def current_graph():
        return build_graph(np.array(X), np.array(edges))

    G = current_graph()
    n = len(X)

    def peak_detour():
        pk_nodes = list(range(n_peaks))
        D = dijkstra(G, directed=False, indices=pk_nodes)
        S = cdist(peaks, peaks)
        iu = np.triu_indices(n_peaks, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = D[iu[0], iu[1]] / S[iu]
        r = r[np.isfinite(r)]
        return float(np.mean(r))

    DETOUR_TARGET = 1.34
    # chord pass: connect euclid-close node pairs that are network-far
    node_xy = np.array(X)
    treeN = cKDTree(node_xy)
    pairs = treeN.query_pairs(3.5)
    if pairs:
        pairs = list(pairs)
        rng.shuffle(pairs)
        tried = 0
        while peak_detour() > DETOUR_TARGET and tried < 400:
            improved = False
            Dm = dijkstra(G, directed=False, indices=list(range(n_peaks)))
            S = cdist(peaks, peaks)
            iu = np.triu_indices(n_peaks, 1)
            ratio = Dm[iu[0], iu[1]] / np.maximum(S[iu], 1e-9)
            order = np.argsort(-ratio)
            # worst peak pair -> walk its path, find closest euclid node pair across it
            for oi in order[:12]:
                a, b = int(iu[0][oi]), int(iu[1][oi])
                # reconstruct path via predecessors
                dist, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
                path = []
                cur = b
                while cur != a and cur >= 0:
                    path.append(cur); cur = pred[cur]
                path.append(a)
                # candidate chord endpoints: node pairs on path euclid-close
                Pth = node_xy[path]
                bestc, bestd = None, 1e9
                # subsample path
                for ii in range(0, len(path), 2):
                    for jj in range(ii + 3, min(len(path), ii + 60), 3):
                        dd = math.dist(Pth[ii], Pth[jj])
                        if dd < bestd and dd > 0.5:
                            bestd, bestc = dd, (path[ii], path[jj])
                if bestc and bestd < 4.0:
                    u, v = bestc
                    if not G[u, v]:
                        edges.append((u, v)); G = current_graph(); improved = True
                        break
            if not improved:
                break
            tried += 1

    # --- cut-off repair ----------------------------------------------------
    # bad bridge = removal splits peaks into two non-empty groups
    import networkx as nx
    Gg = nx.Graph()
    Gg.add_nodes_from(range(n))
    Gg.add_edges_from(edges)
    CUT_TARGET = 0.020
    for _ in range(80):
        bridges = list(nx.bridges(Gg))
        if not bridges:
            break
        # component label without each bridge is costly; approximate:
        # remove all bridges, label components, peaks per component
        H = Gg.copy(); H.remove_edges_from(bridges)
        comp = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
        pkcomp = [comp.get(i, -1) for i in range(n_peaks)]
        # a bridge is bad if the two sides hold different peak sets
        bad = []
        for u, v in bridges:
            cu, cv = comp[u], comp[v]
            pu = {pkcomp[i] for i in range(n_peaks) if pkcomp[i] == cu}
            pv = {pkcomp[i] for i in range(n_peaks) if pkcomp[i] == cv}
            # count peaks strictly on each side
            nu = sum(1 for i in range(n_peaks) if pkcomp[i] == cu)
            nv = sum(1 for i in range(n_peaks) if pkcomp[i] == cv)
            if nu > 0 and nv > 0:
                bad.append((u, v, math.dist(X[u], X[v])))
        if not bad:
            break
        # add cheapest bypass per bad bridge: nearest node pair across the cut
        added_any = False
        for u, v, d in sorted(bad, key=lambda t: t[2])[:25]:
            # find nodes near u-side and v-side that are euclid close
            # side of u = comp[u] after bridge removal
            side_u = {x for x in comp if comp[x] == comp[u]}
            # candidate: neighbors within 4 km on opposite sides
            best = None; bestd = 9
            for a in [u] + list(Gg[u]):
                for b in [v] + list(Gg[v]):
                    dd = math.dist(X[a], X[b])
                    if 0.3 < dd < bestd and (a, b) not in Gg.edges and a != b:
                        # ensure a on u side, b on v side (approx by comp labels)
                        if comp.get(a) == comp[u] and comp.get(b) == comp[v]:
                            bestd, best = dd, (a, b)
            if best is None:
                # widen: any node within 5km of u on u-side, nearest on v-side
                cand_a = [x for x in side_u if math.dist(X[x], X[u]) < 6]
                treev = cKDTree(np.array([X[x] for x in cand_a])) if cand_a else None
                if treev is not None:
                    dv, iv = treev.query(X[v])
                    a = cand_a[int(iv)]
                    # find b near v on v side
                    side_v = [x for x in comp if comp[x] == comp[v] and x != a]
                    if side_v:
                        tb = cKDTree(np.array([X[x] for x in side_v]))
                        db, ib = tb.query(X[a])
                        b = side_v[int(ib)]
                        if db < 8:
                            best = (a, b)
            if best:
                edges.append(best); Gg.add_edge(*best); added_any = True
        if not added_any:
            break
        G = current_graph()

    # --- prune low-value twigs --------------------------------------------
    # Remove leaf edges whose uniquely-covered population is small, while the
    # total covered share stays above SAFE_COV. Leaf edges cannot lie on any
    # peak-to-peak path, so detour is untouched; bridges only decrease.
    try:
        node_arr = np.array(X)
        edge_arr = np.array(edges)
        # samples per edge with edge ids
        all_sp, all_eid = [], []
        for ei, (a, b) in enumerate(edges):
            sp = seg_samples(node_arr[a], node_arr[b], ds=0.15)
            all_sp.append(sp); all_eid += [ei] * len(sp)
        TP2 = np.vstack(all_sp); EID = np.array(all_eid)
        # for each cell: set of covering edge ids
        cell_edges = [set() for _ in range(len(people_xy))]
        tree2 = cKDTree(TP2)
        for ci, p in enumerate(people_xy):
            for si in tree2.query_ball_point(p, 1.0):
                cell_edges[ci].add(int(EID[si]))
        edge_cells = [[] for _ in range(len(edges))]
        for ci, es in enumerate(cell_edges):
            for e in es:
                edge_cells[e].append(ci)
        edge_set = set(range(len(edges)))
        deg = np.zeros(len(X), int)
        adj = [[] for _ in range(len(X))]
        for a, b in edges:
            deg[a] += 1; deg[b] += 1
            adj[a].append(b); adj[b].append(a)
        alive = [True] * len(edges)
        covered_now = sum(pop[c] for c in range(len(pop)) if cell_edges[c])
        SAFE_COV = 0.78
        peak_set = set(range(n_peaks))
        edges_before = list(edges)

        def edge_loss(ei):
            return sum(pop[c] for c in edge_cells[ei] if len(cell_edges[c]) == 1)

        # exact scorer (same math as the kit's check.py, all peaks as 'at')
        def kgraph(el):
            G = nx.Graph()
            for i, p in enumerate(node_arr):
                G.add_node(i, xy=(float(p[0]), float(p[1])))
            for a, b in el:
                if a == b:
                    continue
                G.add_edge(int(a), int(b), km=math.dist(node_arr[a], node_arr[b]), kind="track")
            return G

        peak_xy = [list(map(float, p)) for p in peaks]

        def kscore(el):
            G = kgraph(el)
            if not all(p in G for p in range(n_peaks)):
                return {"error": "peak missing"}
            try:
                comp = nx.node_connected_component(G, 0)
            except Exception:
                return {"error": "no component"}
            if any(p not in comp for p in range(n_peaks)):
                return {"error": "peaks disconnected"}
            G = G.subgraph(comp).copy()
            track = [(u, v) for u, v, d in G.edges(data=True)]
            length = sum(G[u][v]["km"] for u, v in track)
            pts = []
            for u, v in track:
                p, q = np.array(G.nodes[u]["xy"]), np.array(G.nodes[v]["xy"])
                m = max(2, int(math.dist(p, q) / 0.05) + 1)
                pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
            Xp = np.vstack(pts)
            treeP = cKDTree(Xp)
            near = treeP.query(people_xy)[0] <= 1.0
            people_near = float(pop[near].sum() / pop.sum())
            at = list(range(n_peaks))
            Gc = build_graph(node_arr, np.array(el))
            # restrict to peaks' component for distances
            Dm = dijkstra(Gc, directed=False, indices=at)
            S = cdist(np.array(peak_xy), np.array(peak_xy))
            iu = np.triu_indices(n_peaks, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = Dm[iu[0], iu[1]] / S[iu]
            rr = rr[np.isfinite(rr)]
            mean_detour = float(np.mean(rr)) if len(rr) else 9e9
            bridges = list(nx.bridges(G))
            H = G.copy(); H.remove_edges_from(bridges)
            part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
            # peaks per block
            pk_blocks = [part[p] for p in at]
            T = nx.Graph(); T.add_nodes_from(set(part.values()))
            held = {}
            for b in pk_blocks:
                held[b] = held.get(b, 0) + 1
            for u, v in bridges:
                T.add_edge(part[u], part[v], km=G[u][v]["km"])
            low = 0.0; total = len(at)
            for c in nx.connected_components(T):
                root = next(iter(c))
                below = {}; par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
                order = list(nx.dfs_postorder_nodes(T, root))
                for u in order:
                    below[u] = below.get(u, 0) + held.get(u, 0)
                    if u in par:
                        below[par[u]] = below.get(par[u], 0) + below[u]
                        if 0 < below[u] < total:
                            low += T[u][par[u]]["km"]
            return {"length_km": length, "people_near": people_near,
                    "mean_detour": mean_detour, "cut_off_share": low / max(length, 1e-9)}

        for _round in range(40):
            # collect removable leaf edges with losses
            cand = []
            for ei, (a, b) in enumerate(edges):
                if not alive[ei]:
                    continue
                la, lb = deg[a] == 1, deg[b] == 1
                if la == lb:
                    continue
                leaf, other = (a, b) if la else (b, a)
                if leaf in peak_set or (other in peak_set and deg[other] <= 1):
                    continue
                l = edge_loss(ei)
                if covered_now - l >= SAFE_COV * pop.sum():
                    cand.append((l, ei, leaf, other))
            if not cand:
                break
            cand.sort()
            removed = 0
            for l, ei, leaf, other in cand:
                if not alive[ei]:
                    continue
                # re-check still a leaf
                if deg[leaf] != 1:
                    continue
                l2 = edge_loss(ei)
                if covered_now - l2 < SAFE_COV * pop.sum():
                    continue
                # remove
                alive[ei] = False
                deg[leaf] -= 1; deg[other] -= 1
                adj[leaf].remove(other); adj[other].remove(leaf)
                for c in edge_cells[ei]:
                    if ei in cell_edges[c]:
                        cell_edges[c].discard(ei)
                        if not cell_edges[c]:
                            covered_now -= pop[c]
                removed += 1
            if not removed:
                break
        # --- phase 2: remove redundant (non-bridge) edges -------------------
        # A cycle edge carries no peak-to-peak obligation by itself; drop the
        # longest ones whose unique coverage is tiny, keeping every scored
        # proxy inside its margin.
        edge_ids = [ei for ei in range(len(edges)) if alive[ei]]
        base = kscore([edges[i] for i in edge_ids])
        if "error" not in base:
            for _round in range(10):
                edge_ids = [ei for ei in range(len(edges)) if alive[ei]]
                Gx = nx.Graph(); Gx.add_nodes_from(range(len(X)))
                Gx.add_edges_from([tuple(edges[i]) for i in edge_ids])
                bridges = {tuple(sorted(e)) for e in nx.bridges(Gx)}
                cands = []
                for ei in edge_ids:
                    a, b = edges[ei]
                    if tuple(sorted((a, b))) in bridges:
                        continue
                    l = edge_loss(ei)
                    if l < 350:
                        cands.append((math.dist(node_arr[a], node_arr[b]), ei))
                if not cands:
                    break
                cands.sort(reverse=True)
                batch = [ei for _, ei in cands[:30]]
                ok = False
                for size in (len(batch), 10):
                    if size == 0:
                        continue
                    trial = [ei for ei in edge_ids if ei not in set(batch[:size])]
                    m = kscore([edges[i] for i in trial])
                    if ("error" not in m and m["people_near"] >= SAFE_COV
                            and m["mean_detour"] <= DETOUR_TARGET + 0.015
                            and m["cut_off_share"] <= CUT_TARGET + 0.004
                            and m["length_km"] < base["length_km"] - 1):
                        for ei in batch[:size]:
                            alive[ei] = False
                            for c in edge_cells[ei]:
                                cell_edges[c].discard(ei)
                                if not cell_edges[c]:
                                    covered_now -= pop[c]
                        edge_ids = trial
                        base = m
                        ok = True
                        break
                if not ok:
                    break
            print(f"[entry] phase2 base len={base['length_km']:.0f} cov={base['people_near']:.3f} det={base['mean_detour']:.3f} cut={base['cut_off_share']:.3f}", file=sys.stderr)

        # rebuild edges list, verify all peaks share one component
        new_edges = [e for ei, e in enumerate(edges) if alive[ei]]
        Gp = build_graph(node_arr, np.array(new_edges))
        ncomp, labels = connected_components(Gp, directed=False)
        ok = all(labels[p] == labels[0] for p in range(n_peaks))
        if ok:
            edges = new_edges
            cov_pop = covered_now / pop.sum()
            print(f"[entry] pruned to {len(edges)} edges, cov={cov_pop:.3f}", file=sys.stderr)
        else:
            print("[entry] prune reverted: peak disconnect", file=sys.stderr)
    except Exception as ex:
        print(f"[entry] prune skipped: {ex}", file=sys.stderr)

    # --- write -------------------------------------------------------------
    tot = sum(math.dist(X[a], X[b]) for a, b in edges)
    print(f"[entry] nodes={len(X)} edges={len(edges)} length={tot:.0f}km cov={cov_pop:.3f} detour={peak_detour():.3f}", file=sys.stderr)
    out = {"nodes": [list(map(float, p)) for p in X],
           "links": [[int(a), int(b)] for a, b in edges],
           "peaks": list(range(n_peaks))}
    json.dump(out, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
