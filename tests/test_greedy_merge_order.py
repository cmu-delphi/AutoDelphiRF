"""Stage-2 greedy merge: the heap-based selection gives exactly the linear scan's evaluations and merges."""
import numpy as np
import pytest

from autodelphirf.revroute.pooling import bv_pinball as bv


def linear_scan_greedy(labels, nbrs, rows_of, delta_batch, merge_state, init_state):
    """The previous greedy_merge (open pools rebuilt and scanned with min at every step)."""
    owner = np.asarray(labels, int).copy()
    members = {int(l): np.flatnonzero(owner == l) for l in np.unique(owner)}
    state = {l: init_state(m) for l, m in members.items()}
    rows = {l: rows_of(m) for l, m in members.items()}
    first = {l: int(m.min()) for l, m in members.items()}
    next_id = max(members) + 1
    cache, blocked = {}, set()
    n_merges = n_evals = 0
    while True:
        open_ = [l for l in members if l not in blocked]
        if not open_:
            break
        a = min(open_, key=lambda l: (rows[l], first[l]))
        cands = sorted(set(owner[np.concatenate([nbrs[i] for i in members[a]])].tolist()) - {a}) \
            if any(len(nbrs[i]) for i in members[a]) else []
        todo = [c for c in cands if ((a, c) if a < c else (c, a)) not in cache]
        if todo:
            vals = delta_batch(state[a], [state[c] for c in todo])
            for c, v in zip(todo, vals):
                cache[(a, c) if a < c else (c, a)] = float(v)
            n_evals += len(todo)
        best, bestc = None, 0.0
        for c in cands:
            ch = cache[(a, c) if a < c else (c, a)]
            if ch < bestc - 1e-12 * abs(bestc):
                best, bestc = c, ch
        if best is None:
            blocked.add(a); continue
        new = next_id; next_id += 1
        m = np.sort(np.r_[members.pop(a), members.pop(best)])
        members[new] = m; owner[m] = new
        state[new] = merge_state(state.pop(a), state.pop(best))
        rows[new] = rows.pop(a) + rows.pop(best); first[new] = int(m.min())
        first.pop(a); first.pop(best)
        blocked -= {a, best}
        affected = set(owner[np.concatenate([nbrs[i] for i in m])].tolist()) if len(m) else set()
        blocked -= affected
        n_merges += 1
    out = np.zeros(len(owner), int)
    for k, l in enumerate(sorted(members, key=lambda l: first[l])):
        out[members[l]] = k
    return out, {"merges": n_merges, "pair_evaluations": n_evals}


def logged(fn, problem, tau):
    labels, ys, nbrs = problem
    model = bv.ExactPinballRisk(ys, nbrs, 2.0, representation="sparse")
    n = np.array([len(y) for y in ys])
    log = []
    def db(sa, scs):
        v = bv.exact_delta_batch(model, sa, scs, tau); log.append(("eval", sa[0], tuple(s[0] for s in scs), v.tobytes()))
        return v
    def ms(sa, sb):
        log.append(("merge", sa[0], sb[0])); return model.merge_state(sa, sb)
    part, stats = fn(labels, nbrs, lambda m: int(n[m].sum()), db, ms, model.init_state)
    return part, stats, log


def random_problem(seed):
    rng = np.random.default_rng(seed)
    U = int(rng.integers(2, 80))
    ys = [np.round(rng.normal(rng.normal(0, 2), 1, size=int(rng.integers(0, 12))), 1) for _ in range(U)]
    sym = rng.random() < 0.5
    nb = [set() for _ in range(U)]
    for u in range(U):
        for v in rng.choice(U, size=int(rng.integers(0, 6))):
            if v != u:
                nb[u].add(int(v))
                if sym:
                    nb[int(v)].add(u)
    nbrs = [np.array(sorted(s), int) for s in nb]
    labels = rng.integers(0, max(1, U // int(rng.integers(1, 4))), U)
    labels = np.unique(labels, return_inverse=True)[1]
    rows = [int(len(ys[u])) for u in range(U)]
    if rng.random() < 0.5:  # many equal row counts: ties broken by the first task
        ys = [np.round(rng.normal(size=int(rng.choice([2, 4]))), 1) for _ in range(U)]
    return labels, ys, nbrs


@pytest.mark.parametrize("seed", range(60))
def test_heap_greedy_matches_linear_scan(seed):
    problem = random_problem(seed)
    for tau in (0.1, 0.5, 0.9):
        a = logged(linear_scan_greedy, problem, tau)
        b = logged(bv.greedy_merge, problem, tau)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[2] == b[2]
