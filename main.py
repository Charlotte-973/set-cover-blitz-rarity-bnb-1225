"""Exact minimum set cover, tuned for least CPU.

Input/output contract
---------------------
The grader places exactly one file ``/input/<id>.in`` and expects the
answers in ``/output/<id>.out`` (same id).  For local testing the
directories may be overridden with the ``MAKEFUN_INPUT_DIR`` and
``MAKEFUN_OUTPUT_DIR`` environment variables; without them the grader
paths are used.  The input holds T instances; each instance gives a
universe of U elements (0..U-1) and M subsets.  For every instance we
write the exact minimum number of subsets whose union is the whole
universe, or -1 when some element belongs to no subset.

Algorithm
---------
Everything is a Python int bitmask (U <= 40), so union, difference and
population count are single big-int operations.

1.  Parse the whole file with one ``map(int, data.split())`` sweep and
    build subset masks on the fly.  If the union of all subsets is not
    the universe the answer is -1 immediately.  Duplicate and empty
    subsets are dropped; a subset equal to the universe answers 1.
2.  Cheap bounds first.  A greedy cover (repeatedly take the subset
    covering the most still-uncovered elements) gives an upper bound.
    A counting lower bound comes from the subset sizes sorted
    descending: the smallest k whose k largest sizes sum to at least
    U.  When the bounds meet, the instance is done with no search.
3.  Otherwise reduce the instance: drop dominated subsets (a subset
    of another subset can always be swapped for the larger one) and
    drop redundant elements (if every subset covering element a also
    covers element b, covering a automatically covers b, so b
    imposes no extra constraint).  The greedy bound is refreshed on
    the reduced instance.
4.  Relabel the remaining elements in increasing degree (number of
    subsets containing them).  After relabelling, the uncovered
    element contained in the fewest subsets is simply the lowest set
    bit of the uncovered mask, and a greedy packing bound (elements
    no two of which share a subset; each needs its own subset in any
    cover) is a short lowest-bit loop over precomputed conflict
    masks.  Candidate subsets for branching are pre-sorted by a
    rarity score, ``sum(1 + 2/degree(e))`` over their elements, so
    subsets covering rare elements are tried first -- this finds
    optimal covers far sooner than size order alone.
5.  Iterative-deepening decision search: for k = lower bound,
    lower bound + 1, ... (never reaching the greedy upper bound,
    which is already achievable), decide whether k subsets can cover
    the reduced universe with a depth-first branch-and-bound:

    * branch on the lowest uncovered element (fewest covering
      subsets; an element in exactly one subset is forced, which
      subsumes essential-element forcing);
    * skip candidates whose newly covered count is below what the
      remaining budget's largest subset sizes could still make up;
    * prune with the counting bound (uncovered count against the
      prefix sums of the largest subset sizes) and, when the budget
      is close to that bound, with the packing bound;
    * memoise uncovered masks already proven uncoverable with a
      given budget, so transpositions are explored once.

    The first k that succeeds is the optimum; if every k below the
    greedy bound fails, the greedy bound itself is optimal.

The search is exact and deterministic: all orderings are fixed
functions of the input, with no randomness, clocks, or hashing order
dependence (sets are only used for membership/deduplication, never
iterated into the result in a way that affects the answer).

Revision note
-------------
The first version scanned element orderings and re-sorted candidates
at every search node, which dominated the running time on the
practice batches.  This revision relabels elements so branching and
packing are lowest-set-bit operations, pre-sorts candidates once by
rarity score, adds the prefix-sum counting bound with a minimum-gain
candidate filter, makes the packing bound conditional on the budget
being near the counting bound, and binds hot structures as default
arguments so the recursive search reads locals instead of closure
cells.  On the kit practice batches this cut the solve time roughly
fourfold; the algorithm and its exactness argument are unchanged.
"""

import os
from os import listdir, path


def _greedy_ub(sets, target):
    """Size of a greedy cover of target mask using sets."""
    uncovered = target
    ub = 0
    while uncovered:
        best_gain = 0
        best = 0
        for s in sets:
            g = (s & uncovered).bit_count()
            if g > best_gain:
                best_gain = g
                best = s
        uncovered &= ~best
        ub += 1
    return ub


def _rarity_scores(sets, u):
    """score[s] = sum over elements e in s of (1 + 2/degree(e))."""
    degree = [0] * u
    for s in sets:
        m = s
        while m:
            b = m & -m
            degree[b.bit_length() - 1] += 1
            m ^= b
    score = {}
    for s in sets:
        m = s
        tot = 0.0
        while m:
            b = m & -m
            tot += 1.0 + 2.0 / degree[b.bit_length() - 1]
            m ^= b
        score[s] = tot
    return score


def _maximal(sets):
    """Keep only subsets not contained in another subset."""
    sets = sorted(sets, key=int.bit_count, reverse=True)
    kept = []
    for s in sets:
        for t in kept:
            if s | t == t:  # s is a subset of t
                break
        else:
            kept.append(s)
    return kept


def solve_instance(u, masks):
    """Exact minimum cover size for universe size u, or -1."""
    full = (1 << u) - 1
    union = 0
    for s in masks:
        union |= s
    if union != full:
        return -1

    sets = list({s for s in masks if s})
    if full in sets:
        return 1

    ub = _greedy_ub(sets, full)
    sizes = sorted((s.bit_count() for s in sets), reverse=True)
    prefix = [0]
    for x in sizes:
        prefix.append(prefix[-1] + x)
    lb = 1
    while prefix[lb] < u:
        lb += 1
    if lb >= ub:
        return ub

    # --- Reductions -------------------------------------------------
    sets = _maximal(sets)

    # Redundant elements: b is redundant if some other remaining
    # element a is covered only by subsets that also cover b.
    cover_of = [0] * u  # bitmask over subset indices covering e
    for i, s in enumerate(sets):
        m = s
        while m:
            b = m & -m
            cover_of[b.bit_length() - 1] |= 1 << i
            m ^= b
    cover_size = [c.bit_count() for c in cover_of]
    by_cover = sorted(range(u), key=lambda e: cover_size[e])
    remaining = full
    for b in range(u):
        if not (remaining >> b) & 1:
            continue
        cb = cover_of[b]
        for a in by_cover:
            if cover_size[a] > cover_size[b]:
                break
            if a != b and (remaining >> a) & 1 and cover_of[a] | cb == cb:
                remaining &= ~(1 << b)
                break

    if remaining != full:
        sets = _maximal(list({s & remaining for s in sets if s & remaining}))
        g = _greedy_ub(sets, remaining)
        if g < ub:
            ub = g

    # --- Relabel remaining elements by increasing degree ------------
    degree = [0] * u
    for s in sets:
        m = s
        while m:
            b = m & -m
            degree[b.bit_length() - 1] += 1
            m ^= b
    elems = [e for e in range(u) if (remaining >> e) & 1]
    elems.sort(key=lambda e: degree[e])
    remap = [0] * u
    for i, e in enumerate(elems):
        remap[e] = i
    u2 = len(elems)
    full2 = (1 << u2) - 1
    relabeled = []
    for s in sets:
        ns = 0
        m = s
        while m:
            b = m & -m
            ns |= 1 << remap[b.bit_length() - 1]
            m ^= b
        relabeled.append(ns)
    sets = relabeled

    sizes = sorted((s.bit_count() for s in sets), reverse=True)
    prefix = [0]
    for x in sizes:
        prefix.append(prefix[-1] + x)
    lb = 1
    while prefix[lb] < u2:
        lb += 1
    # lb_by_pop[p] = counting lower bound for p uncovered elements.
    lb_by_pop = [0] * (u2 + 1)
    for p in range(1, u2 + 1):
        k = 1
        while prefix[k] < p:
            k += 1
        lb_by_pop[p] = k

    conflict = [0] * u2  # conflict[e] = union of subsets containing e
    by_element = [[] for _ in range(u2)]
    for s in sets:
        m = s
        while m:
            b = m & -m
            e = b.bit_length() - 1
            conflict[e] |= s
            by_element[e].append(s)
            m ^= b
    # Rarity score: subsets covering rare elements first.
    score = _rarity_scores(sets, u2)
    for lst in by_element:
        lst.sort(key=score.__getitem__, reverse=True)

    # Packing lower bound on the reduced, relabeled instance.
    rest = full2
    pack = 0
    while rest:
        e = (rest & -rest).bit_length() - 1
        pack += 1
        rest &= ~conflict[e]
    if pack > lb:
        lb = pack
    if lb >= ub:
        return ub

    failed = {}  # uncovered mask -> largest budget proven insufficient

    def dfs(uncovered, budget, pop,
            by_element=by_element, conflict=conflict, prefix=prefix,
            lb_by_pop=lb_by_pop, failed=failed):
        if not uncovered:
            return True
        if budget == 1:
            e = (uncovered & -uncovered).bit_length() - 1
            for s in by_element[e]:
                if s & uncovered == uncovered:
                    return True
            return False
        seen = failed.get(uncovered)
        if seen is not None and seen >= budget:
            return False
        if pop > prefix[budget]:
            failed[uncovered] = budget
            return False
        if budget <= lb_by_pop[pop] + 1:
            # Packing bound: greedily pack uncovered elements that
            # pairwise share no subset; each needs its own subset.
            rest = uncovered
            pack = 0
            while rest:
                e = (rest & -rest).bit_length() - 1
                pack += 1
                if pack > budget:
                    failed[uncovered] = budget
                    return False
                rest &= ~conflict[e]
        e = (uncovered & -uncovered).bit_length() - 1
        # A candidate must newly cover at least this many elements,
        # or even the largest remaining subsets cannot finish.
        need = pop - prefix[budget - 1]
        for s in by_element[e]:  # rarity order, pre-sorted above
            g = (s & uncovered).bit_count()
            if g < need:
                continue
            if dfs(uncovered & ~s, budget - 1, pop - g):
                return True
        if failed.get(uncovered, -1) < budget:
            failed[uncovered] = budget
        return False

    for k in range(lb, ub):
        failed.clear()
        if dfs(full2, k, u2):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = [n for n in listdir(in_dir) if n.endswith(".in")]
    if not names:
        names = listdir(in_dir)
    name = sorted(names)[0]
    with open(path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        out_lines.append(str(solve_instance(u, masks)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs(out_dir, exist_ok=True)
    with open(path.join(out_dir, stem + ".out"), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
