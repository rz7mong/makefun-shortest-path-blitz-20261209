"""Shortest Path Blitz — fastest solver (Python 3.13, stdlib only).

Reads one case from /input/<id>.in, writes answers to /output/<id>.out.
Never reads stdin, never writes answers to stdout.

Design (from the strategy brief, tuned 9 Dec 2026):
- C-level streaming parse (zip + islice over map(int, ...)): no giant
  int list, no data[i] indexing
- self-loops dropped at parse time (non-negative weights)
- adaptive algorithm: BFS when every weight is 0, Dial's circular
  buckets when max weight <= 2, Dijkstra otherwise
- adaptive heap in Dijkstra: plain tuple heap while the frontier is
  small (no shift/mask overhead), converted to bit-packed ints
  (dist << 15) | node once the heap passes 32 entries (N <= 25000)
- epoch-stamp dist validity in the Dijkstra branch (vis[v] == mark):
  no touched list and no reset loop between sources
- one Dijkstra per distinct source, early stop when its last target
  settles; touched-node reset in the Dial's/BFS branches
- duplicate (source, target) pairs answered once, string cached
- pure integers, INF = 1 << 60 (answers can pass 2**53, so no floats)
"""

import gc
import heapq
import os
import sys
from itertools import islice

INF = 1 << 60
MASK = 32767  # 2**15 - 1, N <= 25000 < 32768
HEAP_PACK_THRESH = 32  # convert tuple heap to bit-packed past this size


def solve(in_path, out_path):
    # C-level streaming parse: no giant int list, no data[i] indexing.
    # zip(it, it, it) pulls 3 consecutive ints per tuple, all in C.
    with open(in_path, "rb") as f:
        it = map(int, f.read().split())
    n = next(it)
    m = next(it)
    q = next(it)

    out = [None] * q

    if m == 0:
        # No edges at all: answer is 0 when s == t, else -1.
        for qi, (s, t) in enumerate(islice(zip(it, it), q)):
            out[qi] = "0" if s == t else "-1"
        with open(out_path, "w") as f:
            f.write("\n".join(out) + "\n")
        return

    adj = [[] for _ in range(n)]
    max_w = 0
    for u, v, w in islice(zip(it, it, it), m):
        if u == v:
            continue  # self-loop never shortens a path (weights >= 0)
        if w > max_w:
            max_w = w
        adj[u].append((v, w))

    # Group queries by source; s == t is answered 0 without any search.
    # by_src: source -> {target: [query indices]}
    by_src = {}
    for qi, (s, t) in enumerate(islice(zip(it, it), q)):
        if s == t:
            out[qi] = "0"
            continue
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [qi]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [qi]
            else:
                lst.append(qi)

    dist = [INF] * n
    touched = []

    if max_w == 0:
        # Every edge weighs 0: reachability only, distance 0 or -1.
        seen = bytearray(n)
        for s, tgts in by_src.items():
            targets = set(tgts)
            rem = len(targets)
            stack = [s]
            seen[s] = 1
            touched.append(s)
            while stack:
                u = stack.pop()
                if u in targets:
                    rem -= 1
                    if rem == 0:
                        break
                for v, _w in adj[u]:
                    if not seen[v]:
                        seen[v] = 1
                        touched.append(v)
                        stack.append(v)
            for t, qidxs in tgts.items():
                ans = "0" if seen[t] else "-1"
                for qi in qidxs:
                    out[qi] = ans
            for u in touched:
                seen[u] = 0
            touched.clear()
    elif max_w <= 2:
        # Dial's algorithm with circular buckets (B = max_w + 1).
        # All pushed distances stay within [cur, cur + max_w], so the
        # bucket index d % B never collides with a future distance.
        nbuckets = max_w + 1
        buckets = [[] for _ in range(nbuckets)]
        for s, tgts in by_src.items():
            targets = set(tgts)
            if len(targets) == 1:
                single = next(iter(targets))
                multi = False
            else:
                single = -1
                multi = True
            rem = len(targets)
            dist[s] = 0
            touched.append(s)
            buckets[0].append(s)
            pending = 1
            cur = 0
            while pending:
                b = buckets[cur % nbuckets]
                while not b:
                    cur += 1
                    b = buckets[cur % nbuckets]
                u = b.pop()
                pending -= 1
                if dist[u] != cur:
                    continue  # stale entry
                if multi:
                    if u in targets:
                        rem -= 1
                        if rem == 0:
                            break
                elif u == single:
                    break
                du = cur
                for v, w in adj[u]:
                    nd = du + w
                    if nd < dist[v]:
                        if dist[v] == INF:
                            touched.append(v)
                        dist[v] = nd
                        buckets[nd % nbuckets].append(v)
                        pending += 1
            for t, qidxs in tgts.items():
                dv = dist[t]
                ans = str(dv) if dv != INF else "-1"
                for qi in qidxs:
                    out[qi] = ans
            for u in touched:
                dist[u] = INF
            touched.clear()
            for b in buckets:
                del b[:]
    else:
        # Adaptive heap Dijkstra: start with a plain tuple heap (cheap
        # when the frontier is tiny: no shift/mask per pop/push) and
        # convert to bit-packed ints once the heap grows past
        # HEAP_PACK_THRESH (int compares win when the heap is large).
        # Epoch-stamp validity: vis[v] == mark means dist[v] is from the
        # current source, so no touched list and no reset loop.
        heappush = heapq.heappush
        heappop = heapq.heappop
        vis = [0] * n
        mark = 0
        for s, tgts in by_src.items():
            targets = set(tgts)
            if len(targets) == 1:
                single = next(iter(targets))
                multi = False
            else:
                single = -1
                multi = True
            rem = len(targets)
            mark += 1
            dist[s] = 0
            vis[s] = mark
            heap = [(0, s)]
            packed = False
            while heap:
                d, u = heappop(heap)
                if d != dist[u]:
                    continue  # stale entry
                if multi:
                    if u in targets:
                        rem -= 1
                        if rem == 0:
                            break
                elif u == single:
                    break
                to_pack = False
                for v, w in adj[u]:
                    nd = d + w
                    if vis[v] != mark:
                        vis[v] = mark
                        dist[v] = nd
                        heappush(heap, (nd, v))
                        if len(heap) > HEAP_PACK_THRESH:
                            to_pack = True
                    elif nd < dist[v]:
                        dist[v] = nd
                        heappush(heap, (nd, v))
                        if len(heap) > HEAP_PACK_THRESH:
                            to_pack = True
                if to_pack:
                    heap = [(dd << 15) | uu for dd, uu in heap]
                    packed = True
                    break
            if packed:
                while heap:
                    item = heappop(heap)
                    d = item >> 15
                    u = item & MASK
                    if d != dist[u]:
                        continue  # stale entry
                    if multi:
                        if u in targets:
                            rem -= 1
                            if rem == 0:
                                break
                    elif u == single:
                        break
                    for v, w in adj[u]:
                        nd = d + w
                        if vis[v] != mark:
                            vis[v] = mark
                            dist[v] = nd
                            heappush(heap, (nd << 15) | v)
                        elif nd < dist[v]:
                            dist[v] = nd
                            heappush(heap, (nd << 15) | v)
            for t, qidxs in tgts.items():
                ans = str(dist[t]) if vis[t] == mark else "-1"
                for qi in qidxs:
                    out[qi] = ans
            for u in touched:
                dist[u] = INF
            touched.clear()

    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")


def main(argv):
    gc.disable()
    # The grader mounts /input and /output in Docker; its process driver
    # instead sets MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR. SP_* overrides
    # exist for local benchmarking.
    in_dir = (
        os.environ.get("MAKEFUN_INPUT_DIR")
        or os.environ.get("SP_INPUT_DIR", "/input")
    )
    out_dir = (
        os.environ.get("MAKEFUN_OUTPUT_DIR")
        or os.environ.get("SP_OUTPUT_DIR", "/output")
    )
    if len(argv) > 1:
        case_id = argv[1]
    else:
        names = [nm for nm in os.listdir(in_dir) if nm.endswith(".in")]
        if len(names) != 1:
            raise SystemExit(
                "expected exactly one .in file in %s, found %d"
                % (in_dir, len(names))
            )
        case_id = names[0][:-3]
    in_path = os.path.join(in_dir, case_id + ".in")
    out_path = os.path.join(out_dir, case_id + ".out")
    os.makedirs(out_dir, exist_ok=True)
    solve(in_path, out_path)


if __name__ == "__main__":
    main(sys.argv)
