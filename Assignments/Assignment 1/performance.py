"""CSA1701 Task 9. Run: python3 performance.py  (keep hospital_search.py beside it)"""
import heapq, time, statistics, csv
from collections import deque
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hospital_search as hs

RUNS = 5
SIZES = (1000, 10000, 100000, 1000000)

# Each counted_* function is the Task 8 search with counters added.
# It returns (route, generated, expanded, max_frontier, stored)

def counted_bfs(adj, start, goal):
    queue, parent = deque([start]), {start: None}
    exp, big = 0, 1
    while queue:
        u = queue.popleft(); exp += 1
        for v, _ in adj[u]:
            if v not in parent:
                parent[v] = u
                if v == goal:
                    return hs.path(parent, v), len(parent) - 1, exp, big, len(parent)
                queue.append(v)
                big = max(big, len(queue))

def counted_iddfs(adj, start, goal):
    gen = exp = deepest = stored = previous = limit = 0
    while True:
        best, parent = {start: 0}, {start: None}
        def dls(u, depth):
            nonlocal gen, exp, deepest
            deepest = max(deepest, depth + 1)     # calls on the stack
            if u == goal:
                return True
            if depth == limit:
                return False
            exp += 1
            for v, _ in adj[u]:
                if v not in best or depth + 1 < best[v]:
                    best[v] = depth + 1; parent[v] = u; gen += 1
                    if dls(v, depth + 1):
                        return True
            return False
        found = dls(start, 0)
        stored = max(stored, len(best))
        if found:
            return hs.path(parent, goal), gen, exp, deepest, stored
        if len(best) == previous:
            return None, gen, exp, deepest, stored
        previous, limit = len(best), limit + 1

def counted_ucs(adj, start, goal):
    frontier, g, parent, explored = [(0, start)], {start: 0}, {start: None}, set()
    gen, big = 0, 1
    while frontier:
        cost_u, u = heapq.heappop(frontier)
        if u in explored:
            continue
        if u == goal:
            return hs.path(parent, u), gen, len(explored), big, len(g)
        explored.add(u)
        for v, c in adj[u]:
            new = cost_u + c
            if v not in explored and (v not in g or new < g[v]):
                g[v] = new; parent[v] = u; gen += 1
                heapq.heappush(frontier, (new, v))
                big = max(big, len(frontier))

ALGOS = (("BFS", hs.bfs, counted_bfs), ("IDDFS", hs.iddfs, counted_iddfs),
         ("UCS", hs.ucs, counted_ucs))
rows = []
for size in SIZES:
    n, edges, goal = hs.hospital(size, hs.SEED)
    adj = hs.build_adjacency(n, edges)
    moves, cost = hs.oracle(n, edges, 0)
    for name, search, counted in ALGOS:
        route, gen, exp, frontier, stored = counted(adj, 0, goal)
        times = []
        for _ in range(RUNS):
            t = time.perf_counter()
            result = search(adj, 0, goal)
            times.append((time.perf_counter() - t) * 1000)
            assert result == route
        total = hs.route_cost(adj, route)
        rows.append(dict(V=size, algorithm=name, generated=gen, expanded=exp,
            max_frontier=frontier, stored=stored, depth=len(route) - 1, cost=total,
            fewest_moves="yes" if len(route) - 1 == moves[goal] else "no",
            least_cost="yes" if total == cost[goal] else "no",
            mean_ms=round(statistics.mean(times), 3), sd_ms=round(statistics.stdev(times), 3)))
        print(rows[-1], flush=True)

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

def graph(key, title, file):
    plt.figure(figsize=(6, 3.2))
    for (name, *_), style in zip(ALGOS, ("o-", "s--", "^:")):
        plt.loglog(SIZES, [r[key] for r in rows if r["algorithm"] == name], style, label=name)
    plt.title(title); plt.xlabel("States (V)"); plt.grid(True, which="both", alpha=.3)
    plt.legend(); plt.tight_layout(); plt.savefig(file, dpi=170); plt.close()

graph("mean_ms", "Mean execution time (ms)", "g_time.png")
graph("generated", "Nodes generated", "g_generated.png")
graph("max_frontier", "Maximum frontier size", "g_frontier.png")
graph("stored", "States held in tables", "g_stored.png")
