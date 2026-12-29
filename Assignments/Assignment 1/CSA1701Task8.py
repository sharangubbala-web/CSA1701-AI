"""CSA1701 Assignment 1, Task 8. Run: python3 hospital_search.py  (needs numpy, scipy)"""
import heapq, random, sys
from collections import deque
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

SEED = 1701
sys.setrecursionlimit(10000)

def build_adjacency(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, c in edges:
        adj[u].append((v, c))
        adj[v].append((u, c))
    return adj

def path(parent, n):
    route = []
    while n is not None:
        route.append(n)
        n = parent[n]
    return route[::-1]

def bfs(adj, start, goal):
    if start == goal:
        return [start]
    queue, parent = deque([start]), {start: None}
    while queue:
        u = queue.popleft()
        for v, _ in adj[u]:
            if v not in parent:
                parent[v] = u
                if v == goal:
                    return path(parent, v)
                queue.append(v)
    return None

def iddfs(adj, start, goal):
    previous, limit = 0, 0
    while True:
        best, parent = {start: 0}, {start: None}
        def dls(u, depth):
            if u == goal:
                return True
            if depth == limit:
                return False
            for v, _ in adj[u]:
                if v not in best or depth + 1 < best[v]:
                    best[v] = depth + 1
                    parent[v] = u
                    if dls(v, depth + 1):
                        return True
            return False
        if dls(start, 0):
            return path(parent, goal)
        if len(best) == previous:
            return None
        previous, limit = len(best), limit + 1

def ucs(adj, start, goal):
    frontier, g, parent, explored = [(0, start)], {start: 0}, {start: None}, set()
    while frontier:
        cost_u, u = heapq.heappop(frontier)
        if u in explored:
            continue
        if u == goal:
            return path(parent, u)
        explored.add(u)
        for v, c in adj[u]:
            new = cost_u + c
            if v not in explored and (v not in g or new < g[v]):
                g[v] = new
                parent[v] = u
                heapq.heappush(frontier, (new, v))
    return None

def hospital(n, seed):
    """Locations 0..n-1: each section splits into 3, plus some side corridors.
    Location 0 is the pharmacy. Location n is a closed ward with no corridor."""
    rng = random.Random(seed)
    edges = [((i - 1) // 3, i, rng.randint(1, 10)) for i in range(1, n)]
    edges += [(i, i + 1, rng.randint(1, 10)) for i in range(1, n - 1) if rng.random() < 0.2]
    goal = rng.randrange(n // 2, n)
    return n + 1, edges, goal

def route_cost(adj, route):
    """Also checks that every step of the route is a real corridor."""
    total = 0
    for u, v in zip(route, route[1:]):
        costs = [c for w, c in adj[u] if w == v]
        assert costs, "route uses a missing corridor"
        total += min(costs)
    return total

def oracle(n, edges, start):
    """Independent answers from SciPy: fewest moves and least cost."""
    u, v, c = (np.array(x) for x in zip(*edges))
    m = csr_matrix((np.r_[c, c], (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    return dijkstra(m, indices=start, unweighted=True), dijkstra(m, indices=start)

def test(label, n, edges, start, goal):
    adj = build_adjacency(n, edges)
    moves, cost = oracle(n, edges, start)
    reachable = np.isfinite(moves[goal])
    expected = f"fewest moves={int(moves[goal])}, least cost={int(cost[goal])}" if reachable else "NO ROUTE"
    print(f"  {label}: {start} -> {goal}, expected {expected}")
    for name, search in (("BFS", bfs), ("IDDFS", iddfs), ("UCS", ucs)):
        route = search(adj, start, goal)
        if route is None:
            ok, actual = not reachable, "NO ROUTE"
        else:
            total = route_cost(adj, route)
            actual = f"moves={len(route) - 1} cost={total}"
            ok = reachable and route[0] == start and route[-1] == goal
            ok = ok and (total == cost[goal] if name == "UCS" else len(route) - 1 == moves[goal])
        print(f"    {name:6}{actual:24}{'PASS' if ok else 'FAIL'}")
        assert ok

def main():
    print("Small map (checked by hand)")
    # 0-1-3 has 2 moves, cost 20; 0-2-4-3 has 3 moves, cost 6; 5 is closed
    small = [(0, 1, 10), (1, 3, 10), (0, 2, 2), (2, 4, 2), (4, 3, 2)]
    test("reachable", 6, small, 0, 3)
    test("unreachable", 6, small, 0, 5)
    test("start = goal", 6, small, 0, 0)
    for size in (1000, 10000, 100000, 1000000):
        n, edges, goal = hospital(size, SEED)
        print(f"\nV={size} (+1 closed ward), E={len(edges)}, seed={SEED}")
        test("reachable", n, edges, 0, goal)
        test("unreachable", n, edges, 0, size)
        test("start = goal", n, edges, 0, 0)
    print("\nAll tests passed.")

if __name__ == "__main__":
    main()
