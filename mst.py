"""Prim and Kruskal minimum spanning tree benchmark - Python 3.

Run:  python mst.py > python.csv

Kruskal:  O(E log E) = O(E log V) time, O(V + E) memory
Prim:     O(E log V) time with a binary heap, O(V + E) memory
"""

import heapq
import sys
import time
from operator import itemgetter

# ---------- benchmark settings (the same in every language) ----------

SEED = 12345
MAX_WEIGHT = 1_000_000
SPARSE_EDGES_PER_VERTEX = 4
SAMPLES = 5
WARMUP_SECONDS = 0.3
SAMPLE_SECONDS = 0.1

SPARSE_SIZES = [1000, 5000, 10000, 50000, 100000]
DENSE_SIZES = [100, 250, 500, 1000, 1500]


# ---------- graph ----------

class Random:
    """Park-Miller generator: gives the same numbers in all five languages."""

    def __init__(self):
        self.state = SEED

    def next_int(self, limit):
        self.state = self.state * 48271 % 2147483647
        return self.state % limit

    def next_weight(self):
        return self.next_int(MAX_WEIGHT) + 1


class Graph:
    def __init__(self, vertex_count, edges):
        self.vertex_count = vertex_count
        self.edges = edges  # edge list of (u, v, weight), used by Kruskal
        self.adjacency = [[] for _ in range(vertex_count)]  # (to, weight), used by Prim
        for u, v, weight in edges:
            self.adjacency[u].append((v, weight))
            self.adjacency[v].append((u, weight))


def make_sparse_graph(n):
    """A random tree (so the graph is connected) plus random extra edges."""
    random = Random()
    edges = []
    for v in range(1, n):
        u = random.next_int(v)
        edges.append((u, v, random.next_weight()))
    while len(edges) < n * SPARSE_EDGES_PER_VERTEX:
        u = random.next_int(n)
        v = random.next_int(n)
        if u != v:
            edges.append((u, v, random.next_weight()))
    return Graph(n, edges)


def make_dense_graph(n):
    """Complete graph: every pair of vertices is connected."""
    random = Random()
    edges = [(u, v, random.next_weight()) for u in range(n) for v in range(u + 1, n)]
    return Graph(n, edges)


# ---------- Kruskal ----------

def find_root(parent, x):
    """Union-find lookup with path halving."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def kruskal(graph):
    n = graph.vertex_count
    parent = list(range(n))
    size = [1] * n
    total = 0
    used = 0

    for u, v, weight in sorted(graph.edges, key=itemgetter(2)):  # O(E log E)
        a = find_root(parent, u)
        b = find_root(parent, v)
        if a == b:
            continue  # this edge would close a cycle

        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        total += weight
        used += 1
        if used == n - 1:
            break
    return total


# ---------- Prim ----------

def prim(graph):
    n = graph.vertex_count
    adjacency = graph.adjacency
    in_tree = [False] * n
    best = [float("inf")] * n
    best[0] = 0
    heap = [(0, 0)]  # (weight, vertex)
    total = 0
    used = 0

    while heap and used < n:
        weight, u = heapq.heappop(heap)
        if in_tree[u]:
            continue  # outdated heap entry

        in_tree[u] = True
        total += weight
        used += 1

        for to, edge_weight in adjacency[u]:
            if not in_tree[to] and edge_weight < best[to]:
                best[to] = edge_weight
                heapq.heappush(heap, (edge_weight, to))
    return total


# ---------- measurement ----------

def sample(algorithm, graph, min_seconds):
    """Repeats the algorithm for at least min_seconds, returns seconds per run."""
    runs = 0
    start = time.perf_counter()
    while True:
        weight = algorithm(graph)
        runs += 1
        elapsed = time.perf_counter() - start
        if elapsed >= min_seconds:
            return elapsed / runs, weight


def measure(name, algorithm, kind, graph):
    sample(algorithm, graph, WARMUP_SECONDS)  # warm-up, not recorded
    times = []
    weight = 0
    for _ in range(SAMPLES):
        seconds, weight = sample(algorithm, graph, SAMPLE_SECONDS)
        times.append(seconds)
    times.sort()

    print(
        f"Python,{name},{kind},{graph.vertex_count},{len(graph.edges)},"
        f"{times[SAMPLES // 2] * 1000:.4f},{times[0] * 1000:.4f},{weight}",
        flush=True,
    )


def benchmark(kind, graph):
    print(f"Python: {kind} V={graph.vertex_count} E={len(graph.edges)}", file=sys.stderr, flush=True)
    measure("Kruskal", kruskal, kind, graph)
    measure("Prim", prim, kind, graph)


def main():
    print("language,algorithm,graph,vertices,edges,median_ms,min_ms,mst_weight", flush=True)
    for n in SPARSE_SIZES:
        benchmark("sparse", make_sparse_graph(n))
    for n in DENSE_SIZES:
        benchmark("dense", make_dense_graph(n))


if __name__ == "__main__":
    main()
