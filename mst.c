/*
 * Prim and Kruskal minimum spanning tree benchmark - C
 *
 * Build:  gcc -O2 -o mst mst.c
 * Run:    ./mst > c.csv
 *
 * Kruskal:  O(E log E) = O(E log V) time, O(V + E) memory
 * Prim:     O(E log V) time with a binary heap, O(V + E) memory
 */
#define _POSIX_C_SOURCE 199309L

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_seconds(void) {
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
}
#else
#include <time.h>
static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}
#endif

/* ---------- benchmark settings (the same in every language) ---------- */

#define SEED 12345
#define MAX_WEIGHT 1000000
#define SPARSE_EDGES_PER_VERTEX 4
#define SAMPLES 5
#define WARMUP_SECONDS 0.3
#define SAMPLE_SECONDS 0.1

static const int SPARSE_SIZES[] = {1000, 5000, 10000, 50000, 100000};
static const int DENSE_SIZES[] = {100, 250, 500, 1000, 1500};
#define SIZE_COUNT 5

/* ---------- graph ---------- */

typedef struct {
    int u, v, weight;
} Edge;

typedef struct {
    int to, weight;
} Neighbor;

typedef struct {
    int vertex_count;
    int edge_count;
    Edge *edges;         /* edge list, used by Kruskal */
    int *first;          /* neighbors of u: neighbors[first[u]] .. neighbors[first[u + 1] - 1] */
    Neighbor *neighbors; /* adjacency list, used by Prim */
} Graph;

static void *checked_malloc(size_t size) {
    void *memory = malloc(size);
    if (memory == NULL) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    return memory;
}

/* Park-Miller generator: gives the same numbers in all five languages. */
static long long random_state = SEED;

static int random_int(int limit) {
    random_state = random_state * 48271 % 2147483647;
    return (int)(random_state % limit);
}

static int random_weight(void) {
    return random_int(MAX_WEIGHT) + 1;
}

static void add_edge(Graph *graph, int u, int v, int weight) {
    Edge *edge = &graph->edges[graph->edge_count++];
    edge->u = u;
    edge->v = v;
    edge->weight = weight;
}

static void build_adjacency(Graph *graph) {
    int n = graph->vertex_count;
    int *next = checked_malloc((size_t)(n + 1) * sizeof(int));

    graph->first = checked_malloc((size_t)(n + 1) * sizeof(int));
    graph->neighbors = checked_malloc((size_t)graph->edge_count * 2 * sizeof(Neighbor));

    for (int i = 0; i <= n; i++) graph->first[i] = 0;
    for (int i = 0; i < graph->edge_count; i++) {
        graph->first[graph->edges[i].u + 1]++;
        graph->first[graph->edges[i].v + 1]++;
    }
    for (int i = 0; i < n; i++) graph->first[i + 1] += graph->first[i];

    memcpy(next, graph->first, (size_t)(n + 1) * sizeof(int));
    for (int i = 0; i < graph->edge_count; i++) {
        Edge edge = graph->edges[i];
        Neighbor to_v = {edge.v, edge.weight};
        Neighbor to_u = {edge.u, edge.weight};
        graph->neighbors[next[edge.u]++] = to_v;
        graph->neighbors[next[edge.v]++] = to_u;
    }
    free(next);
}

/* A random tree (so the graph is connected) plus random extra edges. */
static Graph make_sparse_graph(int n) {
    int target = n * SPARSE_EDGES_PER_VERTEX;
    Graph graph = {n, 0, NULL, NULL, NULL};
    graph.edges = checked_malloc((size_t)target * sizeof(Edge));
    random_state = SEED;

    for (int v = 1; v < n; v++) {
        int u = random_int(v);
        int weight = random_weight();
        add_edge(&graph, u, v, weight);
    }
    while (graph.edge_count < target) {
        int u = random_int(n);
        int v = random_int(n);
        if (u != v) {
            int weight = random_weight();
            add_edge(&graph, u, v, weight);
        }
    }
    build_adjacency(&graph);
    return graph;
}

/* Complete graph: every pair of vertices is connected. */
static Graph make_dense_graph(int n) {
    Graph graph = {n, 0, NULL, NULL, NULL};
    graph.edges = checked_malloc((size_t)n * (size_t)(n - 1) / 2 * sizeof(Edge));
    random_state = SEED;

    for (int u = 0; u < n; u++)
        for (int v = u + 1; v < n; v++)
            add_edge(&graph, u, v, random_weight());

    build_adjacency(&graph);
    return graph;
}

static void free_graph(Graph *graph) {
    free(graph->edges);
    free(graph->first);
    free(graph->neighbors);
}

/* ---------- Kruskal ---------- */

static int compare_edges(const void *a, const void *b) {
    int x = ((const Edge *)a)->weight;
    int y = ((const Edge *)b)->weight;
    return (x > y) - (x < y);
}

/* Union-find lookup with path halving. */
static int find_root(int *parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static long long kruskal(const Graph *graph) {
    int n = graph->vertex_count;
    int m = graph->edge_count;
    long long total = 0;
    int used = 0;

    Edge *edges = checked_malloc((size_t)m * sizeof(Edge));
    int *parent = checked_malloc((size_t)n * sizeof(int));
    int *size = checked_malloc((size_t)n * sizeof(int));

    memcpy(edges, graph->edges, (size_t)m * sizeof(Edge));
    qsort(edges, (size_t)m, sizeof(Edge), compare_edges); /* O(E log E) */

    for (int i = 0; i < n; i++) {
        parent[i] = i;
        size[i] = 1;
    }

    for (int i = 0; i < m && used < n - 1; i++) {
        int a = find_root(parent, edges[i].u);
        int b = find_root(parent, edges[i].v);
        if (a == b) continue; /* this edge would close a cycle */

        if (size[a] < size[b]) {
            int temp = a;
            a = b;
            b = temp;
        }
        parent[b] = a;
        size[a] += size[b];
        total += edges[i].weight;
        used++;
    }

    free(edges);
    free(parent);
    free(size);
    return total;
}

/* ---------- Prim ---------- */

typedef struct {
    int weight, vertex;
} HeapItem;

static void heap_push(HeapItem *heap, int *count, HeapItem item) {
    int i = (*count)++;
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (heap[parent].weight <= item.weight) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = item;
}

static HeapItem heap_pop(HeapItem *heap, int *count) {
    HeapItem top = heap[0];
    HeapItem last = heap[--(*count)];
    int n = *count;
    int i = 0;

    while (2 * i + 1 < n) {
        int child = 2 * i + 1;
        if (child + 1 < n && heap[child + 1].weight < heap[child].weight) child++;
        if (last.weight <= heap[child].weight) break;
        heap[i] = heap[child];
        i = child;
    }
    heap[i] = last;
    return top;
}

static long long prim(const Graph *graph) {
    int n = graph->vertex_count;
    long long total = 0;
    int used = 0;
    int heap_count = 0;

    char *in_tree = checked_malloc((size_t)n);
    int *best = checked_malloc((size_t)n * sizeof(int));
    /* An edge is pushed at most once, plus the start vertex. */
    HeapItem *heap = checked_malloc(((size_t)graph->edge_count + 1) * sizeof(HeapItem));

    for (int i = 0; i < n; i++) {
        in_tree[i] = 0;
        best[i] = INT_MAX;
    }

    HeapItem start = {0, 0};
    best[0] = 0;
    heap_push(heap, &heap_count, start);

    while (heap_count > 0 && used < n) {
        HeapItem item = heap_pop(heap, &heap_count);
        int u = item.vertex;
        if (in_tree[u]) continue; /* outdated heap entry */

        in_tree[u] = 1;
        total += item.weight;
        used++;

        for (int i = graph->first[u]; i < graph->first[u + 1]; i++) {
            Neighbor next = graph->neighbors[i];
            if (!in_tree[next.to] && next.weight < best[next.to]) {
                HeapItem candidate = {next.weight, next.to};
                best[next.to] = next.weight;
                heap_push(heap, &heap_count, candidate);
            }
        }
    }

    free(in_tree);
    free(best);
    free(heap);
    return total;
}

/* ---------- measurement ---------- */

typedef long long (*Algorithm)(const Graph *);

/* Repeats the algorithm for at least min_seconds, returns seconds per run. */
static double sample(Algorithm algorithm, const Graph *graph, double min_seconds, long long *weight) {
    int runs = 0;
    double start = now_seconds();
    double elapsed;
    do {
        *weight = algorithm(graph);
        runs++;
        elapsed = now_seconds() - start;
    } while (elapsed < min_seconds);
    return elapsed / runs;
}

static int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void measure(const char *name, Algorithm algorithm, const char *type, const Graph *graph) {
    double times[SAMPLES];
    long long weight = 0;

    sample(algorithm, graph, WARMUP_SECONDS, &weight); /* warm-up, not recorded */
    for (int i = 0; i < SAMPLES; i++)
        times[i] = sample(algorithm, graph, SAMPLE_SECONDS, &weight);
    qsort(times, SAMPLES, sizeof(double), compare_doubles);

    printf("C,%s,%s,%d,%d,%.4f,%.4f,%lld\n", name, type, graph->vertex_count, graph->edge_count,
           times[SAMPLES / 2] * 1000.0, times[0] * 1000.0, weight);
    fflush(stdout);
}

static void benchmark(const char *type, Graph graph) {
    fprintf(stderr, "C: %s V=%d E=%d\n", type, graph.vertex_count, graph.edge_count);
    measure("Kruskal", kruskal, type, &graph);
    measure("Prim", prim, type, &graph);
    free_graph(&graph);
}

int main(void) {
    printf("language,algorithm,graph,vertices,edges,median_ms,min_ms,mst_weight\n");
    for (int i = 0; i < SIZE_COUNT; i++) benchmark("sparse", make_sparse_graph(SPARSE_SIZES[i]));
    for (int i = 0; i < SIZE_COUNT; i++) benchmark("dense", make_dense_graph(DENSE_SIZES[i]));
    return 0;
}
