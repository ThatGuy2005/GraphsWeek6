/*
 * Prim and Kruskal minimum spanning tree benchmark - Java 8 or newer
 *
 * Build:  javac MstBenchmark.java
 * Run:    java MstBenchmark > java.csv
 *
 * Kruskal:  O(E log E) = O(E log V) time, O(V + E) memory
 * Prim:     O(E log V) time with a binary heap, O(V + E) memory
 */

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.PriorityQueue;

public class MstBenchmark {

    // ---------- benchmark settings (the same in every language) ----------

    static final long SEED = 12345;
    static final int MAX_WEIGHT = 1000000;
    static final int SPARSE_EDGES_PER_VERTEX = 4;
    static final int SAMPLES = 5;
    static final double WARMUP_SECONDS = 0.3;
    static final double SAMPLE_SECONDS = 0.1;

    static final int[] SPARSE_SIZES = {1000, 5000, 10000, 50000, 100000};
    static final int[] DENSE_SIZES = {100, 250, 500, 1000, 1500};

    // ---------- graph ----------

    static final class Edge {
        final int u, v, weight;

        Edge(int u, int v, int weight) {
            this.u = u;
            this.v = v;
            this.weight = weight;
        }
    }

    /** Used both as an adjacency list entry and as a heap entry. */
    static final class Neighbor {
        final int to, weight;

        Neighbor(int to, int weight) {
            this.to = to;
            this.weight = weight;
        }
    }

    static final class Graph {
        final int vertexCount;
        final Edge[] edges;                    // edge list, used by Kruskal
        final List<List<Neighbor>> adjacency;  // adjacency list, used by Prim

        Graph(int vertexCount, List<Edge> edgeList) {
            this.vertexCount = vertexCount;
            this.edges = edgeList.toArray(new Edge[0]);
            this.adjacency = new ArrayList<>(vertexCount);
            for (int i = 0; i < vertexCount; i++) {
                adjacency.add(new ArrayList<>());
            }
            for (Edge edge : edges) {
                adjacency.get(edge.u).add(new Neighbor(edge.v, edge.weight));
                adjacency.get(edge.v).add(new Neighbor(edge.u, edge.weight));
            }
        }
    }

    /** Park-Miller generator: gives the same numbers in all five languages. */
    static final class ParkMiller {
        private long state = SEED;

        int nextInt(int limit) {
            state = state * 48271 % 2147483647;
            return (int) (state % limit);
        }

        int nextWeight() {
            return nextInt(MAX_WEIGHT) + 1;
        }
    }

    /** A random tree (so the graph is connected) plus random extra edges. */
    static Graph makeSparseGraph(int n) {
        ParkMiller random = new ParkMiller();
        int target = n * SPARSE_EDGES_PER_VERTEX;
        List<Edge> edges = new ArrayList<>(target);
        for (int v = 1; v < n; v++) {
            int u = random.nextInt(v);
            edges.add(new Edge(u, v, random.nextWeight()));
        }
        while (edges.size() < target) {
            int u = random.nextInt(n);
            int v = random.nextInt(n);
            if (u != v) {
                edges.add(new Edge(u, v, random.nextWeight()));
            }
        }
        return new Graph(n, edges);
    }

    /** Complete graph: every pair of vertices is connected. */
    static Graph makeDenseGraph(int n) {
        ParkMiller random = new ParkMiller();
        List<Edge> edges = new ArrayList<>(n * (n - 1) / 2);
        for (int u = 0; u < n; u++) {
            for (int v = u + 1; v < n; v++) {
                edges.add(new Edge(u, v, random.nextWeight()));
            }
        }
        return new Graph(n, edges);
    }

    // ---------- Kruskal ----------

    /** Union-find lookup with path halving. */
    static int findRoot(int[] parent, int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    static long kruskal(Graph graph) {
        int n = graph.vertexCount;
        Edge[] edges = graph.edges.clone();
        Arrays.sort(edges, (a, b) -> Integer.compare(a.weight, b.weight)); // O(E log E)

        int[] parent = new int[n];
        int[] size = new int[n];
        for (int i = 0; i < n; i++) {
            parent[i] = i;
            size[i] = 1;
        }

        long total = 0;
        int used = 0;
        for (int i = 0; i < edges.length && used < n - 1; i++) {
            Edge edge = edges[i];
            int a = findRoot(parent, edge.u);
            int b = findRoot(parent, edge.v);
            if (a == b) {
                continue; // this edge would close a cycle
            }
            if (size[a] < size[b]) {
                int temp = a;
                a = b;
                b = temp;
            }
            parent[b] = a;
            size[a] += size[b];
            total += edge.weight;
            used++;
        }
        return total;
    }

    // ---------- Prim ----------

    static long prim(Graph graph) {
        int n = graph.vertexCount;
        boolean[] inTree = new boolean[n];
        int[] best = new int[n];
        Arrays.fill(best, Integer.MAX_VALUE);

        PriorityQueue<Neighbor> heap =
                new PriorityQueue<>((a, b) -> Integer.compare(a.weight, b.weight));
        best[0] = 0;
        heap.add(new Neighbor(0, 0));

        long total = 0;
        int used = 0;
        while (!heap.isEmpty() && used < n) {
            Neighbor item = heap.poll();
            int u = item.to;
            if (inTree[u]) {
                continue; // outdated heap entry
            }
            inTree[u] = true;
            total += item.weight;
            used++;

            for (Neighbor next : graph.adjacency.get(u)) {
                if (!inTree[next.to] && next.weight < best[next.to]) {
                    best[next.to] = next.weight;
                    heap.add(new Neighbor(next.to, next.weight));
                }
            }
        }
        return total;
    }

    // ---------- measurement ----------

    interface Algorithm {
        long run(Graph graph);
    }

    static long lastWeight;

    /** Repeats the algorithm for at least minSeconds, returns seconds per run. */
    static double sample(Algorithm algorithm, Graph graph, double minSeconds) {
        int runs = 0;
        long start = System.nanoTime();
        double elapsed;
        do {
            lastWeight = algorithm.run(graph);
            runs++;
            elapsed = (System.nanoTime() - start) / 1e9;
        } while (elapsed < minSeconds);
        return elapsed / runs;
    }

    static void measure(String name, Algorithm algorithm, String type, Graph graph) {
        sample(algorithm, graph, WARMUP_SECONDS); // warm-up, not recorded
        double[] times = new double[SAMPLES];
        for (int i = 0; i < SAMPLES; i++) {
            times[i] = sample(algorithm, graph, SAMPLE_SECONDS);
        }
        Arrays.sort(times);

        // Locale.ROOT keeps the decimal point on Hungarian and Romanian systems.
        System.out.println(String.format(Locale.ROOT, "Java,%s,%s,%d,%d,%.4f,%.4f,%d",
                name, type, graph.vertexCount, graph.edges.length,
                times[SAMPLES / 2] * 1000, times[0] * 1000, lastWeight));
    }

    static void benchmark(String type, Graph graph) {
        System.err.println("Java: " + type + " V=" + graph.vertexCount + " E=" + graph.edges.length);
        measure("Kruskal", MstBenchmark::kruskal, type, graph);
        measure("Prim", MstBenchmark::prim, type, graph);
    }

    public static void main(String[] args) {
        System.out.println("language,algorithm,graph,vertices,edges,median_ms,min_ms,mst_weight");
        for (int n : SPARSE_SIZES) {
            benchmark("sparse", makeSparseGraph(n));
        }
        for (int n : DENSE_SIZES) {
            benchmark("dense", makeDenseGraph(n));
        }
    }
}
