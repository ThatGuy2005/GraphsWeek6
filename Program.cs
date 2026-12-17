/*
 * Prim and Kruskal minimum spanning tree benchmark - C# (.NET 6 or newer)
 *
 * Run:  dotnet run -c Release > csharp.csv
 *
 * Kruskal:  O(E log E) = O(E log V) time, O(V + E) memory
 * Prim:     O(E log V) time with a heap, O(V + E) memory
 */

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;

public static class Program
{
    // ---------- benchmark settings (the same in every language) ----------

    const long Seed = 12345;
    const int MaxWeight = 1000000;
    const int SparseEdgesPerVertex = 4;
    const int Samples = 5;
    const double WarmupSeconds = 0.3;
    const double SampleSeconds = 0.1;

    static readonly int[] SparseSizes = { 1000, 5000, 10000, 50000, 100000 };
    static readonly int[] DenseSizes = { 100, 250, 500, 1000, 1500 };

    // ---------- graph ----------

    readonly struct Edge
    {
        public readonly int U, V, Weight;

        public Edge(int u, int v, int weight)
        {
            U = u;
            V = v;
            Weight = weight;
        }
    }

    readonly struct Neighbor
    {
        public readonly int To, Weight;

        public Neighbor(int to, int weight)
        {
            To = to;
            Weight = weight;
        }
    }

    sealed class Graph
    {
        public readonly int VertexCount;
        public readonly Edge[] Edges;               // edge list, used by Kruskal
        public readonly List<Neighbor>[] Adjacency; // adjacency list, used by Prim

        public Graph(int vertexCount, List<Edge> edges)
        {
            VertexCount = vertexCount;
            Edges = edges.ToArray();
            Adjacency = new List<Neighbor>[vertexCount];
            for (int i = 0; i < vertexCount; i++)
                Adjacency[i] = new List<Neighbor>();
            foreach (Edge edge in Edges)
            {
                Adjacency[edge.U].Add(new Neighbor(edge.V, edge.Weight));
                Adjacency[edge.V].Add(new Neighbor(edge.U, edge.Weight));
            }
        }
    }

    /// <summary>Park-Miller generator: gives the same numbers in all five languages.</summary>
    sealed class ParkMiller
    {
        long state = Seed;

        public int NextInt(int limit)
        {
            state = state * 48271 % 2147483647;
            return (int)(state % limit);
        }

        public int NextWeight()
        {
            return NextInt(MaxWeight) + 1;
        }
    }

    /// <summary>A random tree (so the graph is connected) plus random extra edges.</summary>
    static Graph MakeSparseGraph(int n)
    {
        var random = new ParkMiller();
        int target = n * SparseEdgesPerVertex;
        var edges = new List<Edge>(target);
        for (int v = 1; v < n; v++)
        {
            int u = random.NextInt(v);
            edges.Add(new Edge(u, v, random.NextWeight()));
        }
        while (edges.Count < target)
        {
            int u = random.NextInt(n);
            int v = random.NextInt(n);
            if (u != v)
                edges.Add(new Edge(u, v, random.NextWeight()));
        }
        return new Graph(n, edges);
    }

    /// <summary>Complete graph: every pair of vertices is connected.</summary>
    static Graph MakeDenseGraph(int n)
    {
        var random = new ParkMiller();
        var edges = new List<Edge>(n * (n - 1) / 2);
        for (int u = 0; u < n; u++)
            for (int v = u + 1; v < n; v++)
                edges.Add(new Edge(u, v, random.NextWeight()));
        return new Graph(n, edges);
    }

    // ---------- Kruskal ----------

    /// <summary>Union-find lookup with path halving.</summary>
    static int FindRoot(int[] parent, int x)
    {
        while (parent[x] != x)
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    static long Kruskal(Graph graph)
    {
        int n = graph.VertexCount;
        var edges = (Edge[])graph.Edges.Clone();
        Array.Sort(edges, (a, b) => a.Weight.CompareTo(b.Weight)); // O(E log E)

        var parent = new int[n];
        var size = new int[n];
        for (int i = 0; i < n; i++)
        {
            parent[i] = i;
            size[i] = 1;
        }

        long total = 0;
        int used = 0;
        for (int i = 0; i < edges.Length && used < n - 1; i++)
        {
            Edge edge = edges[i];
            int a = FindRoot(parent, edge.U);
            int b = FindRoot(parent, edge.V);
            if (a == b)
                continue; // this edge would close a cycle

            if (size[a] < size[b])
            {
                int temp = a;
                a = b;
                b = temp;
            }
            parent[b] = a;
            size[a] += size[b];
            total += edge.Weight;
            used++;
        }
        return total;
    }

    // ---------- Prim ----------

    static long Prim(Graph graph)
    {
        int n = graph.VertexCount;
        var inTree = new bool[n];
        var best = new int[n];
        Array.Fill(best, int.MaxValue);

        var heap = new PriorityQueue<int, int>(); // element: vertex, priority: weight
        best[0] = 0;
        heap.Enqueue(0, 0);

        long total = 0;
        int used = 0;
        while (used < n && heap.TryDequeue(out int u, out int weight))
        {
            if (inTree[u])
                continue; // outdated heap entry

            inTree[u] = true;
            total += weight;
            used++;

            foreach (Neighbor next in graph.Adjacency[u])
            {
                if (!inTree[next.To] && next.Weight < best[next.To])
                {
                    best[next.To] = next.Weight;
                    heap.Enqueue(next.To, next.Weight);
                }
            }
        }
        return total;
    }

    // ---------- measurement ----------

    /// <summary>Repeats the algorithm for at least minSeconds, returns seconds per run.</summary>
    static double Sample(Func<Graph, long> algorithm, Graph graph, double minSeconds, out long weight)
    {
        int runs = 0;
        double elapsed;
        var watch = Stopwatch.StartNew();
        do
        {
            weight = algorithm(graph);
            runs++;
            elapsed = watch.Elapsed.TotalSeconds;
        } while (elapsed < minSeconds);
        return elapsed / runs;
    }

    static void Measure(string name, Func<Graph, long> algorithm, string type, Graph graph)
    {
        long weight;
        Sample(algorithm, graph, WarmupSeconds, out weight); // warm-up, not recorded
        var times = new double[Samples];
        for (int i = 0; i < Samples; i++)
            times[i] = Sample(algorithm, graph, SampleSeconds, out weight);
        Array.Sort(times);

        // InvariantCulture keeps the decimal point on Hungarian and Romanian systems.
        Console.WriteLine(string.Format(CultureInfo.InvariantCulture,
            "C#,{0},{1},{2},{3},{4:F4},{5:F4},{6}",
            name, type, graph.VertexCount, graph.Edges.Length,
            times[Samples / 2] * 1000, times[0] * 1000, weight));
    }

    static void Benchmark(string type, Graph graph)
    {
        Console.Error.WriteLine("C#: " + type + " V=" + graph.VertexCount + " E=" + graph.Edges.Length);
        Measure("Kruskal", Kruskal, type, graph);
        Measure("Prim", Prim, type, graph);
    }

    public static void Main()
    {
        Console.WriteLine("language,algorithm,graph,vertices,edges,median_ms,min_ms,mst_weight");
        foreach (int n in SparseSizes)
            Benchmark("sparse", MakeSparseGraph(n));
        foreach (int n in DenseSizes)
            Benchmark("dense", MakeDenseGraph(n));
    }
}
