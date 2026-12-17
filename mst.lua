-- Prim and Kruskal minimum spanning tree benchmark - Lua (5.1 or newer, LuaJIT)
--
-- Run:  lua mst.lua > lua.csv
--
-- Kruskal:  O(E log E) = O(E log V) time, O(V + E) memory
-- Prim:     O(E log V) time with a binary heap, O(V + E) memory

---------- benchmark settings (the same in every language) ----------

local SEED = 12345
local MAX_WEIGHT = 1000000
local SPARSE_EDGES_PER_VERTEX = 4
local SAMPLES = 5
local WARMUP_SECONDS = 0.3
local SAMPLE_SECONDS = 0.1

local SPARSE_SIZES = {1000, 5000, 10000, 50000, 100000}
local DENSE_SIZES = {100, 250, 500, 1000, 1500}

---------- graph ----------

-- Park-Miller generator: gives the same numbers in all five languages.
local random_state = SEED

local function random_int(limit)
  random_state = random_state * 48271 % 2147483647
  return random_state % limit
end

local function random_weight()
  return random_int(MAX_WEIGHT) + 1
end

-- graph.edges is the edge list (Kruskal), graph.adjacency the adjacency list (Prim).
-- Vertices are numbered from 1, as usual in Lua.
local function new_graph(n, edges)
  local adjacency = {}
  for i = 1, n do
    adjacency[i] = {}
  end
  for i = 1, #edges do
    local edge = edges[i]
    local from_u, from_v = adjacency[edge.u], adjacency[edge.v]
    from_u[#from_u + 1] = {to = edge.v, weight = edge.weight}
    from_v[#from_v + 1] = {to = edge.u, weight = edge.weight}
  end
  return {vertex_count = n, edge_count = #edges, edges = edges, adjacency = adjacency}
end

-- A random tree (so the graph is connected) plus random extra edges.
local function make_sparse_graph(n)
  random_state = SEED
  local target = n * SPARSE_EDGES_PER_VERTEX
  local edges = {}
  local count = 0

  for v = 1, n - 1 do
    local u = random_int(v)
    local weight = random_weight()
    count = count + 1
    edges[count] = {u = u + 1, v = v + 1, weight = weight}
  end
  while count < target do
    local u = random_int(n)
    local v = random_int(n)
    if u ~= v then
      local weight = random_weight()
      count = count + 1
      edges[count] = {u = u + 1, v = v + 1, weight = weight}
    end
  end
  return new_graph(n, edges)
end

-- Complete graph: every pair of vertices is connected.
local function make_dense_graph(n)
  random_state = SEED
  local edges = {}
  local count = 0
  for u = 1, n do
    for v = u + 1, n do
      count = count + 1
      edges[count] = {u = u, v = v, weight = random_weight()}
    end
  end
  return new_graph(n, edges)
end

---------- Kruskal ----------

local function lighter(a, b)
  return a.weight < b.weight
end

-- Union-find lookup with path halving.
local function find_root(parent, x)
  while parent[x] ~= x do
    parent[x] = parent[parent[x]]
    x = parent[x]
  end
  return x
end

local function kruskal(graph)
  local n = graph.vertex_count
  local edges = {}
  for i = 1, graph.edge_count do
    edges[i] = graph.edges[i]
  end
  table.sort(edges, lighter) -- O(E log E)

  local parent, size = {}, {}
  for i = 1, n do
    parent[i] = i
    size[i] = 1
  end

  local total, used = 0, 0
  for i = 1, #edges do
    if used == n - 1 then
      break
    end
    local edge = edges[i]
    local a = find_root(parent, edge.u)
    local b = find_root(parent, edge.v)
    if a ~= b then -- otherwise the edge would close a cycle
      if size[a] < size[b] then
        a, b = b, a
      end
      parent[b] = a
      size[a] = size[a] + size[b]
      total = total + edge.weight
      used = used + 1
    end
  end
  return total
end

---------- Prim ----------

-- Binary min-heap stored in two parallel arrays; heap.count is its size.
local function heap_push(heap, weight, vertex)
  local weights, vertices = heap.weights, heap.vertices
  local i = heap.count + 1
  heap.count = i
  while i > 1 do
    local parent = (i - i % 2) / 2
    if weights[parent] <= weight then
      break
    end
    weights[i] = weights[parent]
    vertices[i] = vertices[parent]
    i = parent
  end
  weights[i] = weight
  vertices[i] = vertex
end

local function heap_pop(heap)
  local weights, vertices = heap.weights, heap.vertices
  local n = heap.count
  local top_weight, top_vertex = weights[1], vertices[1]
  local last_weight, last_vertex = weights[n], vertices[n]
  weights[n] = nil
  vertices[n] = nil
  n = n - 1
  heap.count = n

  if n > 0 then
    local i = 1
    while 2 * i <= n do
      local child = 2 * i
      if child < n and weights[child + 1] < weights[child] then
        child = child + 1
      end
      if last_weight <= weights[child] then
        break
      end
      weights[i] = weights[child]
      vertices[i] = vertices[child]
      i = child
    end
    weights[i] = last_weight
    vertices[i] = last_vertex
  end
  return top_weight, top_vertex
end

local function prim(graph)
  local n = graph.vertex_count
  local adjacency = graph.adjacency
  local in_tree, best = {}, {}
  for i = 1, n do
    in_tree[i] = false
    best[i] = math.huge
  end

  local heap = {weights = {}, vertices = {}, count = 0}
  best[1] = 0
  heap_push(heap, 0, 1)

  local total, used = 0, 0
  while heap.count > 0 and used < n do
    local weight, u = heap_pop(heap)
    if not in_tree[u] then -- otherwise it is an outdated heap entry
      in_tree[u] = true
      total = total + weight
      used = used + 1

      local neighbors = adjacency[u]
      for i = 1, #neighbors do
        local next = neighbors[i]
        local to = next.to
        if not in_tree[to] and next.weight < best[to] then
          best[to] = next.weight
          heap_push(heap, next.weight, to)
        end
      end
    end
  end
  return total
end

---------- measurement ----------

-- Repeats the algorithm for at least min_seconds, returns seconds per run.
local function sample(algorithm, graph, min_seconds)
  local runs = 0
  local start = os.clock()
  local weight, elapsed
  repeat
    weight = algorithm(graph)
    runs = runs + 1
    elapsed = os.clock() - start
  until elapsed >= min_seconds
  return elapsed / runs, weight
end

local function measure(name, algorithm, kind, graph)
  sample(algorithm, graph, WARMUP_SECONDS) -- warm-up, not recorded
  local times = {}
  local weight
  for i = 1, SAMPLES do
    times[i], weight = sample(algorithm, graph, SAMPLE_SECONDS)
  end
  table.sort(times)

  io.write(string.format("Lua,%s,%s,%d,%d,%.4f,%.4f,%.0f\n", name, kind,
    graph.vertex_count, graph.edge_count,
    times[(SAMPLES + 1) / 2] * 1000, times[1] * 1000, weight))
  io.flush()
end

local function benchmark(kind, graph)
  io.stderr:write(string.format("Lua: %s V=%d E=%d\n", kind, graph.vertex_count, graph.edge_count))
  measure("Kruskal", kruskal, kind, graph)
  measure("Prim", prim, kind, graph)
end

io.write("language,algorithm,graph,vertices,edges,median_ms,min_ms,mst_weight\n")
for _, n in ipairs(SPARSE_SIZES) do
  benchmark("sparse", make_sparse_graph(n))
  collectgarbage()
end
for _, n in ipairs(DENSE_SIZES) do
  benchmark("dense", make_dense_graph(n))
  collectgarbage()
end
