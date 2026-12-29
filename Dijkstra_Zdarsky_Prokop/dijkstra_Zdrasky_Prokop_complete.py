import os
import math
import time
import heapq
import pandas as pd
import matplotlib.pyplot as plt

# File paths in the same folder as this script
folder = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(folder, "khk_hrany_dmt.csv")
summary_csv = os.path.join(folder, "results_summary.csv")
routes_csv = os.path.join(folder, "routes_export.csv")
fw_csv = os.path.join(folder, "floyd_warshall_100nodes.csv")

# List of all 6 edge weight modes (label, key, unit)
modes = [
    ("Euclidean distance", "euclidean_m", "m"),
    ("2D polyline length", "length_2d_m", "m"),
    ("Travel time (base)", "time_base_s", "s"),
    ("Travel time (curved)", "time_curved_s", "s"),
    ("Travel time (custom curve)", "time_custom_s", "s"),
    ("Travel time (DMT + slope)", "time_dmt_s", "s"),
]

# Two test routes in S-JTSK coordinates (both have at least 20 nodes)
routes = [
    {
        "name": "Route 1 (Solnice nad Kněžnou to Týniště nad Orlicí)",
        "file": "route_1_map.png",
        "start_xy": (-612472.319, -1046451.182),
        "goal_xy": (-624478.375, -1050890.173),
    },
    {
        "name": "Route 2 (Hořice to Pec pod Sněžkou)",
        "file": "route_2_map.png",
        "start_xy": (-653245.340, -1023222.600),
        "goal_xy": (-641324.248, -987977.167),
    },
]

# Load edges from CSV file
def load_edges(path):
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")

    starts = []
    ends = []
    edges = []

    for row in df.itertuples(index=False):
        u = (round(row.x1, 3), round(row.y1, 3))
        v = (round(row.x2, 3), round(row.y2, 3))

        starts.append(u)
        ends.append(v)

        edges.append({
            "oneway": row.oneway,
            "euclidean_m": math.dist(u, v),
            "length_2d_m": row.delka_m,
            "length_3d_m": row.delka_3d_m,
            "speed_kmh": row.rychlost,
            "slope_pct": row.sklon_pct,
            "z1": row.z1,
            "z2": row.z2,
        })

    return starts, ends, edges

# Assign unique IDs (starting from 1) to all nodes
def number_nodes(starts, ends):
    sorted_points = sorted(set(starts) | set(ends))
    point_to_id = {}
    id_to_point = {}

    for node_id, point in enumerate(sorted_points, start=1):
        point_to_id[point] = node_id
        id_to_point[node_id] = point

    return point_to_id, id_to_point


# Penalty multiplier based on road slope in percent (uphill vs downhill)
def slope_multiplier(slope):
    if slope > 0:
        return 1.0 + 0.05 * slope
    return 1.0 + 0.02 * abs(slope)


# Calculate forward (w_fwd) and reverse (w_rev) weights for one edge
def calc_weights(edge, mode):
    if mode == "euclidean_m":
        return edge["euclidean_m"], edge["euclidean_m"]

    if mode == "length_2d_m":
        return edge["length_2d_m"], edge["length_2d_m"]

    # Convert speed from km/h to m/s and compute base travel time
    sp_ms = edge["speed_kmh"] / 3.6
    base_time = edge["length_2d_m"] / sp_ms

    if mode == "time_base_s":
        return base_time, base_time

    # Curvature kappa = polyline length / straight-line distance
    if edge["euclidean_m"] > 0:
        kappa = max(1.0, edge["length_2d_m"] / edge["euclidean_m"])
    else:
        kappa = 1.0

    if mode == "time_curved_s":
        w = kappa * base_time
        return w, w

    # Nonlinear curvature penalty (capped at 5)
    if mode == "time_custom_s":
        w = (min(5.0, kappa) ** 1.5) * base_time
        return w, w

    # DMT effect (3D length + slope, uphill vs downhill)
    if mode == "time_dmt_s":
        time_3d = edge["length_3d_m"] / sp_ms
        slope_fwd = max(-25.0, min(25.0, edge["slope_pct"]))
        return time_3d * slope_multiplier(slope_fwd), time_3d * slope_multiplier(-slope_fwd)


# Add a directed edge to graph and edge_info (keeps the smaller weight for parallel edges)
def add_edge(graph, edge_info, u, v, w, edge, forward):
    if u not in graph:
        graph[u] = {}
    if v not in graph:
        graph[v] = {}
    if v not in graph[u] or w < graph[u][v]:
        graph[u][v] = w
        edge_info[(u, v)] = (w, edge, forward)


# Build graph and edge info lookup table for one weight mode
def build_graph(point_to_id, starts, ends, edges, mode):
    graph = {}
    edge_info = {}

    for i in range(len(edges)):
        u = point_to_id[starts[i]]
        v = point_to_id[ends[i]]

        # Skip self-loops (same start and end node)
        if u == v:
            continue

        edge = edges[i]
        w_fwd, w_rev = calc_weights(edge, mode)
        direction = edge["oneway"]

        if direction != "T":
            add_edge(graph, edge_info, u, v, w_fwd, edge, True)
        if direction != "F":
            add_edge(graph, edge_info, v, u, w_rev, edge, False)

    return graph, edge_info


# Build undirected edge list and adjacency dictionary for MST algorithms (keeps smallest weight)
def build_undirected_edges(point_to_id, starts, ends, edges, mode="length_2d_m"):
    edge_map = {}
    adj = {node_id: {} for node_id in point_to_id.values()}

    for i in range(len(edges)):
        u = point_to_id[starts[i]]
        v = point_to_id[ends[i]]

        # Skip self-loops (same start and end node)
        if u == v:
            continue

        w_fwd, w_rev = calc_weights(edges[i], mode)
        w = min(w_fwd, w_rev)

        key = (u, v) if u < v else (v, u)
        if key not in edge_map or w < edge_map[key]:
            edge_map[key] = w
            adj[u][v] = w
            adj[v][u] = w

    edge_list = [(u, v, w) for (u, v), w in edge_map.items()]
    return edge_list, adj


# Find the nearest graph node to target coordinates
def find_nearest_node(id_to_point, target_xy):
    best_id = None
    best_dist = float("inf")

    for node_id, point in id_to_point.items():
        dist = math.dist(point, target_xy)
        if dist < best_dist:
            best_dist = dist
            best_id = node_id

    return best_id, best_dist


# Store elevation (z) for each node
def get_elevations(point_to_id, starts, ends, edges):
    elevations = {}
    for i in range(len(edges)):
        u = point_to_id[starts[i]]
        v = point_to_id[ends[i]]
        elevations.setdefault(u, edges[i]["z1"])
        elevations.setdefault(v, edges[i]["z2"])
    return elevations


# Dijkstra algorithm using priority queue (heapq)
def dijkstra(graph, start_id, goal_id):
    queue = [(0.0, start_id)]
    dist = {start_id: 0.0}
    prev = {}

    while len(queue) > 0:
        curr_cost, node = heapq.heappop(queue)

        # Skip old entry if we already found a better path
        if curr_cost > dist.get(node, float("inf")):
            continue

        # Stop early once the goal node is reached
        if node == goal_id:
            break

        for neighbor, weight in graph[node].items():
            new_cost = curr_cost + weight
            if new_cost < dist.get(neighbor, float("inf")):
                dist[neighbor] = new_cost
                prev[neighbor] = node
                heapq.heappush(queue, (new_cost, neighbor))

    if goal_id not in dist:
        return float("inf"), []

    # Reconstruct path backwards from goal to start
    path = []
    curr = goal_id
    while curr is not None:
        path.append(curr)
        curr = prev.get(curr)
    path.reverse()

    return dist[goal_id], path


# Compute real lengths, times, and elevation gain/loss along a path
def evaluate_path(path, edge_info):
    stats = {
        "euclidean_m": 0.0,
        "length_2d_m": 0.0,
        "length_3d_m": 0.0,
        "time_base_s": 0.0,
        "time_curved_s": 0.0,
        "time_custom_s": 0.0,
        "time_dmt_s": 0.0,
        "elev_gain_m": 0.0,
        "elev_loss_m": 0.0,
    }
    time_modes = ("time_base_s", "time_curved_s", "time_custom_s", "time_dmt_s")

    for i in range(len(path) - 1):
        _, edge, forward = edge_info[(path[i], path[i + 1])]

        stats["euclidean_m"] += edge["euclidean_m"]
        stats["length_2d_m"] += edge["length_2d_m"]
        stats["length_3d_m"] += edge["length_3d_m"]

        for mode in time_modes:
            w_fwd, w_rev = calc_weights(edge, mode)
            stats[mode] += w_fwd if forward else w_rev

        if forward:
            dz = edge["z2"] - edge["z1"]
        else:
            dz = edge["z1"] - edge["z2"]

        if dz > 0:
            stats["elev_gain_m"] += dz
        else:
            stats["elev_loss_m"] += abs(dz)

    return stats


# Union-Find (Disjoint Set Union) with Weighted Union and Path Compression heuristics
class UnionFind:
    def __init__(self, nodes):
        self.parent = {n: n for n in nodes}
        self.size = {n: 1 for n in nodes}

    # Find root of node x with Path Compression
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    # Merge components containing x and y using Weighted Union (by size)
    def union(self, x, y):
        root_x = self.find(x)
        root_y = self.find(y)

        # Skip if already in the same component (would form a cycle)
        if root_x == root_y:
            return False

        # Attach smaller tree under the root of the larger tree
        if self.size[root_x] < self.size[root_y]:
            root_x, root_y = root_y, root_x

        self.parent[root_y] = root_x
        self.size[root_x] += self.size[root_y]
        return True


# Kruskal algorithm for Minimum Spanning Tree (or forest if disconnected)
def kruskal_mst(nodes, edge_list):
    uf = UnionFind(nodes)
    # Sort all edges by weight ascending
    sorted_edges = sorted(edge_list, key=lambda x: x[2])

    mst_edges = []
    total_weight = 0.0

    for u, v, w in sorted_edges:
        if uf.union(u, v):
            mst_edges.append((u, v, w))
            total_weight += w
            # Stop early if the spanning tree covers all nodes
            if len(mst_edges) == len(nodes) - 1:
                break

    roots = {uf.find(n) for n in nodes}
    return total_weight, mst_edges, len(roots)


# Jarnik / Prim algorithm for Minimum Spanning Tree using priority queue (heapq)
def prim_mst(nodes, adj):
    visited = set()
    mst_edges = []
    total_weight = 0.0
    components = 0

    for start_node in nodes:
        if start_node in visited:
            continue

        components += 1
        visited.add(start_node)
        pq = []

        # Push all outgoing edges from the starting node
        for nbr, w in adj[start_node].items():
            heapq.heappush(pq, (w, start_node, nbr))

        while pq:
            w, u, v = heapq.heappop(pq)

            # Skip if target node is already in the MST
            if v in visited:
                continue

            visited.add(v)
            mst_edges.append((u, v, w))
            total_weight += w

            for nbr, nbr_w in adj[v].items():
                if nbr not in visited:
                    heapq.heappush(pq, (nbr_w, v, nbr))

    return total_weight, mst_edges, components


# Floyd-Warshall algorithm for all-pairs shortest paths (O(V^3) complexity)
def floyd_warshall(graph, node_ids):
    inf = float("inf")
    dist = {u: {v: (0.0 if u == v else inf) for v in node_ids} for u in node_ids}
    node_set = set(node_ids)

    # Initialize direct edge weights between nodes in the subset
    for u in node_ids:
        if u in graph:
            for v, w in graph[u].items():
                if v in node_set and w < dist[u][v]:
                    dist[u][v] = w

    # Relax all pairs (i, j) through every intermediate node k
    for k in node_ids:
        dist_k = dist[k]
        for i in node_ids:
            dik = dist[i][k]
            if dik == inf:
                continue
            dist_i = dist[i]
            for j in node_ids:
                alt = dik + dist_k[j]
                if alt < dist_i[j]:
                    dist_i[j] = alt

    return dist


# Draw route comparison map and save as PNG
def draw_map(title_name, found_paths, id_to_point, starts, ends, start_id, goal_id, png_file):
    all_x = []
    all_y = []
    for mode, path in found_paths.items():
        for node_id in path:
            point = id_to_point[node_id]
            all_x.append(point[0])
            all_y.append(point[1])

    if len(all_x) == 0:
        return

    pad_x = max(1000.0, (max(all_x) - min(all_x)) * 0.15)
    pad_y = max(1000.0, (max(all_y) - min(all_y)) * 0.15)
    xmin = min(all_x) - pad_x
    xmax = max(all_x) + pad_x
    ymin = min(all_y) - pad_y
    ymax = max(all_y) + pad_y

    # Keep only nearby roads; None separates individual line segments
    bg_x = []
    bg_y = []
    for i in range(len(starts)):
        p1 = starts[i]
        p2 = ends[i]
        p1_inside = xmin <= p1[0] <= xmax and ymin <= p1[1] <= ymax
        p2_inside = xmin <= p2[0] <= xmax and ymin <= p2[1] <= ymax
        if p1_inside or p2_inside:
            bg_x.extend([p1[0], p2[0], None])
            bg_y.extend([p1[1], p2[1], None])

    plt.figure(figsize=(10, 7))
    plt.plot(bg_x, bg_y, color="lightgray", linewidth=0.6)

    styles = {
        "euclidean_m": ("gray", 4.5, "-"),
        "length_2d_m": ("black", 3.0, "--"),
        "time_base_s": ("blue", 4.0, "-"),
        "time_curved_s": ("green", 2.6, "-."),
        "time_custom_s": ("orange", 2.0, ":"),
        "time_dmt_s": ("red", 1.6, "-"),
    }

    for label, mode, unit in modes:
        path = found_paths.get(mode, [])
        if len(path) < 2:
            continue

        x_pts = []
        y_pts = []
        for node_id in path:
            point = id_to_point[node_id]
            x_pts.append(point[0])
            y_pts.append(point[1])

        color, width, style = styles[mode]
        plt.plot(
            x_pts,
            y_pts,
            color=color,
            linewidth=width,
            linestyle=style,
            alpha=0.8,
            label=label + " (" + str(len(path)) + " nodes)",
        )

    start_pt = id_to_point[start_id]
    goal_pt = id_to_point[goal_id]
    plt.scatter([start_pt[0]], [start_pt[1]], color="green", s=70, zorder=10, label="Start")
    plt.scatter([goal_pt[0]], [goal_pt[1]], color="red", s=70, marker="s", zorder=10, label="Goal")

    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title("Comparison of different routing methods - " + title_name)
    plt.xlabel("X [m] (S-JTSK)")
    plt.ylabel("Y [m] (S-JTSK)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(png_file, dpi=200)
    plt.show()
    plt.close()


# Draw Minimum Spanning Tree (MST) and save as PNG
def draw_mst(mst_edges, id_to_point, title, png_file):
    xs, ys = [], []
    for u, v, _ in mst_edges:
        p1 = id_to_point[u]
        p2 = id_to_point[v]
        xs.extend([p1[0], p2[0], None])
        ys.extend([p1[1], p2[1], None])

    plt.figure(figsize=(10, 8))
    plt.plot(xs, ys, color="#1f77b4", linewidth=0.5)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title(title)
    plt.xlabel("X [m] (S-JTSK)")
    plt.ylabel("Y [m] (S-JTSK)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(png_file, dpi=200)
    plt.close()


# MAIN PROGRAM
# Load data and build graphs for all 6 modes
starts, ends, edges = load_edges(csv_file)
point_to_id, id_to_point = number_nodes(starts, ends)
elevations = get_elevations(point_to_id, starts, ends, edges)
nodes = list(point_to_id.values())

graphs = {}
all_edge_info = {}
for label, mode, unit in modes:
    g, info = build_graph(point_to_id, starts, ends, edges, mode)
    graphs[mode] = g
    all_edge_info[mode] = info

print("Loaded edges:", len(edges))
print("Unique nodes:", len(point_to_id))

summary_rows = []
route_rows = []

# Run both test routes
for route in routes:
    start_id, snap_start = find_nearest_node(id_to_point, route["start_xy"])
    goal_id, snap_goal = find_nearest_node(id_to_point, route["goal_xy"])

    sx, sy = id_to_point[start_id]
    gx, gy = id_to_point[goal_id]
    z_start = elevations[start_id]
    z_goal = elevations[goal_id]
    air_dist = math.dist((sx, sy), (gx, gy))

    print("\n---", route["name"], "---")
    print("Start ID:", start_id, (sx, sy), "z =", round(z_start, 2), "m (snap:", round(snap_start, 2), "m)")
    print("Goal ID: ", goal_id, (gx, gy), "z =", round(z_goal, 2), "m (snap:", round(snap_goal, 2), "m)")
    print("Straight-line dist:", round(air_dist, 2), "m | Elev diff:", round(z_goal - z_start, 2), "m\n")

    found_paths = {}
    route_results = []
    dmt_cost_fwd = None

    for label, mode, unit in modes:
        cost, path = dijkstra(graphs[mode], start_id, goal_id)
        found_paths[mode] = path

        if len(path) == 0:
            print(label, "- path not found")
            continue

        if mode == "time_dmt_s":
            dmt_cost_fwd = cost

        stats = evaluate_path(path, all_edge_info[mode])
        ok_20 = len(path) >= 20

        print(
            label,
            "cost:", round(cost, 2), unit,
            "nodes:", len(path),
            "20:", ok_20, ")",
            "2D len:", round(stats["length_2d_m"] / 1000, 2), "km",
            "DMT:", round(stats["time_dmt_s"] / 60, 2), "min",
        )

        route_results.append((label, mode, unit, cost, path, stats, ok_20))

        # Save each node along the route for GIS export
        for order, node_id in enumerate(path, start=1):
            point = id_to_point[node_id]
            route_rows.append({
                "route": route["name"],
                "weight_mode": mode,
                "seq_order": order,
                "node_id": node_id,
                "x": point[0],
                "y": point[1],
                "z": round(elevations[node_id], 2),
            })

    # Compare every route against the base travel-time route (time_base_s)
    base_path = found_paths.get("time_base_s", [])
    base_set = set(base_path)

    for label, mode, unit, cost, path, stats, ok_20 in route_results:
        if len(base_set) > 0:
            shared = set(path) & base_set
            overlap_pct = len(shared) / len(path) * 100.0
        else:
            overlap_pct = float("nan")

        summary_rows.append({
            "route": route["name"],
            "weight_mode": mode,
            "label": label,
            "optimized_cost": round(cost, 2),
            "cost_unit": unit,
            "num_nodes": len(path),
            "min_20_nodes_ok": ok_20,
            "euclidean_sum_m": round(stats["euclidean_m"], 2),
            "length_2d_m": round(stats["length_2d_m"], 2),
            "length_3d_m": round(stats["length_3d_m"], 2),
            "time_base_s": round(stats["time_base_s"], 2),
            "time_curved_s": round(stats["time_curved_s"], 2),
            "time_custom_s": round(stats["time_custom_s"], 2),
            "time_dmt_s": round(stats["time_dmt_s"], 2),
            "elev_gain_m": round(stats["elev_gain_m"], 2),
            "elev_loss_m": round(stats["elev_loss_m"], 2),
            "same_as_base_time": (path == base_path),
            "overlap_with_base_pct": round(overlap_pct, 1),
        })

    # Verify DMT directionality (reuses forward cost already computed above)
    if dmt_cost_fwd is not None:
        cost_rev, _ = dijkstra(graphs["time_dmt_s"], goal_id, start_id)
        print(
            "\nDMT direction check: fwd =", round(dmt_cost_fwd, 2), "s (", round(dmt_cost_fwd / 60, 2), "min )",
            "rev =", round(cost_rev, 2), "s (", round(cost_rev / 60, 2), "min )",
            "diff =", round(dmt_cost_fwd - cost_rev, 2), "s",
        )

    # Save route map image
    png_path = os.path.join(folder, route["file"])
    draw_map(route["name"], found_paths, id_to_point, starts, ends, start_id, goal_id, png_path)
    print("Saved map:", route["file"])

# Save both CSV tables
pd.DataFrame(summary_rows).to_csv(summary_csv, sep=";", decimal=",", index=False, encoding="utf-8-sig")
pd.DataFrame(route_rows).to_csv(routes_csv, sep=";", decimal=",", index=False, encoding="utf-8-sig")

print("\nSaved summary table:", os.path.basename(summary_csv))
print("Saved route points:", os.path.basename(routes_csv))

# Prepare undirected graph for Minimum Spanning Tree (2D polyline length)
print("\n--- Minimum Spanning Tree (MST) ---")
edge_list, adj = build_undirected_edges(point_to_id, starts, ends, edges, mode="length_2d_m")

# Run Kruskal algorithm with Weighted Union and Path Compression
t0 = time.perf_counter()
k_weight, k_edges, k_comp = kruskal_mst(nodes, edge_list)
t_kruskal = time.perf_counter() - t0
print("Kruskal + Weighted Union + Path Compression:")
print("  MST edges:", len(k_edges), "| Total length:", round(k_weight / 1000, 2), "km | Components:", k_comp, "| Time:", round(t_kruskal, 4), "s")

# Run Jarnik / Prim algorithm
t0 = time.perf_counter()
p_weight, p_edges, p_comp = prim_mst(nodes, adj)
t_prim = time.perf_counter() - t0
print("Jarnik / Prim:")
print("  MST edges:", len(p_edges), "| Total length:", round(p_weight / 1000, 2), "km | Components:", p_comp, "| Time:", round(t_prim, 4), "s")

# Verify that both MST algorithms yield the same total weight
print("Kruskal vs Prim difference:", round(abs(k_weight - p_weight), 6), "m")

# Save MST map images
draw_mst(k_edges, id_to_point, "Minimum Spanning Tree (Kruskal) - 2D length", os.path.join(folder, "mst_kruskal.png"))
draw_mst(p_edges, id_to_point, "Minimum Spanning Tree (Jarnik/Prim) - 2D length", os.path.join(folder, "mst_prim.png"))
print("Saved MST maps: mst_kruskal.png, mst_prim.png")

# Run Floyd-Warshall on a subset of 100 nodes
print("\n--- Floyd-Warshall (All-Pairs Shortest Paths) ---")
subset_nodes = nodes[:100]
t0 = time.perf_counter()
dist_matrix = floyd_warshall(graphs["length_2d_m"], subset_nodes)
t_fw = time.perf_counter() - t0
print("Subset nodes:", len(subset_nodes), "| Time:", round(t_fw, 4), "s")

# Save distance matrix to CSV
fw_df = pd.DataFrame.from_dict(dist_matrix, orient="index")
fw_df.to_csv(fw_csv, sep=";", decimal=",", encoding="utf-8-sig")
print("Saved distance matrix:", os.path.basename(fw_csv))