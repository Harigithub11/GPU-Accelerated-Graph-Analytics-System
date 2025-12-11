import random
import os

def generate_dense_graph(num_vertices, avg_degree, filename):
    edges = set()
    target_edges = num_vertices * avg_degree // 2
    
    print(f"Generating {filename} with {num_vertices} vertices, target {target_edges} edges...")
    
    while len(edges) < target_edges:
        u = random.randint(0, num_vertices - 1)
        v = random.randint(0, num_vertices - 1)
        if u != v:
            edges.add((min(u, v), max(u, v)))
        
        if len(edges) % 50000 == 0:
            print(f"Progress: {len(edges)}/{target_edges} edges")
    
    datasets_dir = r"C:\\Users\\ASUS\\OneDrive\\Desktop\\CS\\graph-analytics\\datasets"
    filepath = os.path.join(datasets_dir, filename)
    
    with open(filepath, 'w') as f:
        for u, v in edges:
            f.write(f"{u} {v}\n")
    
    print(f"Generated {filepath} with {len(edges)} edges, avg degree ~{2*len(edges)/num_vertices}")

# Generate much larger and denser graphs
generate_dense_graph(50000, 100, "large_graph_50k.txt")     # 2.5M edges
generate_dense_graph(100000, 100, "large_graph_100k.txt")   # 5M edges
generate_dense_graph(200000, 100, "large_graph_200k.txt")   # 10M edges