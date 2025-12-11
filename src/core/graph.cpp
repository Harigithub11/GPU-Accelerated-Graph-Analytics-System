#include "graph.h"
#include <iostream>
#include <algorithm>
#include <random>

void Graph::loadFromFile(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }
    
    // Read edge list format: source target weight
    std::vector<std::tuple<int, int, float>> edges;
    int max_vertex = 0;
    
    std::string line;
    while (std::getline(file, line)) {
        if (line[0] == '#' || line[0] == '%') continue; // Skip comments
        
        std::istringstream iss(line);
        int src, dst;
        float weight = 1.0f;
        
        iss >> src >> dst;
        if (iss >> weight) {} // Optional weight
        
        edges.push_back({src, dst, weight});
        max_vertex = std::max(max_vertex, std::max(src, dst));
    }
    
    num_vertices = max_vertex + 1;
    num_edges = edges.size();
    
    // Convert to CSR format
    std::sort(edges.begin(), edges.end());
    
    row_offsets.resize(num_vertices + 1, 0);
    col_indices.resize(num_edges);
    edge_weights.resize(num_edges);
    
    for (const auto& [src, dst, weight] : edges) {
        row_offsets[src + 1]++;
    }
    
    for (int i = 0; i < num_vertices; i++) {
        row_offsets[i + 1] += row_offsets[i];
    }
    
    std::vector<int> counters = row_offsets;
    for (const auto& [src, dst, weight] : edges) {
        int pos = counters[src]++;
        col_indices[pos] = dst;
        edge_weights[pos] = weight;
    }
}

void Graph::generateRandomGraph(int vertices, int avg_degree) {
    num_vertices = vertices;
    num_edges = vertices * avg_degree;
    
    row_offsets.resize(num_vertices + 1);
    col_indices.resize(num_edges);
    edge_weights.resize(num_edges, 1.0f);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, vertices - 1);
    
    for (int i = 0; i <= num_vertices; i++) {
        row_offsets[i] = i * avg_degree;
    }
    
    for (int i = 0; i < num_edges; i++) {
        col_indices[i] = dis(gen);
    }
}

void Graph::buildTranspose() {
    // Build transpose graph: if edge u->v exists, add v->u in transpose
    transpose_row_offsets.resize(num_vertices + 1, 0);
    transpose_col_indices.resize(num_edges);

    // Count incoming edges for each vertex
    for (int v = 0; v < num_vertices; v++) {
        for (int i = row_offsets[v]; i < row_offsets[v+1]; i++) {
            int neighbor = col_indices[i];
            transpose_row_offsets[neighbor + 1]++;
        }
    }

    // Prefix sum to get offsets
    for (int i = 0; i < num_vertices; i++) {
        transpose_row_offsets[i + 1] += transpose_row_offsets[i];
    }

    // Fill transpose edges
    std::vector<int> counters = transpose_row_offsets;
    for (int v = 0; v < num_vertices; v++) {
        for (int i = row_offsets[v]; i < row_offsets[v+1]; i++) {
            int neighbor = col_indices[i];
            int pos = counters[neighbor]++;
            transpose_col_indices[pos] = v;  // Reverse edge: neighbor <- v
        }
    }

    has_transpose = true;
}

void Graph::printStats() const {
    std::cout << "Graph Statistics:" << std::endl;
    std::cout << "  Vertices: " << num_vertices << std::endl;
    std::cout << "  Edges: " << num_edges << std::endl;
    std::cout << "  Avg Degree: " << (float)num_edges / num_vertices << std::endl;
}