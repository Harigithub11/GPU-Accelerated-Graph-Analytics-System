#include <iostream>
#include "../core/graph.h"
#include <queue>
#include <limits>
#include <omp.h>

void sssp_cpu_dijkstra(const Graph& graph, int source, std::vector<float>& distances) {
    const float INF = std::numeric_limits<float>::infinity();
    distances.assign(graph.num_vertices, INF);
    
    using PII = std::pair<float, int>; // (distance, vertex)
    std::priority_queue<PII, std::vector<PII>, std::greater<PII>> pq;
    
    distances[source] = 0.0f;
    pq.push({0.0f, source});
    
    while (!pq.empty()) {
        auto [dist, v] = pq.top();
        pq.pop();
        
        if (dist > distances[v]) continue;
        
        int start = graph.row_offsets[v];
        int end = graph.row_offsets[v + 1];
        
        for (int edge = start; edge < end; edge++) {
            int neighbor = graph.col_indices[edge];
            float weight = graph.edge_weights[edge];
            float new_dist = distances[v] + weight;
            
            if (new_dist < distances[neighbor]) {
                distances[neighbor] = new_dist;
                pq.push({new_dist, neighbor});
            }
        }
    }
}

void sssp_cpu_bellman_ford(const Graph& graph, int source, std::vector<float>& distances) {
    const float INF = std::numeric_limits<float>::infinity();
    distances.assign(graph.num_vertices, INF);
    distances[source] = 0.0f;
    
    // V-1 iterations
    for (int iter = 0; iter < graph.num_vertices - 1; iter++) {
        bool updated = false;
        
        #pragma omp parallel for reduction(||:updated)
        for (int v = 0; v < graph.num_vertices; v++) {
            if (distances[v] == INF) continue;
            
            int start = graph.row_offsets[v];
            int end = graph.row_offsets[v + 1];
            
            for (int edge = start; edge < end; edge++) {
                int neighbor = graph.col_indices[edge];
                float weight = graph.edge_weights[edge];
                float new_dist = distances[v] + weight;
                
                if (new_dist < distances[neighbor]) {
                    #pragma omp critical
                    {
                        if (new_dist < distances[neighbor]) {
                            distances[neighbor] = new_dist;
                            updated = true;
                        }
                    }
                }
            }
        }
        
        if (!updated) break; // Early termination
    }
}