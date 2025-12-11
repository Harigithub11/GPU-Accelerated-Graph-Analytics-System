#include <iostream>
#include "../core/graph.h"
#include <omp.h>

void connected_components_cpu(const Graph& graph, std::vector<int>& component_ids) {
    component_ids.resize(graph.num_vertices);
    
    // Initialize: each vertex is its own component
    #pragma omp parallel for
    for (int i = 0; i < graph.num_vertices; i++) {
        component_ids[i] = i;
    }
    
    bool changed = true;
    int iterations = 0;
    
    while (changed) {
        changed = false;
        iterations++;
        
        #pragma omp parallel for reduction(||:changed)
        for (int v = 0; v < graph.num_vertices; v++) {
            int my_comp = component_ids[v];
            int start = graph.row_offsets[v];
            int end = graph.row_offsets[v + 1];
            
            for (int edge = start; edge < end; edge++) {
                int neighbor = graph.col_indices[edge];
                int neighbor_comp = component_ids[neighbor];
                
                if (neighbor_comp < my_comp) {
                    component_ids[v] = neighbor_comp;
                    changed = true;
                }
            }
        }
    }
    
    std::cout << "CPU Connected Components converged in " 
              << iterations << " iterations" << std::endl;
}