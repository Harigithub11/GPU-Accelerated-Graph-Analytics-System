#include <iostream>
#include "../core/graph.h"
#include <queue>
#include <limits>
#include <omp.h>

void bfs_cpu_serial(const Graph& graph, int source, std::vector<int>& distances) {
    // Serial BFS for small graphs
    distances.assign(graph.num_vertices, -1);
    std::queue<int> frontier;
    
    distances[source] = 0;
    frontier.push(source);
    
    while (!frontier.empty()) {
        int v = frontier.front();
        frontier.pop();
        
        int start = graph.row_offsets[v];
        int end = graph.row_offsets[v + 1];
        
        for (int edge = start; edge < end; edge++) {
            int neighbor = graph.col_indices[edge];
            
            if (distances[neighbor] == -1) {
                distances[neighbor] = distances[v] + 1;
                frontier.push(neighbor);
            }
        }
    }
}

void bfs_cpu_parallel(const Graph& graph, int source, std::vector<int>& distances) {
    // Level-synchronous BFS with OpenMP
    distances.assign(graph.num_vertices, -1);
    std::vector<int> current_frontier, next_frontier;
    
    distances[source] = 0;
    current_frontier.push_back(source);
    
    int level = 0;
    
    while (!current_frontier.empty()) {
        next_frontier.clear();
        
        #pragma omp parallel
        {
            std::vector<int> local_frontier;
            
            #pragma omp for nowait
            for (int i = 0; i < (int)current_frontier.size(); i++) {
                int v = current_frontier[i];
                int start = graph.row_offsets[v];
                int end = graph.row_offsets[v + 1];
                
                for (int edge = start; edge < end; edge++) {
                    int neighbor = graph.col_indices[edge];
                    
                    // Atomic check-and-set
                    #pragma omp critical
                    {
                        if (distances[neighbor] == -1) {
                            distances[neighbor] = level + 1;
                            local_frontier.push_back(neighbor);
                        }
                    }
                }
            }
            
            #pragma omp critical
            {
                next_frontier.insert(next_frontier.end(), 
                                   local_frontier.begin(), 
                                   local_frontier.end());
            }
        }
        
        current_frontier.swap(next_frontier);
        level++;
    }
}