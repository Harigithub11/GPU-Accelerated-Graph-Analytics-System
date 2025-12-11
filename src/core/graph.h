#ifndef GRAPH_H
#define GRAPH_H

#include <vector>
#include <string>
#include <fstream>
#include <sstream>

class Graph {
public:
    int num_vertices;
    int num_edges;
    
    // CSR format (outgoing edges)
    std::vector<int> row_offsets;
    std::vector<int> col_indices;
    std::vector<float> edge_weights;

    // Transpose CSR format (incoming edges) - for pull-based BFS
    std::vector<int> transpose_row_offsets;
    std::vector<int> transpose_col_indices;
    bool has_transpose;

    Graph() : num_vertices(0), num_edges(0), has_transpose(false) {}
    ~Graph() {}

    void loadFromFile(const std::string& filename);
    void generateRandomGraph(int vertices, int avg_degree);
    void buildTranspose();  // Build transpose graph for pull operations
    void printStats() const;
};

#endif // GRAPH_H