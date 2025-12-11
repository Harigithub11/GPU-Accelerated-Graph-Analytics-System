#pragma once
#include <chrono>
#include <iostream>

class Timer {
    std::chrono::high_resolution_clock::time_point start_time;
    std::chrono::high_resolution_clock::time_point end_time;
    
public:
    void start() {
        start_time = std::chrono::high_resolution_clock::now();
    }
    
    void stop() {
        end_time = std::chrono::high_resolution_clock::now();
    }
    
    double getMilliseconds() const {
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_time);
        return duration.count() / 1000.0;
    }
    
    void printElapsed(const std::string& label) const {
        std::cout << label << ": " << getMilliseconds() << " ms" << std::endl;
    }
};