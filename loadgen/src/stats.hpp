// Percentiles and one summary per load level.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

// Linear interpolation between ranks, the same rule as numpy.percentile. q is in [0, 100].
inline double percentile(std::vector<double> v, double q) {
    if (v.empty() || q < 0 || q > 100) throw std::invalid_argument("percentile: empty data or bad q");
    std::sort(v.begin(), v.end());
    const double rank = q / 100.0 * static_cast<double>(v.size() - 1);
    const auto low = static_cast<size_t>(std::floor(rank));
    const size_t high = std::min(low + 1, v.size() - 1);
    return v[low] + (rank - static_cast<double>(low)) * (v[high] - v[low]);
}
