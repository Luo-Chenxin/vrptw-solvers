#pragma once

#include <optional>
#include <string>
#include <vector>

#include "alns/alns.hpp"

namespace alns {

enum class DestroyType { Random, Worst, Shaw, Route };
enum class RepairType { Greedy, Regret2, Regret3 };

struct Destroyed {
    Solution partial;
    std::vector<int> removed;
};

DestroyType parse_destroy(const std::string& name);
RepairType parse_repair(const std::string& name);
Destroyed destroy(const Instance& inst, const Solution& current, int k,
                  DestroyType type, Random& rng);
std::optional<Solution> repair(const Instance& inst, Solution partial,
                               std::vector<int> removed, RepairType type,
                               Random& rng);
std::pair<int, int> removal_bounds(int n);

}  // namespace alns
