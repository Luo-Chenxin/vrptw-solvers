#pragma once

#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace alns {

constexpr double EPS = 1e-6;
constexpr int SEGMENT_SIZE = 50;
constexpr double REACTION_FACTOR = 0.1;
constexpr double RANK_EXPONENT = 3.0;

struct Instance {
    int n = 0;
    int K = 0;
    double Q = 0.0;
    std::vector<double> q, a, b, s;
    // 行主序扁平矩阵；距离由 Python 侧按统一 dist_mode 预先计算。
    std::vector<double> c;
    std::vector<double> relatedness;

    double distance(int i, int j) const { return c[i * (n + 1) + j]; }
    double shaw_relatedness(int i, int j) const {
        return relatedness[i * (n + 1) + j];
    }
};

struct Route {
    std::vector<int> nodes;  // 不含两端仓库
    double load = 0.0;
    double cost = 0.0;
    // 下标 0 和 nodes.size()+1 分别是出发、返回仓库。
    std::vector<double> earliest;
    std::vector<double> latest;

    void update(const Instance& inst);
    double insertion_delta(const Instance& inst, int customer, int pos) const;
    bool insertion_feasible(const Instance& inst, int customer, int pos) const;
};

struct Solution {
    std::vector<Route> routes;

    double cost() const;
    std::vector<std::vector<int>> route_lists() const;
};

class Random {
public:
    explicit Random(std::uint32_t seed) : engine_(seed) {}

    double uniform01();
    int below(int size);
    int between(int low, int high);
    int choice_index(int size) { return below(size); }

    template <typename T>
    void shuffle(std::vector<T>& values) {
        for (int i = static_cast<int>(values.size()) - 1; i > 0; --i) {
            int j = below(i + 1);
            std::swap(values[i], values[j]);
        }
    }

    template <typename T>
    std::vector<T> sample(const std::vector<T>& population, int k) {
        std::vector<T> copy = population;
        for (int i = 0; i < k; ++i) {
            int j = i + below(static_cast<int>(copy.size()) - i);
            std::swap(copy[i], copy[j]);
        }
        copy.resize(k);
        return copy;
    }

private:
    std::mt19937 engine_;
};

struct Params {
    double time_limit = 10.0;
    std::uint32_t seed = 0;
    std::vector<std::string> destroy_operators;
    std::vector<std::string> repair_operators;
    bool adaptive = true;
    std::string acceptance = "sa";
    // 0：正式计时模式；>0：固定迭代模式，降温也按迭代进度计算。
    int iteration_limit = 0;
};

struct OperatorStats {
    int selected = 0;
    int accepted = 0;
    int new_best = 0;
    double score = 0.0;
    int fallbacks = 0;
};

struct Result {
    std::vector<std::vector<int>> routes;
    double objective = 0.0;
    double runtime = 0.0;
    double initial_obj = 0.0;
    double temperature0 = 0.0;
    int iterations = 0;
    int accepted = 0;
    std::vector<std::pair<double, double>> trace;
    std::map<std::string, OperatorStats> operator_stats;
    std::map<std::string, std::map<std::string, double>> final_weights;
    std::map<std::string,
             std::vector<std::pair<int, std::map<std::string, double>>>>
        weight_history;
};

Result run(const Instance& inst, const Params& params);

bool full_route_feasible(const Instance& inst, const std::vector<int>& nodes);
bool full_solution_feasible(const Instance& inst, const Solution& solution); // 仅供内部 Debug 断言和绑定层诊断使用，不属于 Python 公共接口。
void build_relatedness(Instance& inst);

}  // namespace alns
