#include "alns/operators.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace alns {
namespace {

int node_at(const std::vector<int>& nodes, int pos) {
    if (pos == 0 || pos == static_cast<int>(nodes.size()) + 1) return 0;
    return nodes[pos - 1];
}

struct InsertionOption {
    double delta = std::numeric_limits<double>::infinity();
    int route_index = -1;  // -1 表示新开路线
    int position = 0;
};

std::optional<InsertionOption> best_in_route(const Instance& inst,
                                             const Route& route,
                                             int route_index, int customer) {
    std::optional<InsertionOption> best;
    double best_delta = std::numeric_limits<double>::infinity();
    for (int pos = 0; pos <= static_cast<int>(route.nodes.size()); ++pos) {
        double delta = route.insertion_delta(inst, customer, pos);
        if (delta >= best_delta - EPS) continue;
        if (!route.insertion_feasible(inst, customer, pos)) continue;
        best_delta = delta;
        best = InsertionOption{delta, route_index, pos};
    }
    return best;
}

std::optional<InsertionOption> new_route_option(const Instance& inst,
                                                const Solution& solution,
                                                int customer) {
    if (static_cast<int>(solution.routes.size()) >= inst.K) return std::nullopt;
    if (!full_route_feasible(inst, {customer})) return std::nullopt;
    double delta = inst.distance(0, customer) + inst.distance(customer, 0);
    return InsertionOption{delta, -1, 0};
}

std::optional<InsertionOption> best_insertion(const Instance& inst,
                                              const Solution& solution,
                                              int customer) {
    std::optional<InsertionOption> best;
    double best_delta = std::numeric_limits<double>::infinity();
    for (int r = 0; r < static_cast<int>(solution.routes.size()); ++r) {
        auto option = best_in_route(inst, solution.routes[r], r, customer);
        if (option && option->delta < best_delta - EPS) {
            best = option;
            best_delta = option->delta;
        }
    }
    auto fresh = new_route_option(inst, solution, customer);
    if (fresh && fresh->delta < best_delta - EPS) best = fresh;
    return best;
}

std::vector<InsertionOption> insertion_options(const Instance& inst,
                                               const Solution& solution,
                                               int customer) {
    std::vector<InsertionOption> options;
    for (int r = 0; r < static_cast<int>(solution.routes.size()); ++r) {
        auto option = best_in_route(inst, solution.routes[r], r, customer);
        if (option) options.push_back(*option);
    }
    auto fresh = new_route_option(inst, solution, customer);
    if (fresh) options.push_back(*fresh);
    // 稳定排序保持 Python 版的路线顺序及新路线最后参与并列的规则。
    std::stable_sort(options.begin(), options.end(),
                     [](const auto& lhs, const auto& rhs) {
                         return lhs.delta < rhs.delta;
                     });
    return options;
}

void apply_insertion_in_place(const Instance& inst, Solution& solution,
                              int customer, const InsertionOption& option) {
    if (option.route_index < 0) {  // route_index=-1
        Route route;
        route.nodes = {customer};
        route.update(inst);
        solution.routes.push_back(std::move(route));
        return;
    }
    Route& route = solution.routes.at(option.route_index);
    route.nodes.insert(route.nodes.begin() + option.position, customer);
    route.update(inst);  // 只重算实际发生变化的一条路线
}

Solution remove_customers(const Instance& inst, const Solution& routes,
                          const std::vector<int>& removed) {
    std::vector<char> is_removed(inst.n + 1, false);
    for (int customer : removed) is_removed.at(customer) = true;

    Solution partial;
    for (const Route& old_route : routes.routes) {
        Route route;
        for (int customer : old_route.nodes) {
            if (!is_removed[customer]) route.nodes.push_back(customer);
        }
        if (!route.nodes.empty()) {
            route.update(inst);
            partial.routes.push_back(std::move(route));
        }
    }
    return partial;
}

Destroyed random_removal(const Instance& inst, const Solution& current, int k,
                         Random& rng) {
    std::vector<int> customers(inst.n);
    std::iota(customers.begin(), customers.end(), 1);
    std::vector<int> removed = rng.sample(customers, k);
    return {remove_customers(inst, current, removed), std::move(removed)};
}

int ranked_index(int size, Random& rng) {
    if (size <= 0) throw std::invalid_argument("排名候选列表不能为空");
    return std::min(static_cast<int>(std::pow(rng.uniform01(), RANK_EXPONENT) * size),
                    size - 1);
}

Destroyed worst_removal(const Instance& inst, const Solution& current, int k,
                        Random& rng) {
    Solution partial = current;
    std::vector<int> removed;
    removed.reserve(k);

    while (static_cast<int>(removed.size()) < k) {
        std::vector<std::pair<double, int>> ranked;
        for (const Route& route : partial.routes) {
            for (int pos = 0; pos < static_cast<int>(route.nodes.size()); ++pos) {
                int customer = route.nodes[pos];
                int prev = node_at(route.nodes, pos);
                int next = node_at(route.nodes, pos + 2);
                double saving = inst.distance(prev, customer)
                                + inst.distance(customer, next)
                                - inst.distance(prev, next);
                ranked.emplace_back(saving, customer);
            }
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& lhs, const auto& rhs) {
                             return lhs.first > rhs.first;
                         });
        int customer = ranked.at(ranked_index(static_cast<int>(ranked.size()), rng)).second;
        removed.push_back(customer);
        // 删除相邻客户会改变其他客户的 saving，因此每轮都重新计算。
        partial = remove_customers(inst, partial, {customer});
    }
    return {std::move(partial), std::move(removed)};
}

Destroyed shaw_removal(const Instance& inst, const Solution& current, int k,
                       Random& rng) {
    std::set<int> remaining;
    for (int customer = 1; customer <= inst.n; ++customer) remaining.insert(customer);
    std::vector<int> initial(remaining.begin(), remaining.end());
    int first = initial[rng.choice_index(static_cast<int>(initial.size()))];
    std::vector<int> removed = {first};
    remaining.erase(first);

    while (static_cast<int>(removed.size()) < k) {
        int reference = removed[rng.choice_index(static_cast<int>(removed.size()))];
        std::vector<int> ranked(remaining.begin(), remaining.end());
        std::sort(ranked.begin(), ranked.end(), [&](int lhs, int rhs) {
            double left = inst.shaw_relatedness(reference, lhs);
            double right = inst.shaw_relatedness(reference, rhs);
            return left == right ? lhs < rhs : left < right;
        });
        int customer = ranked[ranked_index(static_cast<int>(ranked.size()), rng)];
        removed.push_back(customer);
        remaining.erase(customer);
    }
    return {remove_customers(inst, current, removed), std::move(removed)};
}

Destroyed route_removal(const Instance& inst, const Solution& current, int k,
                        Random& rng) {
    std::vector<int> eligible;
    for (int r = 0; r < static_cast<int>(current.routes.size()); ++r) {
        if (static_cast<int>(current.routes[r].nodes.size()) <= k) eligible.push_back(r);
    }
    if (eligible.empty()) return random_removal(inst, current, k, rng);

    int route_index = eligible[rng.choice_index(static_cast<int>(eligible.size()))];
    std::vector<int> removed = current.routes[route_index].nodes;
    Solution partial = current;
    partial.routes.erase(partial.routes.begin() + route_index);
    if (static_cast<int>(removed.size()) < k) {
        std::vector<int> remaining;
        for (const Route& route : partial.routes) {
            remaining.insert(remaining.end(), route.nodes.begin(), route.nodes.end());
        }
        std::sort(remaining.begin(), remaining.end());
        std::vector<int> extra = rng.sample(remaining, k - static_cast<int>(removed.size()));
        removed.insert(removed.end(), extra.begin(), extra.end());
    }
    return {remove_customers(inst, partial, removed), std::move(removed)};
}

std::optional<Solution> greedy_repair(const Instance& inst, Solution partial,
                                      std::vector<int> removed, Random& rng) {
    rng.shuffle(removed);
    for (int customer : removed) {
        auto option = best_insertion(inst, partial, customer);
        if (!option) return std::nullopt;
        apply_insertion_in_place(inst, partial, customer, *option);
    }
    return partial;
}

double regret_value(const std::vector<InsertionOption>& options, int degree) {
    if (static_cast<int>(options.size()) < degree) {
        return std::numeric_limits<double>::infinity();
    }
    double best = options.front().delta;
    double regret = 0.0;
    for (int i = 1; i < degree; ++i) regret += options[i].delta - best;
    return regret;
}

std::optional<Solution> regret_repair(const Instance& inst, Solution partial,
                                      std::vector<int> removed, int degree,
                                      Random& rng) {
    rng.shuffle(removed);  // 相同 regret 时由该顺序打破并列
    while (!removed.empty()) {
        int best_index = -1;
        double best_regret = -std::numeric_limits<double>::infinity();
        std::vector<InsertionOption> best_options;
        for (int i = 0; i < static_cast<int>(removed.size()); ++i) {
            auto options = insertion_options(inst, partial, removed[i]);
            if (options.empty()) return std::nullopt;
            double regret = regret_value(options, degree);
            if (regret > best_regret) {
                best_index = i;
                best_regret = regret;
                best_options = std::move(options);
            }
        }
        assert(best_index >= 0);
        int customer = removed[best_index];
        apply_insertion_in_place(inst, partial, customer, best_options.front());
        removed.erase(removed.begin() + best_index);
    }
    return partial;
}

void check_removal_size(const Instance& inst, int k) {
    if (k < 1 || k > inst.n) {
        throw std::invalid_argument("移除数 k 必须在 [1, n] 内");
    }
}

}  // namespace

void Route::update(const Instance& inst) {
    const int m = static_cast<int>(nodes.size());
    load = std::accumulate(nodes.begin(), nodes.end(), 0.0,
                           [&](double sum, int customer) {
                               return sum + inst.q[customer];
                           });
    cost = 0.0;
    for (int pos = 0; pos <= m; ++pos) {
        cost += inst.distance(node_at(nodes, pos), node_at(nodes, pos + 1));
    }

    earliest.assign(m + 2, 0.0);
    latest.assign(m + 2, 0.0);
    earliest[0] = inst.a[0];
    for (int pos = 1; pos <= m + 1; ++pos) {
        int prev = node_at(nodes, pos - 1);
        int current = node_at(nodes, pos);
        earliest[pos] = std::max(
            inst.a[current],
            earliest[pos - 1] + inst.s[prev] + inst.distance(prev, current));
    }
    latest[m + 1] = inst.b[0];
    for (int pos = m; pos >= 0; --pos) {
        int current = node_at(nodes, pos);
        int next = node_at(nodes, pos + 1);
        latest[pos] = std::min(
            inst.b[current],
            latest[pos + 1] - inst.s[current] - inst.distance(current, next));
    }
}

double Route::insertion_delta(const Instance& inst, int customer, int pos) const {
    int prev = node_at(nodes, pos);
    int next = node_at(nodes, pos + 1);
    return inst.distance(prev, customer) + inst.distance(customer, next)
           - inst.distance(prev, next);
}

bool Route::insertion_feasible(const Instance& inst, int customer, int pos) const {
    if (load + inst.q[customer] > inst.Q + EPS) return false;
    int prev = node_at(nodes, pos);
    int next = node_at(nodes, pos + 1);
    double customer_start = std::max(
        inst.a[customer],
        earliest[pos] + inst.s[prev] + inst.distance(prev, customer));
    bool feasible = customer_start <= inst.b[customer] + EPS;
    if (feasible) {
        double successor_start = std::max(
            inst.a[next], customer_start + inst.s[customer]
                              + inst.distance(customer, next));
        feasible = successor_start <= latest[pos + 1] + EPS;
    }
#ifndef NDEBUG
    // 上面的 O(1) 判断是性能优化，不是另一套约束语义；Debug 下逐候选交叉验证。
    std::vector<int> candidate = nodes;
    candidate.insert(candidate.begin() + pos, customer);
    assert(full_route_feasible(inst, candidate) == feasible);
#endif
    return feasible;
}

double Solution::cost() const {
    return std::accumulate(routes.begin(), routes.end(), 0.0,
                           [](double sum, const Route& route) {
                               return sum + route.cost;
                           });
}

std::vector<std::vector<int>> Solution::route_lists() const {
    std::vector<std::vector<int>> result;
    result.reserve(routes.size());
    for (const Route& route : routes) result.push_back(route.nodes);
    return result;
}

double Random::uniform01() {
    // 显式拼出 53 位随机小数，避免依赖标准库的 distribution 实现细节。复现Python random.random() 的效果
    std::uint64_t high = engine_() >> 5;
    std::uint64_t low = engine_() >> 6;
    return (high * 67108864.0 + low) / 9007199254740992.0;
}

int Random::below(int size) {
    if (size <= 0) throw std::invalid_argument("随机区间必须非空");
    constexpr std::uint64_t RANGE = std::uint64_t{1} << 32;
    std::uint64_t bound = static_cast<std::uint64_t>(size);
    std::uint64_t limit = RANGE - RANGE % bound;  // 拒绝采样消除取模偏差
    std::uint32_t value;
    do {
        value = engine_();
    } while (value >= limit);
    return static_cast<int>(value % bound);
}

int Random::between(int low, int high) {
    if (low > high) throw std::invalid_argument("随机区间下界不能大于上界");
    return low + below(high - low + 1);
}

bool full_route_feasible(const Instance& inst, const std::vector<int>& nodes) {
    if (nodes.empty()) return false;
    double load = 0.0;
    for (int customer : nodes) load += inst.q[customer];
    if (load > inst.Q + EPS) return false;

    double t = inst.a[0];
    int prev = 0;
    for (int pos = 0; pos <= static_cast<int>(nodes.size()); ++pos) {
        int current = pos == static_cast<int>(nodes.size()) ? 0 : nodes[pos];
        t = std::max(t + inst.s[prev] + inst.distance(prev, current),
                     inst.a[current]);
        if (t > inst.b[current] + EPS) return false;
        prev = current;
    }
    return true;
}

bool full_solution_feasible(const Instance& inst, const Solution& solution) {
    if (static_cast<int>(solution.routes.size()) > inst.K) return false;
    std::vector<int> seen(inst.n + 1, 0);
    for (const Route& route : solution.routes) {
        if (!full_route_feasible(inst, route.nodes)) return false;
        for (int customer : route.nodes) {
            if (customer < 1 || customer > inst.n || ++seen[customer] != 1) return false;
        }
    }
    return std::all_of(seen.begin() + 1, seen.end(), [](int count) { return count == 1; });
}

void build_relatedness(Instance& inst) {
    double max_distance = 0.0;
    for (int i = 1; i <= inst.n; ++i) {
        for (int j = 1; j <= inst.n; ++j) {
            max_distance = std::max(max_distance, inst.distance(i, j));
        }
    }
    double distance_denominator = max_distance > EPS ? max_distance : 1.0;
    double horizon = inst.b[0] - inst.a[0];
    double time_denominator = horizon > EPS ? 2.0 * horizon : 1.0;
    double demand_denominator = inst.Q > EPS ? inst.Q : 1.0;

    inst.relatedness.assign((inst.n + 1) * (inst.n + 1), 0.0);
    for (int i = 1; i <= inst.n; ++i) {
        for (int j = i + 1; j <= inst.n; ++j) {
            double distance_term = inst.distance(i, j) / distance_denominator;
            double time_term = (std::abs(inst.a[i] - inst.a[j])
                                + std::abs(inst.b[i] - inst.b[j]))
                               / time_denominator;
            double demand_term = std::abs(inst.q[i] - inst.q[j]) / demand_denominator;
            double value = 0.5 * distance_term + 0.3 * time_term + 0.2 * demand_term;
            inst.relatedness[i * (inst.n + 1) + j] = value;
            inst.relatedness[j * (inst.n + 1) + i] = value;
        }
    }
}

DestroyType parse_destroy(const std::string& name) {
    if (name == "random") return DestroyType::Random;
    if (name == "worst") return DestroyType::Worst;
    if (name == "shaw") return DestroyType::Shaw;
    if (name == "route") return DestroyType::Route;
    throw std::invalid_argument("未知 destroy 算子: " + name);
}

RepairType parse_repair(const std::string& name) {
    if (name == "greedy") return RepairType::Greedy;
    if (name == "regret2") return RepairType::Regret2;
    if (name == "regret3") return RepairType::Regret3;
    throw std::invalid_argument("未知 repair 算子: " + name);
}

Destroyed destroy(const Instance& inst, const Solution& current, int k,
                  DestroyType type, Random& rng) {
    check_removal_size(inst, k);
    switch (type) {
        case DestroyType::Random: return random_removal(inst, current, k, rng);
        case DestroyType::Worst: return worst_removal(inst, current, k, rng);
        case DestroyType::Shaw: return shaw_removal(inst, current, k, rng);
        case DestroyType::Route: return route_removal(inst, current, k, rng);
    }
    throw std::logic_error("未处理的 destroy 算子");
}

std::optional<Solution> repair(const Instance& inst, Solution partial,
                               std::vector<int> removed, RepairType type,
                               Random& rng) {
    switch (type) {
        case RepairType::Greedy:
            return greedy_repair(inst, std::move(partial), std::move(removed), rng);
        case RepairType::Regret2:
            return regret_repair(inst, std::move(partial), std::move(removed), 2, rng);
        case RepairType::Regret3:
            return regret_repair(inst, std::move(partial), std::move(removed), 3, rng);
    }
    throw std::logic_error("未处理的 repair 算子");
}

std::pair<int, int> removal_bounds(int n) {
    int k_min = std::min(n, std::max(4, static_cast<int>(std::ceil(0.1 * n))));
    int k_max = std::min(n, std::max(k_min, std::min(40, static_cast<int>(std::floor(0.4 * n)))));
    return {k_min, k_max};
}

}  // namespace alns
