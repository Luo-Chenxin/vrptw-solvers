#include "alns/alns.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <set>
#include <stdexcept>

#include "alns/operators.hpp"

namespace alns {
namespace {

using Clock = std::chrono::steady_clock;

void validate_params(const Instance& inst, const Params& params) {
    if (inst.n < 1 || inst.K < 1) throw std::invalid_argument("n 和 K 必须大于 0");
    if (!std::isfinite(params.time_limit) || params.time_limit <= 0) {
        throw std::invalid_argument("time_limit 必须大于 0");
    }
    if (params.iteration_limit < 0) {
        throw std::invalid_argument("iteration_limit 不能为负数");
    }
    if (params.destroy_operators.empty() || params.repair_operators.empty()) {
        throw std::invalid_argument("destroy 和 repair 算子池都不能为空");
    }
    std::set<std::string> destroys(params.destroy_operators.begin(),
                                   params.destroy_operators.end());
    std::set<std::string> repairs(params.repair_operators.begin(),
                                  params.repair_operators.end());
    if (destroys.size() != params.destroy_operators.size()
        || repairs.size() != params.repair_operators.size()) {
        throw std::invalid_argument("算子池内不能有重复算子");
    }
    for (const auto& name : params.destroy_operators) (void)parse_destroy(name);
    for (const auto& name : params.repair_operators) (void)parse_repair(name);
    if (params.acceptance != "sa" && params.acceptance != "improve_only") {
        throw std::invalid_argument("未知接受准则: " + params.acceptance);
    }
}

Solution initial_solution(const Instance& inst, Random& rng) {
    std::vector<int> order(inst.n);
    for (int i = 0; i < inst.n; ++i) order[i] = i + 1;
    std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
        if (inst.b[lhs] != inst.b[rhs]) return inst.b[lhs] < inst.b[rhs];
        if (inst.a[lhs] != inst.a[rhs]) return inst.a[lhs] < inst.a[rhs];
        return lhs < rhs;
    });

    int attempts = inst.n <= inst.K ? 1 : 50;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        if (attempt > 0) rng.shuffle(order);
        // greedy_repair 内部还会打乱客户顺序，与 Python 参照实现一致。
        auto initial = repair(inst, Solution{}, order, RepairType::Greedy, rng);
        if (initial) return std::move(*initial);
    }
    throw std::runtime_error("贪心构造未找到可行初始解；请检查算例本身是否可行");
}

template <typename T>
T select_operator(const std::vector<T>& types, const std::vector<std::string>& names,
                  const std::map<std::string, double>& weights, Random& rng) {
    if (types.size() == 1) return types.front();
    double total = 0.0;
    for (const auto& name : names) total += weights.at(name);
    double threshold = rng.uniform01() * total;
    double cumulative = 0.0;
    for (int i = 0; i < static_cast<int>(types.size()); ++i) {
        cumulative += weights.at(names[i]);
        if (threshold < cumulative) return types[i];
    }
    return types.back();
}

void update_weights(const std::vector<std::string>& names,
                    std::map<std::string, double>& weights,
                    std::map<std::string, int>& usage,
                    std::map<std::string, double>& scores) {
    for (const auto& name : names) {
        if (usage[name] > 0) {
            double mean_score = scores[name] / usage[name];
            weights[name] = (1.0 - REACTION_FACTOR) * weights[name]
                            + REACTION_FACTOR * mean_score;
        }
        usage[name] = 0;
        scores[name] = 0.0;
    }
}

bool accept(double delta, double temperature, const std::string& criterion,
            Random& rng) {
    if (criterion == "improve_only") return delta < -EPS;
    // 模拟退火保留上坡逃逸能力；较优或等值解不额外消耗随机数。
    return delta <= EPS
           || (temperature > EPS && rng.uniform01() < std::exp(-delta / temperature));
}

}  // namespace

Result run(const Instance& input, const Params& params) {
    validate_params(input, params);
    Instance inst = input;  // Shaw 矩阵每次求解只构造一次。
    build_relatedness(inst);

    std::vector<DestroyType> destroy_types;
    std::vector<RepairType> repair_types;
    for (const auto& name : params.destroy_operators) {
        destroy_types.push_back(parse_destroy(name));
    }
    for (const auto& name : params.repair_operators) {
        repair_types.push_back(parse_repair(name));
    }

    auto start = Clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    Random rng(params.seed);
    Solution current = initial_solution(inst, rng);
    double current_obj = current.cost();
    Solution best = current;
    double best_obj = current_obj;

    Result result;
    result.initial_obj = current_obj;
    result.temperature0 = current_obj > EPS
                              ? 0.05 * current_obj / std::log(2.0) : 0.0;
    result.trace.emplace_back(elapsed(), best_obj);

    auto [k_min, k_max] = removal_bounds(inst.n);
    std::map<std::string, std::map<std::string, double>> weights;
    std::map<std::string, std::map<std::string, int>> segment_usage;
    std::map<std::string, std::map<std::string, double>> segment_scores;
    for (const auto& [kind, names] : std::vector<std::pair<std::string, std::vector<std::string>>>{
             {"destroy", params.destroy_operators}, {"repair", params.repair_operators}}) {
        for (const auto& name : names) {
            weights[kind][name] = 1.0;
            segment_usage[kind][name] = 0;
            segment_scores[kind][name] = 0.0;
            result.operator_stats[kind + "." + name] = OperatorStats{};
        }
    }

    while (true) {
        double time_used = elapsed();
        if (time_used >= params.time_limit) break;
        if (params.iteration_limit > 0 && result.iterations >= params.iteration_limit) break;

        // 固定迭代模式连降温也脱离墙钟时间，才能严格复现同一次搜索。
        double progress = params.iteration_limit > 0
                              ? static_cast<double>(result.iterations) / params.iteration_limit
                              : time_used / params.time_limit;
        double temperature = result.temperature0 * std::max(0.0, 1.0 - progress);
        int k = rng.between(k_min, k_max);
        DestroyType destroy_type = select_operator(
            destroy_types, params.destroy_operators, weights["destroy"], rng);
        RepairType repair_type = select_operator(
            repair_types, params.repair_operators, weights["repair"], rng);
        // 枚举值用于分派，字符串名用于统计；按所配置顺序找到当前名称。
        int destroy_pos = static_cast<int>(std::find(destroy_types.begin(), destroy_types.end(),
                                                     destroy_type) - destroy_types.begin());
        int repair_pos = static_cast<int>(std::find(repair_types.begin(), repair_types.end(),
                                                    repair_type) - repair_types.begin());
        // 算子池不允许重复，因此按值反查不会混淆同名统计。
        const std::string& destroy_name = params.destroy_operators[destroy_pos];
        const std::string& repair_name = params.repair_operators[repair_pos];
        for (const auto& [kind, name] : std::vector<std::pair<std::string, std::string>>{
                 {"destroy", destroy_name}, {"repair", repair_name}}) {
            auto& stats = result.operator_stats[kind + "." + name];
            ++stats.selected;
            ++segment_usage[kind][name];
        }

        if (destroy_type == DestroyType::Route
            && std::all_of(current.routes.begin(), current.routes.end(), [&](const Route& route) {
                   return static_cast<int>(route.nodes.size()) > k;
               })) {
            ++result.operator_stats["destroy.route"].fallbacks;
        }
        Destroyed destroyed = destroy(inst, current, k, destroy_type, rng);
        auto candidate = repair(inst, std::move(destroyed.partial),
                                std::move(destroyed.removed), repair_type, rng);
        ++result.iterations;

        double score = 0.0;
        bool accepted_candidate = false;
        bool new_best = false;
        if (candidate) {
#ifndef NDEBUG
            assert(full_solution_feasible(inst, *candidate));
#endif
            double candidate_obj = candidate->cost();
            double delta = candidate_obj - current_obj;
            bool improves_current = delta < -EPS;
            if (accept(delta, temperature, params.acceptance, rng)) {
                accepted_candidate = true;
                ++result.accepted;
                if (candidate_obj < best_obj - EPS) {
                    score = 3.0;
                    new_best = true;
                    best = *candidate;
                    best_obj = candidate_obj;
                    result.trace.emplace_back(elapsed(), best_obj);
                } else if (improves_current) {
                    score = 2.0;
                } else {
                    score = 1.0;
                }
                current = std::move(*candidate);
                current_obj = candidate_obj;
            }
        }

        // 一对 destroy/repair 共同产生结果，因此获得相同 credit。
        for (const auto& [kind, name] : std::vector<std::pair<std::string, std::string>>{
                 {"destroy", destroy_name}, {"repair", repair_name}}) {
            auto& stats = result.operator_stats[kind + "." + name];
            stats.score += score;
            segment_scores[kind][name] += score;
            if (accepted_candidate) ++stats.accepted;
            if (new_best) ++stats.new_best;
        }

        if (params.adaptive && result.iterations % SEGMENT_SIZE == 0) {
            update_weights(params.destroy_operators, weights["destroy"],
                           segment_usage["destroy"], segment_scores["destroy"]);
            update_weights(params.repair_operators, weights["repair"],
                           segment_usage["repair"], segment_scores["repair"]);
            result.weight_history["destroy"].emplace_back(result.iterations, weights["destroy"]);
            result.weight_history["repair"].emplace_back(result.iterations, weights["repair"]);
        }
    }

#ifndef NDEBUG
    assert(full_solution_feasible(inst, best));
#endif
    result.objective = best_obj;
    result.routes = best.route_lists();
    result.runtime = elapsed();
    result.final_weights = std::move(weights);
    return result;
}

}  // namespace alns
