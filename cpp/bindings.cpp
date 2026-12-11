#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "alns/alns.hpp"

namespace py = pybind11;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

std::vector<double> vector_from_1d(const DoubleArray& array, const char* name) {
    if (array.ndim() != 1) throw std::invalid_argument(std::string(name) + " 必须是一维数组");
    return std::vector<double>(array.data(), array.data() + array.size());
}

py::dict solve(const DoubleArray& demand, const DoubleArray& ready,
               const DoubleArray& due, const DoubleArray& service,
               const DoubleArray& distance, int max_vehicles, double capacity,
               double time_limit, std::uint32_t seed,
               std::vector<std::string> destroy_operators,
               std::vector<std::string> repair_operators, bool adaptive,
               const std::string& acceptance, int iteration_limit) {
    alns::Instance inst;
    inst.q = vector_from_1d(demand, "demand");
    inst.a = vector_from_1d(ready, "ready");
    inst.b = vector_from_1d(due, "due");
    inst.s = vector_from_1d(service, "service");
    inst.n = static_cast<int>(inst.q.size()) - 1;
    inst.K = max_vehicles;
    inst.Q = capacity;
    if (inst.n < 1 || inst.a.size() != inst.q.size()
        || inst.b.size() != inst.q.size() || inst.s.size() != inst.q.size()) {
        throw std::invalid_argument("demand/ready/due/service 必须等长且包含仓库");
    }
    if (distance.ndim() != 2 || distance.shape(0) != inst.n + 1
        || distance.shape(1) != inst.n + 1) {
        throw std::invalid_argument("distance 必须是 (n+1, n+1) 矩阵");
    }
    inst.c = std::vector<double>(distance.data(), distance.data() + distance.size());

    alns::Params params;
    params.time_limit = time_limit;
    params.seed = seed;
    params.destroy_operators = std::move(destroy_operators);
    params.repair_operators = std::move(repair_operators);
    params.adaptive = adaptive;
    params.acceptance = acceptance;
    params.iteration_limit = iteration_limit;

    alns::Result result;
    {
        // C++ 搜索没有全局可变状态，释放 GIL 后可并行运行不同算例或种子。
        py::gil_scoped_release release;
        result = alns::run(inst, params);
    }

    py::dict out;
    out["routes"] = py::cast(result.routes);
    out["objective"] = result.objective;
    out["runtime"] = result.runtime;
    out["trace"] = py::cast(result.trace);
    out["time_limit"] = time_limit;
    out["seed"] = seed;
    out["destroy_operators"] = py::cast(params.destroy_operators);
    out["repair_operators"] = py::cast(params.repair_operators);
    out["adaptive"] = adaptive;
    out["acceptance"] = acceptance;
    out["iteration_limit"] = iteration_limit;
    out["iterations"] = result.iterations;
    out["accepted"] = result.accepted;
    out["initial_obj"] = result.initial_obj;
    out["temperature0"] = result.temperature0;
    out["final_weights"] = py::cast(result.final_weights);
    out["weight_history"] = py::cast(result.weight_history);

    py::dict stats;
    for (const auto& [name, value] : result.operator_stats) {
        py::dict item;
        item["selected"] = value.selected;
        item["accepted"] = value.accepted;
        item["new_best"] = value.new_best;
        item["score"] = value.score;
        if (name == "destroy.route") item["fallbacks"] = value.fallbacks;
        stats[name.c_str()] = item;
    }
    out["operator_stats"] = stats;
    return out;
}   //solve

}  // namespace

PYBIND11_MODULE(alns_cpp, m) {
    m.doc() = "VRPTW ALNS native extension";
    m.def("solve", &solve,
          py::arg("demand"), py::arg("ready"), py::arg("due"),
          py::arg("service"), py::arg("distance"),
          py::arg("max_vehicles"), py::arg("capacity"),
          py::arg("time_limit"), py::arg("seed"),
          py::arg("destroy_operators"), py::arg("repair_operators"),
          py::arg("adaptive"), py::arg("acceptance"),
          py::arg("iteration_limit")=0);
}
