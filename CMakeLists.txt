cmake_minimum_required(VERSION 3.18)
project(vrptw_alns_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 使用现代 FindPython，避免 pybind11 回退到已移除的旧查找模块。
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(alns_cpp MODULE
    cpp/bindings.cpp
    cpp/src/alns.cpp
    cpp/src/operators.cpp
)
target_include_directories(alns_cpp PRIVATE cpp/include)

if(MSVC)
    target_compile_options(alns_cpp PRIVATE $<$<CONFIG:Release>:/O2>)
else()
    target_compile_options(alns_cpp PRIVATE $<$<CONFIG:Release>:-O3>)
endif()

# 本地性能实验可打开；默认关闭，避免生成只能在特定 CPU 上运行的 wheel。
option(VRPTW_NATIVE_ARCH "Optimize for the build machine CPU" OFF)
if(VRPTW_NATIVE_ARCH AND NOT MSVC)
    target_compile_options(alns_cpp PRIVATE $<$<CONFIG:Release>:-march=native>)
endif()

install(TARGETS alns_cpp
    LIBRARY DESTINATION .
    RUNTIME DESTINATION .
)
