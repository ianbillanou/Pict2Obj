cmake_minimum_required(VERSION 3.22.1)
project(pict2obj_gs CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(gs SHARED gs/gs.cpp gs/mesh.cpp gs/depth.cpp gs/texture.cpp jni.cpp)
target_include_directories(gs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# Release-level optimisation even in debug builds: training is unusably slow without it.
target_compile_options(gs PRIVATE -O3 -fno-math-errno -ffp-contract=fast)
target_link_libraries(gs android log)
