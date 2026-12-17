cmake_minimum_required(VERSION 3.16)
project(velta_policy_node LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# Use an installed Velta package (via `make -C runtime install PREFIX=...` and
# CMAKE_PREFIX_PATH) when available; otherwise fall back to VELTA_PREFIX or the
# sibling runtime/ directory in a source checkout.
find_package(Velta QUIET)

add_executable(velta_policy_node src/velta_policy_node.cpp)
target_include_directories(velta_policy_node PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(TARGET Velta::velta)
    target_link_libraries(velta_policy_node Velta::velta)
else()
    set(VELTA_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime"
        CACHE PATH "Directory containing velta.h and libvelta")
    find_path(VELTA_INCLUDE_DIR velta.h
        HINTS "${VELTA_PREFIX}" "${VELTA_PREFIX}/include"
        REQUIRED)
    find_library(VELTA_LIBRARY
        NAMES velta libvelta.so.1 libvelta.1.dylib
        HINTS "${VELTA_PREFIX}" "${VELTA_PREFIX}/lib"
        REQUIRED)
    target_include_directories(velta_policy_node PRIVATE "${VELTA_INCLUDE_DIR}")
    target_link_libraries(velta_policy_node "${VELTA_LIBRARY}")
endif()

target_compile_options(velta_policy_node PRIVATE -Wall -Wextra)
ament_target_dependencies(velta_policy_node rclcpp sensor_msgs std_msgs)

install(TARGETS velta_policy_node
    DESTINATION lib/${PROJECT_NAME})

ament_package()
