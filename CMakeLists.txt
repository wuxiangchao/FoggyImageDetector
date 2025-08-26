# CMake 最低版本要求
cmake_minimum_required(VERSION 3.29)

# 项目名称
project(FoggyImageDetector)

# 设置 C++ 标准

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui Qml Quick QuickControls2)

find_package(Threads REQUIRED)

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(fog_detector main.cpp)

target_link_libraries(fog_detector
        PRIVATE
        ${OpenCV_LIBS}
        ${CMAKE_THREAD_LIBS_INIT}
)




