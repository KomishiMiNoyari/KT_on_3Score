cmake_minimum_required(VERSION 3.16)
project(GestureDetector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui dnn imgcodecs)

add_executable(GestureDetector main.cpp)
target_include_directories(GestureDetector PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(GestureDetector PRIVATE ${OpenCV_LIBS})