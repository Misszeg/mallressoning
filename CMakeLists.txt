
CMAKE_MINIMUM_REQUIRED(VERSION 3.8)

PROJECT(reasoning)
SET(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
SET(CMAKE_BUILD_TYPE RELEASE)
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DPATH=\"\\\"${PROJECT_SOURCE_DIR}\\\"\"")
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D${CMAKE_SYSTEM_NAME}")
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -pthread")
set(INC_DIR "/home/girt/reasoning/include")
SET(CMAKE_PREFIX_PATH /opt/intel/openvino_2023/runtime/lib) # 设置 OpenVino路径(以实际安装路径为准)
SET(BIN_NAME "run")

add_definitions(-D _GLIBCXX_USE_CXX11_ABI=1)
add_compile_definitions(PROJECT_DIR="${PROJECT_SOURCE_DIR}")

FIND_PACKAGE(InferenceEngine REQUIRED)
FIND_PACKAGE(Eigen3 REQUIRED)
FIND_PACKAGE(OpenCV 4.5.3)
FIND_PACKAGE(Threads)

INCLUDE_DIRECTORIES(${InferenceEngine_INCLUDE_DIRS})
INCLUDE_DIRECTORIES(${EIGEN3_INCLUDE_DIR})
INCLUDE_DIRECTORIES(${FFTW3_INCLUDE_DIR})
include_directories(${INC_DIR}) # 头文件目录

#add_subdirectory(Src)
add_executable(reasoning ${PROJECT_SOURCE_DIR}/main.cpp 
${PROJECT_SOURCE_DIR}/Logging.h
${PROJECT_SOURCE_DIR}/Src/RMVideoCapture/RMVideoCapture.cpp
${PROJECT_SOURCE_DIR}/Src/RMVideoCapture/include/CameraApi.h
${PROJECT_SOURCE_DIR}/Src/RMVideoCapture/include/CameraDefine.h
${PROJECT_SOURCE_DIR}/Src/RMVideoCapture/include/CameraStatus.h
${PROJECT_SOURCE_DIR}/Src/RMVideoCapture/include/RMVideoCapture.h
                      )  
target_link_libraries(reasoning ${OpenCV_LIBS} libMVSDK.so )
TARGET_LINK_LIBRARIES(reasoning ${CMAKE_THREAD_LIBS_INIT}
                                  ${OpenCV_LIBS}
                                  ${Eigen3_LIBRARIES}
                                  ${InferenceEngine_LIBRARIES}
                                  )
