cmake_minimum_required(VERSION 3.16)
project(xena_analysis C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)


add_library(xena_analysis SHARED
  xena_analysis.c
)
set_target_properties(xena_analysis PROPERTIES
  OUTPUT_NAME "xena_analysis"
  VERSION 1.0.0
  SOVERSION 1
)

target_link_libraries(xena_analysis PRIVATE m)

option(XENA_ENABLE_VULKAN "Enable Vulkan GPU acceleration" ON)
if(XENA_ENABLE_VULKAN)
  find_package(Vulkan QUIET)
  if(Vulkan_FOUND)
    target_compile_definitions(xena_analysis PRIVATE XENA_HAS_VULKAN=1)
    target_link_libraries(xena_analysis PRIVATE Vulkan::Vulkan)
    message(STATUS "Vulkan GPU acceleration: ENABLED")
  else()
    message(STATUS "Vulkan GPU acceleration: NOT FOUND (CPU fallback)")
  endif()
endif()

add_executable(xena_demo xena_demo.c)
target_link_libraries(xena_demo PRIVATE xena_analysis m)

install(TARGETS xena_analysis LIBRARY DESTINATION lib)
install(FILES xena_analysis.h DESTINATION include)
