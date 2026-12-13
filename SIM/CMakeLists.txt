cmake_minimum_required(VERSION 3.16)
project(xena CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Geant4 REQUIRED ui_all vis_all)
include(${Geant4_USE_FILE})

add_executable(xena
  xena.cc
  construction.cc
  physics.cc
  primarygen.cc
  spectrum.cc
  sdetector.cc
  actions.cc
  scorestore.cc
  messenger.cc
)

target_link_libraries(xena PRIVATE ${Geant4_LIBRARIES})
