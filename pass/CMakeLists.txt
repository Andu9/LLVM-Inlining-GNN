cmake_minimum_required(VERSION 3.16)
project(InlineGraphPass LANGUAGES CXX)

find_package(ZLIB REQUIRED)
find_package(LibXml2 REQUIRED)
find_package(LLVM REQUIRED CONFIG)

message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "LLVM include dirs: ${LLVM_INCLUDE_DIRS}")

separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND "${LLVM_DEFINITIONS}")

add_library(InlineGraphPass SHARED InlineGraphPass.cpp)

target_include_directories(InlineGraphPass PRIVATE
  ${LLVM_INCLUDE_DIRS}
  C:/msys64/ucrt64/include
)

target_compile_definitions(InlineGraphPass PRIVATE
  ${LLVM_DEFINITIONS_LIST}
)

set_target_properties(InlineGraphPass PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED YES
)

llvm_map_components_to_libnames(LLVM_LIBS
  Core
  Analysis
  Passes
  Support
  IRReader
)

target_link_libraries(InlineGraphPass PRIVATE ${LLVM_LIBS})