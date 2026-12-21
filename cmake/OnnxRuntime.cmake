set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "GPU SDK prefix, empty to fetch the Linux archive")
set(onnx_root "${ONNXRUNTIME_ROOT}")
if(NOT onnx_root)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to the GPU SDK for this platform")
  endif()
  set(onnxruntime_version 1.22.0)
  FetchContent_Declare(onnxruntime
    URL "https://github.com/microsoft/onnxruntime/releases/download/v${onnxruntime_version}/onnxruntime-linux-x64-gpu-${onnxruntime_version}.tgz"
    TLS_VERIFY ON)
  FetchContent_MakeAvailable(onnxruntime)
  set(onnx_root "${onnxruntime_SOURCE_DIR}")
endif()
foreach(file include/onnxruntime_cxx_api.h lib/libonnxruntime.so
             lib/libonnxruntime_providers_cuda.so lib/libonnxruntime_providers_shared.so)
  if(NOT EXISTS "${onnx_root}/${file}")
    message(FATAL_ERROR "Missing ${onnx_root}/${file}. Set ONNXRUNTIME_ROOT to a GPU SDK or leave it empty to download.")
  endif()
endforeach()

# The CUDA provider loads at runtime, so the linker cannot catch missing cuDNN.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env
    "LD_LIBRARY_PATH=${onnx_root}/lib:${CUDAToolkit_LIBRARY_DIR}:$ENV{LD_LIBRARY_PATH}"
    ldd "${onnx_root}/lib/libonnxruntime_providers_cuda.so"
    OUTPUT_VARIABLE libraries RESULT_VARIABLE status)
  string(REGEX MATCHALL "[^ \t\n]+ => not found" missing "${libraries}")
  if(NOT status EQUAL 0)
    message(WARNING "Could not check ONNX Runtime dependencies with ldd.")
  elseif(missing)
    list(JOIN missing ", " missing)
    message(WARNING "${missing}. Install matching CUDA and cuDNN runtime libraries before "
                    "encoding audio. The bundled SDK uses CUDA 12 and cuDNN 9.")
  else()
    message(STATUS "ONNX Runtime CUDA provider dependencies found")
  endif()
endif()

add_library(ONNXRuntime::ONNXRuntime SHARED IMPORTED)
set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
  IMPORTED_LOCATION "${onnx_root}/lib/libonnxruntime.so"
  INTERFACE_INCLUDE_DIRECTORIES "${onnx_root}/include")
