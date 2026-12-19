# A local SDK avoids a second copy of the large GPU provider.
set(ort_default "$ENV{ONNXRUNTIME_ROOT}")
if(NOT ort_default AND EXISTS "$ENV{HOME}/.local/opt/onnxruntime-linux-x64-gpu-1.22.0")
  set(ort_default "$ENV{HOME}/.local/opt/onnxruntime-linux-x64-gpu-1.22.0")
endif()
set(ONNXRUNTIME_ROOT "${ort_default}" CACHE PATH "GPU SDK prefix, empty to fetch the Linux archive")
set(onnx_root "${ONNXRUNTIME_ROOT}")
if(NOT onnx_root)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to the GPU SDK for this platform")
  endif()
  FetchContent_Declare(onnxruntime
    URL https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-gpu-1.22.0.tgz
    URL_HASH SHA256=2a19dbfa403672ec27378c3d40a68f793ac7a6327712cd0e8240a86be2b10c55)
  FetchContent_MakeAvailable(onnxruntime)
  set(onnx_root "${onnxruntime_SOURCE_DIR}")
endif()
foreach(file include/onnxruntime_cxx_api.h lib/libonnxruntime.so lib/libonnxruntime_providers_cuda.so)
  if(NOT EXISTS "${onnx_root}/${file}")
    message(FATAL_ERROR "Missing ${onnx_root}/${file}. Set ONNXRUNTIME_ROOT to a GPU SDK or leave it empty to download.")
  endif()
endforeach()
add_library(ONNXRuntime::ONNXRuntime SHARED IMPORTED)
set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
  IMPORTED_LOCATION "${onnx_root}/lib/libonnxruntime.so"
  INTERFACE_INCLUDE_DIRECTORIES "${onnx_root}/include")
