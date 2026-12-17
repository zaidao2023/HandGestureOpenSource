// TVM mobile runtime glue for libhand_gesture.so.
//
// The individual TVM runtime sources (tvm-ffi core, tvm-tirx runtime, Relax
// VM) are compiled directly as CMake sources; see the HG_BACKEND=tvm block in
// CMakeLists.txt. This translation unit only installs the Android logcat
// logging override that TVM's logging.cc picks up when TVM_LOG_CUSTOMIZE is
// defined.
//
// Note: the upstream apps/android_rpc tvm_runtime.h amalgamation references
// src/runtime/registry.cc, which does not exist in this TVM checkout, so we
// compile the needed sources explicitly instead of using that header.
// See docs/tvm_android_deployment/03_backend_implementation.md for details.

#define TVM_LOG_CUSTOMIZE 1
#define TVM_FFI_USE_LIBBACKTRACE 0

#include <tvm/runtime/logging.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/c_api.h>

#include <android/log.h>

#include <string>

namespace tvm {
namespace runtime {
namespace detail {

[[noreturn]] void LogFatalImpl(const std::string& file, int lineno,
                               const std::string& message) {
    std::string m = file + ":" + std::to_string(lineno) + ": " + message;
    __android_log_write(ANDROID_LOG_FATAL, "TVM_RUNTIME", m.c_str());
    throw tvm::ffi::Error("InternalError", message,
                          TVMFFIBacktrace(file.c_str(), lineno, "", 0));
}

void LogMessageImpl(const std::string& file, int lineno, int level,
                    const std::string& message) {
    std::string m = file + ":" + std::to_string(lineno) + ": " + message;
    __android_log_write(ANDROID_LOG_DEBUG + level, "TVM_RUNTIME", m.c_str());
}

}  // namespace detail
}  // namespace runtime
}  // namespace tvm
