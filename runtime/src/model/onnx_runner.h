#pragma once

// An IModelRunner for ONNX models, with ONNX Runtime loaded at run time (dlopen), so the runtime builds and runs
// without it and only ONNX models need it. The library is libonnxruntime.so.1 next to the babble-runtime binary
// (the build copies it there), or the file in $BABBLE_ONNXRUNTIME, or the build tree's copy for tests.
// It uses the libstdc++ of the OS while babble-runtime has its own, so babble-runtime must not export its copy (see
// runtime/exports.map).

#include "model/model_runner.h"

#include <memory>
#include <string>
#include <vector>

namespace babble {

class OnnxRunner : public IModelRunner {
public:
    OnnxRunner();
    ~OnnxRunner() override;

    // How many threads run the model, before load() (default 1: only the calling thread). The others run on `cpus`, or
    // where the thread that calls load() may run if that is empty.
    void set_threads(int threads, std::vector<int> cpus = {}) {
        threads_ = threads;
        cpus_ = std::move(cpus);
    }
    bool load(const std::filesystem::path &model) override;
    std::span<const TensorSpec> inputs() const override { return inputs_; }
    std::span<const TensorSpec> outputs() const override { return outputs_; }
    bool run(std::span<const TensorView> in, std::span<TensorView> out) override;
    bool resolve(std::span<const std::vector<int64_t>> input_shapes) override;

    const std::string &error() const { return error_; }   // Why the last load or run failed.

    // True if ONNX Runtime can be loaded; otherwise *why says what is missing. *version gets its version.
    static bool available(std::string *why = nullptr, std::string *version = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<TensorSpec> inputs_, outputs_;
    std::string error_;
    int threads_ = 1;
    std::vector<int> cpus_;
};

}
