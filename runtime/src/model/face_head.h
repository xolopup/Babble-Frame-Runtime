#pragma once

// The last layer of the "adapted" face model, which the runtime computes itself. The model (resources/models/
// face_vit_240_int8.onnx) gives 768 features of an image next to its own 45 shapes; "Adapt to my face" learns a new last
// layer on these features (see train/face_adapt.h) and the face pipeline runs it.
//
//   output[k] = sum over r of p[r, k] * sigmoid(sum over f of w[r, f] * feature[f] + b[r])
//
// File (.head), little-endian: "BBLHEAD1", uint32 length of the JSON, the JSON
//   {"features": F, "rows": R, "outputs": [K shape names], "seed": the lowest full strength (see face::Calibration)},
// then float32 w[R * F], b[R], p[R * K].

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace babble::face {

struct FaceHead {
    size_t features = 0, rows = 0;
    std::vector<std::string> outputs;
    float seed = 0.5f;
    std::vector<float> w, b, p;

    void apply(const float *feature, float *out) const;   // out has outputs.size() values.
    bool save(const std::filesystem::path &file) const;   // Through a .tmp file.
    static std::optional<FaceHead> load(const std::filesystem::path &file, std::string *error = nullptr);
};

// The output of the model file that holds the features.
inline constexpr const char *kFeatureOutput = "head_normed";
// The takes keep the camera image at this size, so the live image goes through it too before the model's own size.
inline constexpr unsigned kTakeSize = 224;

}
