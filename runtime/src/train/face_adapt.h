#pragma once

// "Adapt to my face": learns a new last layer (model/face_head.h) for the face model that the runtime ships, from the
// recorded takes. The model turns every image into features once; only the last layer is trained, which takes seconds and
// needs no PyTorch. The layer starts as the model's own one and is pulled back to it, so it stays sensible where the takes
// say little. Shapes that the model does not have start from nothing.
//
// The settings come from tests across recording sets of different days (train on some, score on another one): there it beat
// both the built-in model with a correction and an own small network, which only worked on the set it had learned from.

#include "model/face_head.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace babble::train {

// Turns images into features. Not thread safe; made and used on the worker thread of the trainer.
class IFaceFeatures {
public:
    virtual ~IFaceFeatures() = default;
    virtual size_t size() const = 0;
    virtual uint64_t id() const = 0;   // Changes when the model changes, so that kept features are not used for another one.
    // `image` is a take image, w x h grayscale. False on an error.
    virtual bool run(const uint8_t *image, uint32_t w, uint32_t h, float *features) = 0;
};
// The model file with ONNX Runtime on `threads` threads, which inherit the CPUs of the calling thread. nullptr on an error.
std::unique_ptr<IFaceFeatures> load_face_features(const std::string &onnx, int threads, std::string *error);

// Every third frame of a take. Its features are kept in a .feat file next to the take, so that the model sees each take
// only once.
struct TakeData {
    size_t size = 0, features = 0;
    std::vector<float> x;      // size * features
    std::vector<float> y;      // size * kLabelCount
    std::vector<float> base;   // size * kShapeCount: the outputs of the model that ran while it recorded, NAN = none.
};
// False if the take cannot be read, the model fails, or `go_on` (called before each frame) returns false.
bool read_take(const std::filesystem::path &bin, IFaceFeatures &model, const std::function<bool()> &go_on, TakeData *out);

// How well a take shows its expression, 0..1: how closely the better one of two models follows the label, the model that
// ran while it recorded and the shipped one (`head`).
struct TakeScore {
    bool judged = false;       // False: no model has a shape of this take, so nobody can tell.
    float quality = 0;
    bool other_side = false;   // The face moved to the wrong side.
};
struct Step;
// `builtin`: the take was recorded with the built-in model, so its left and right count for other_side.
TakeScore score_take(const Step &step, const TakeData &take, const face::FaceHead &head, bool builtin);

struct AdaptData {
    size_t features = 0;
    std::vector<std::string> shapes;   // The label names.
    std::vector<float> x;              // n * features
    std::vector<float> y;              // n * shapes.size()
    // n values, or empty: 1 = only the labels of the tongue shapes are known (a take of talking).
    std::vector<uint8_t> tongue_only;
    bool known(size_t i, size_t shape) const {
        return i >= tongue_only.size() || !tongue_only[i] || shapes[shape].starts_with("tongue");
    }
    size_t size() const { return features ? x.size() / features : 0; }
};

// The new layer gives the shapes that reach full strength in the data, and the other shapes of the model unchanged. `progress` gets 0..1; false from it cancels.
// nullopt if cancelled, or if no shape is covered.
std::optional<face::FaceHead> adapt_head(const face::FaceHead &base, const AdaptData &data,
                                         const std::function<bool(float)> &progress = {});
// The mean absolute error of a layer over the shapes that it gives and that reach full strength in the data.
float head_error(const face::FaceHead &head, const AdaptData &data);

}
