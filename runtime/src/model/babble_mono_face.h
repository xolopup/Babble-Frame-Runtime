#pragma once

#include "model/model_runner.h"
#include "model/face_shapes.h"
#include "model/model_spec.h"
#include "model/pipeline.h"
#include "model/postprocess/face_post.h"
#include "model/postprocess/one_euro.h"

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace babble {

namespace face {
// These are the Baballonia OneEuroFilter defaults for this model.
inline constexpr OneEuroParams kOneEuro{0.5, 3.0, 1.0};
}

// The "babble_mono_face" pipeline runs a single-camera face model on a Babble face tracker: the built-in Baballonia
// mono face model, a custom model (see model/model_spec.h), or the adapted model: the newer Baballonia face model with a
// last layer that "Adapt to my face" learned from the wearer's own recordings (see train/face_adapt.h).
//
// Config: "model" (the built-in .pte), "model_source" ("builtin", "custom" or "adapted"), "custom_model" (a .pte or .onnx file,
// relative to <config dir>/models or absolute), "custom" (an optional inline ModelSpec that overrides the one in the
// <model>.json file next to the model), "adapted_model" (the .onnx file that the last layer runs on), "adapted_head" (the
// last layer, a .head file relative to <config dir>/models or absolute), "adapted_cpus" (the CPUs that share the work of
// the adapted model with the pipeline thread). "model_source", "custom_model" and "adapted_head" are live settings: the model is swapped on
// the pipeline thread before the next frame, and a model that fails to load leaves the current one running.
//
// "addon_model" (live too, "" = none) is a second, small model that runs on the same frames after the main one, for the
// shapes that it does better or that the main model does not have (see face::kAddonPrefix). It never stops the main
// model: if it fails to load or run, the main model's values are used.
class BabbleMonoFace : public PipelineBase {
public:
    BabbleMonoFace(const nlohmann::json &cfg, PipelineDeps deps);
    ~BabbleMonoFace() override;
    bool init() override;
    bool set_option(const std::string &key, const nlohmann::json &value) override;
    nlohmann::json info() const override;

    // Convert one camera image into the input of the current model, which is public for the tests.
    void prepare(const Frame &f, float *input);

    // Where custom models live: <config dir>/models.
    static std::filesystem::path models_dir();

private:
    struct Model;
    enum class Kind { Builtin, Custom, Adapted, Addon };
    static const char *kind_name(Kind k);
    std::unique_ptr<Model> load_model(Kind kind, const std::string &path, std::string *error);
    void prepare(const Frame &f, const Model &m, float *input);
    // Runs a model on a frame: its calibrated values are in m.values afterwards. False if it could not run.
    bool run_model(Model &m, const Frame &f, uint64_t capture_ns);
    void apply_addon();
    void process(const StereoFrame &frames) override;
    std::vector<std::pair<SignalId, Signal>> neutral(uint64_t now_ns) const override;
    void reset_session() override { reset_pending_ = true; }
    void apply_pending();

    struct Roi {
        uint32_t x = 0, y = 0, w = 0, h = 0;
    };
    Roi roi_;
    float gain_ = 1.0f;
    int quarter_turns_ = 0;
    bool flip_h_ = false, flip_v_ = false;
    std::unique_ptr<Model> model_, addon_;
    std::vector<SignalId> retired_;   // Signals of an earlier model that the current one does not write.

    std::vector<uint8_t> tmp_a_, tmp_b_, small_, take_;
    std::atomic<bool> reset_pending_{false};

    // Model switching and status, shared with the main thread.
    mutable std::mutex mutex_;
    struct Request {
        Kind kind = Kind::Builtin;
        std::string path;
    };
    std::optional<Request> pending_;
    std::atomic<bool> has_pending_{false};
    std::optional<std::string> pending_addon_;
    Kind kind_ = Kind::Builtin;
    std::string custom_path_, adapted_path_;
    const std::string &path_of(Kind k) const { return k == Kind::Adapted ? adapted_path_ : custom_path_; }
    nlohmann::json info_;
};

}
