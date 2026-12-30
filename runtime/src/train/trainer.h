#pragma once

// Personal face model training: the runtime prompts the user through expressions, records the face camera with the
// expected blendshape values, and trains
//   1. a fast "correction" of the current face model's outputs (ridge regression, in C++, seconds), applied by the
//      remap stage (remap::FaceCorrection), and
//   2. optionally an add-on model with PyTorch on the headset (tools/train/train_face.py, minutes): a small CNN that
//      runs beside the built-in model and gives only the shapes that it does better, and shapes that the built-in
//      model does not have (face::kExtraShapes). The built-in model keeps giving all others.
//
// Every routine step is recorded on its own and kept in its own file, so one step (for example the tongue steps) can
// be recorded again on its own; training always uses the latest take of every recorded step of a recording set.
//
// ---- Routine ----------------------------------------------------------------------------------------------------
// A routine is a list of steps. Each step has targets: the blendshape values of the expression at full strength
// (shapes not listed are 0). Timeline of one step, from its start (t = 0):
//   prep     prep_s     "get ready" (not recorded)
//   relax    relax_s    neutral face, label 0
//   ramp     ramp_s     move into the expression, label rises linearly 0 -> 1
//   hold     hold_s     hold it, label 1
//   release  release_s  relax again, label falls linearly 1 -> 0
// label(t) * targets[shape] is the expected value of each shape. An extra shape (face::kExtraShapes) without a target
// follows its base shape, so "Funnel" also means both split funnel shapes.
// A step with a "dot" path shows a dot in the hold phase, which the user follows with the tongue: tongueUp, tongueDown,
// tongueLeft and tongueRight are then also multiplied by the dot's position (see dot_at()).
//
// ---- Files ------------------------------------------------------------------------------------------------------
// Everything lives in <data dir>/training/. Recordings and trained models are kept apart, so a set can be trained
// again at any time (with another trainer, or after more takes) and no training run overwrites an earlier model.
//
// Recording sets: sets/<set>/ (the set name is the folder name). The set "default" always exists; recordings go
// there until the user makes or opens another set. A set holds
//   session.json        {"name", "created", "routine": Routine JSON, "shapes": [the label names: kShapes, then kExtraShapes],
//                        "extra_base": {extra shape: the built-in shape that covers it more coarsely},
//                        "image": {"width": 224, "height": 224} (of new takes; a take file has its own size)}
//   step_<id>.bin       the samples of the latest take of that step (written to .tmp and renamed when complete)
//   step_<id>.json      {"id", "samples", "recorded_at" (unix s), "duration_s", "base": bool (base outputs present),
//                        "base_model": the face model that gave the base outputs (see TrainerDeps::base_model),
//                        "quality": 0..1}
// step_<id>.bin: a 24-byte header "BBLTRN02" + uint32 width, height, labels (63), base (45), then samples of
//   uint64 t_ns, float32 label[labels], float32 base[base] (NaN where the base model gave no value), uint8 image[w * h]
// little-endian. Takes of older runtimes have a 16-byte header "BBLTRN01" + width + height and 45 labels; they stay
// valid. The routine of a set gets the steps that a newer runtime adds when the set is opened. The image is the face
// camera frame resized (bilinear) to width x height grayscale, before any ROI
// (the face pipeline's ROI/rotate/flip are not applied; the USB source already rotates and flips each camera).
//
// Model library: models/<id>/, one folder per training run, never changed by later runs:
//   model.json          {"id", "name" (editable), "kind": "correction" | "addon" | "personal", "set": the set it was trained
//                        from, "created" (unix s), "steps": [step ids used], "frames", and for a correction
//                        "base_model": "builtin", "error_before", "error_after"; for the
//                        others "val_loss", and for an add-on "shapes": [the shapes it gives]}
//   correction.json     a correction (remap::FaceCorrection JSON), or
//   personal.onnx, personal.json, train.log   an add-on model (the PyTorch trainer's output), or a full personal
//                        model of an older runtime, which can still be used in place of the built-in one
// A correction for a pair of left and right shapes that was only recorded with both sides together ("Frown") learns
// the strength from the takes and keeps the left/right difference of the built-in model, so a one-sided expression
// needs no take of its own.
// A correction maps the built-in face model's outputs to the labels: it is trained only from the takes recorded
// while the built-in model ran, and it is used only with that model (the owner switches to the built-in model when
// a correction is turned on, and turns the correction off when a personal model is). An add-on works with both:
// the raw signals stay the built-in model's values, so corrections and recordings never see the add-on.
//
// state.json            {"set": the set that was open last}
// Older runtimes kept one folder per session directly in training/ (with correction.json and model/ inside); they
// are moved to sets/ and their trained results into the library on start.
//
// ---- The PyTorch trainer (tools/train/train_face.py, packaged as resources/runtime/train/train_face.py) ----------
//   <python> train_face.py --addon --session <set dir> --out <data dir>/training/models/<id> [--epochs N] [--threads N]
// Reads session.json and every step_*.bin and trains a small CNN on the images -> the labels of the shapes that the
// takes cover. It keeps only the shapes that it follows better on held-out frames than the built-in model (whose values
// are in the takes), and the extra shapes. A left/right pair with only two-sided takes stays with the built-in model.
// Writes <out>/personal.onnx (input [1,1,H,W] float32 = pixel/255, output [1,K]) and <out>/personal.json (a model
// description: "input": {"size": [W, H], "scale": 1/255}, "outputs": [K shape names],
// "activation": "clamp01"). Progress on stdout, one JSON object per line:
//   {"event": "start", "samples": n, "shapes": k, "epochs": e}
//   {"event": "epoch", "epoch": i, "epochs": e, "loss": x, "val_loss": y}
//   {"event": "done", "model": "<path>", "val_loss": y, "outputs": [the shapes the model gives]}
//   {"event": "error", "message": "..."}
// Exit code 0 on success. It must only need torch (no onnx package: it writes the ONNX file itself).

#include "sink/sink.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace babble {
class ExpressionState;
}

namespace babble::train {

inline constexpr int kImageSize = 224;      // The size of new takes; the USB face camera gives 240 x 240.
inline constexpr size_t kShapeCount = 45;   // The built-in model's shapes (face::kShapes).
inline constexpr size_t kLabelCount = kShapeCount + 18;   // The label vector: kShapes, then kExtraShapes.

struct Step {
    std::string id;            // [a-z0-9_]+, unique; also the file name.
    std::string label;         // Short name for lists ("Tongue out").
    std::string instruction;   // What to do, shown and spoken ("Stick your tongue straight out").
    std::map<std::string, float> targets;   // Shape -> value at full strength.
    double hold_s = 2.0;
    std::string group;         // For the lists: "Jaw", "Mouth", "Lips", "Cheeks", "Tongue", "Nose", "Neutral".
    bool optional = false;     // An extra (the one-sided steps): only recorded when the user picks it.
    // "" or "dot" / "dot_wide": follow a moving dot with the tongue, or "wave": the label goes up and down in the hold,
    // or "talk": the user talks. Only its tongue labels count (the tongue is in); the other shapes are not known.
    std::string path{};
};

struct Routine {
    std::string name = "face";
    double prep_s = 2.5, relax_s = 1.0, ramp_s = 1.2, release_s = 1.2;
    std::vector<Step> steps;
    double step_duration(const Step &s) const { return relax_s + ramp_s + s.hold_s + release_s; }
};
Routine default_routine();
nlohmann::json to_json(const Routine &r);
std::optional<Routine> routine_from_json(const nlohmann::json &j, std::string *error = nullptr);
// The label (0..1) of a step at t seconds after the end of its prep, or nullopt outside the recorded part.
std::optional<float> step_label(const Routine &r, const Step &s, double t);
// The dot of a step with a dot path at the same time t: x -1 (left, as in a mirror) .. 1, y -1 (down) .. 1, never outside
// the unit circle. It rests at the centre outside the hold phase. nullopt without one.
struct Dot {
    float x = 0, y = 0;
};
std::optional<Dot> dot_at(const Routine &r, const Step &s, double t);
// The label vector (kLabelCount values) of a step at time t. The dot counts a moment late, as the tongue follows it.
void step_values(const Routine &r, const Step &s, double t, float *out);

// What the UIs (the dashboard Train page and the web UI) show.
struct StepStatus {
    std::string id, label, group;
    bool recorded = false;
    uint32_t samples = 0;
    float quality = 0;         // 0..1: how well the current model already follows this step (low = needs training).
    double recorded_at = 0;    // Unix seconds, 0 if not recorded.
    std::string base_model{};  // The face model that ran while it was recorded ("" if not known).
    bool optional = false;     // See Step::optional.
    bool other_side = false;   // The take went left instead of right, or the other way round: it has to be redone.
    bool checking = false;     // The quality is not known yet: the worker looks at the take in a moment.
    bool judged = true;        // False: no model knows this expression, so there is no quality.
};
struct SetInfo {
    std::string name;
    bool is_default = false;
    size_t steps = 0;          // Recorded steps.
    uint64_t samples = 0;
    double created = 0, modified = 0;   // Unix seconds; modified = the newest take.
};
struct ModelInfo {
    std::string id, name;
    std::string kind;          // "adapted", "correction", "addon" or "personal"
    std::string set;           // The recording set it was trained from.
    double created = 0;
    std::vector<std::string> steps;
    uint64_t frames = 0;
    std::string base_model{};  // Correction: "builtin" (the face model it corrects).
    float error_before = 0, error_after = 0;   // Correction and adapted model: mean absolute error on its recording.
    float val_loss = 0;        // Add-on and personal model.
    std::vector<std::string> shapes{};   // Add-on and adapted model: the shapes it gives.
    bool active = false;       // In use now.
};
struct Status {
    bool available = false;    // False if there is no face source / pipeline.
    std::string set;           // The open recording set.
    std::string base_model;    // The face model that runs now.
    // The recording: idle, or one step (prep / relax / ramp / hold / release) of a queue of steps.
    enum class Phase { Idle, Prep, Relax, Ramp, Hold, Release };
    Phase phase = Phase::Idle;
    std::string step_id, step_label, instruction;
    float phase_left_s = 0;    // Seconds left in the current phase.
    float label = 0;           // The current label 0..1 (for a "follow the bar" animation).
    std::optional<Dot> dot;    // The dot to follow now, for a step with a path.
    size_t queue_pos = 0, queue_len = 0;   // Position in the queue of steps being recorded.
    bool frames_ok = true;     // False if no face camera frames arrived in the last second while recording.
    std::vector<StepStatus> steps;
    std::vector<SetInfo> sets;
    std::vector<ModelInfo> models;      // Newest first.
    // Training, for the open set: its newest correction and add-on model.
    bool correction_ready = false;   // A correction was trained from this set.
    bool correction_active = false;  // A correction is applied (remap profile), from any set.
    float correction_error = 0;      // The mean absolute error of this set's newest correction.
    std::string active_correction;   // The library id of the applied correction, "" if none or not from the library.
    std::string active_personal;     // The library id of the personal model that runs, "" if none.
    std::string active_addon;        // The library id of the add-on model that runs, "" if none.
    // "Adapt to my face", which trains in this process.
    bool adapt_available = false;
    std::string adapt_unavailable;   // Why not.
    bool adapt_running = false;
    float adapt_progress = 0;        // 0..1
    std::string adapt_text;
    std::string adapted_model;       // The newest adapted model of this set (library id), if any.
    std::string active_adapted;      // The library id of the adapted model that runs, "" if none.
    bool cnn_available = false;      // Python with torch was found.
    std::string cnn_unavailable;     // Why not.
    bool setup_available = false;    // PyTorch is missing, and install_pytorch() can install it.
    bool setup_running = false;
    std::string setup_text;          // The step it is at, or why it failed.
    bool cnn_running = false;
    float cnn_progress = 0;          // 0..1
    std::string cnn_text;            // "epoch 3/20, loss 0.012"
    std::string cnn_model;           // The newest add-on model of this set (library id), if any.
    std::string message;             // The last result or error, for a status line.
};
const char *to_string(Status::Phase p);
nlohmann::json to_json(const Status &s);

class IFaceFeatures;   // train/face_adapt.h

struct TrainerDeps {
    const ExpressionState *raw = nullptr;   // The raw values (the base model's outputs before remapping).
    std::string face_source = "face";       // The frame source of the face pipeline.
    std::filesystem::path data_dir;          // <data dir>; sets and models go to <data_dir>/training.
    std::filesystem::path script;            // train_face.py
    std::string no_models;                   // Why this build cannot run ONNX models, "" if it can: no training then.
    std::string python;                      // The Python with torch; "" = not configured.
    std::filesystem::path models_dir;        // Where a trained CNN is copied for the custom-model mode.
    bool speak = true;                       // Play audio cues for the phases on the headset (pw-play).
    // The face model that runs now, as "builtin:<file>" or "custom:<file>"; unset or "" = not known (then every take
    // counts as recorded with it). Called on the main loop.
    std::function<std::string()> base_model;
    // The file name of the add-on model that runs now, "" if none.
    std::function<std::string()> addon_model{};
    // The CPUs for the CNN training: the fast ones while the headset is off, and the ones that VR does not need while
    // it is worn. Empty = every CPU. `worn` is called on the main loop; unset = never worn.
    std::vector<int> cpus{}, cpus_worn{};
    std::function<bool()> worn{};
    // The face model for "Adapt to my face" and for the quality of the takes, made on the worker thread when it is needed
    // (load_face_features()), and its own last layer. Unset = neither: the quality is that of the model that runs.
    std::function<std::unique_ptr<IFaceFeatures>(std::string *error)> face_features{};
    std::filesystem::path face_head{};
    std::vector<int> cpus_adapt{};           // The CPUs of the worker thread; it has the lowest priority.
};

// The recorder and the trainers. Frames come in on the pipeline threads (offer_frames); the main loop calls tick()
// (about 10 Hz) for the step timing and for the CNN process; everything else is called from the main loop or the
// web UI and is thread safe.
class Trainer : public ISink {
public:
    explicit Trainer(TrainerDeps deps);
    ~Trainer() override;
    bool start() override { return true; }
    void stop() override;
    bool wants_frames() const override { return true; }
    void offer_frames(const std::string &source, const StereoFrame &frames) override;

    const Routine &routine() const { return routine_; }

    // Recording sets. Names: 1..48 characters of letters, digits, space, '-', '_' and '.', not starting with '.'.
    static constexpr const char *kDefaultSet = "default";
    static bool valid_set_name(const std::string &name);
    std::vector<std::string> sets() const;
    // Opens a set; "" = the set that was open last, else "default" (made if missing).
    bool open_set(const std::string &name, std::string *error = nullptr);
    // A new, empty set, which it opens. An empty name picks "set <date time>".
    bool create_set(const std::string &name, std::string *error = nullptr);
    // Copies the open set (its takes) to a new set; the open set stays open. An empty name picks "<set> <date time>".
    bool copy_set(const std::string &new_name, std::string *error = nullptr);
    bool rename_set(const std::string &new_name, std::string *error = nullptr);   // The open set; not "default".
    // Deletes a set and its takes (not "default"); its trained models stay in the library. If it was open, "default"
    // opens.
    bool delete_set(const std::string &name, std::string *error = nullptr);

    // Recording. Each recorded step replaces its earlier take only when it completes; stop() keeps the old take.
    bool record(const std::vector<std::string> &step_ids, std::string *error = nullptr);   // In this order.
    bool record_all(std::string *error = nullptr);
    bool record_missing(std::string *error = nullptr);   // The steps without a take.
    void stop_recording();
    // Leaves the step that records now (an earlier take of it is kept) and goes on with the next one.
    void skip_step();
    bool forget(const std::string &step_id);   // Deletes the take of one step.

    // Training from the open set; each run adds a model to the library. The correction trains synchronously (fast)
    // for the face model that runs now, and returns the new model's id and its remap::FaceCorrection JSON (with
    // "model" set to that id); the add-on model trains in a background process.
    struct Trained {
        std::string id;
        nlohmann::json correction;
    };
    std::optional<Trained> train_correction(std::string *error = nullptr);
    // Trains an adapted model (train/face_adapt.h) on a worker thread, which takes a minute or two the first time.
    bool adapt(std::string *error = nullptr);
    void cancel_adapt();
    std::string take_adapted();   // Once after it finished: the id of the new model.
    bool train_cnn(int epochs = 0, std::string *error = nullptr);
    void cancel_cnn();
    // Installs PyTorch into <data dir>/pytorch in the background (install_pytorch.sh next to the trainer script; about
    // 250 MB to download). Only for when there is no Python with torch.
    bool install_pytorch(std::string *error = nullptr);
    void cancel_pytorch();

    // The model library.
    std::vector<ModelInfo> models() const;   // Newest first.
    std::optional<ModelInfo> model(const std::string &id) const;
    // A library correction as remap::FaceCorrection JSON (enabled, "model" = id).
    std::optional<nlohmann::json> load_correction(const std::string &id, std::string *error = nullptr) const;
    // A library add-on or personal model copied into models_dir as <kind>-<id>.onnx (+ .json); returns that file name.
    // For an adapted model it is adapted-<id>.head.
    std::optional<std::string> install_model(const std::string &id, std::string *error = nullptr);
    bool rename_model(const std::string &id, const std::string &name, std::string *error = nullptr);
    bool delete_model(const std::string &id, std::string *error = nullptr);   // Not while it trains.
    // The open set's newest correction / add-on / personal model; "" if none.
    std::string latest_model(const std::string &kind) const;
    // Whether the correction / add-on in use was trained from the open set. A retrained one then replaces it.
    bool set_in_use(const std::string &kind) const;
    // Once after an add-on finished training while an add-on from the same set was in use: the id of the new one.
    std::string take_replacement_addon();

    void tick(uint64_t now_ns);
    Status status() const;
    // Called by the owner with what is in use now (for Status): whether a correction is applied and its library id
    // ("" if it is not from the library). The running personal model comes from TrainerDeps::base_model.
    void set_correction_active(bool on, const std::string &model_id = "");

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Routine routine_;
};

}
