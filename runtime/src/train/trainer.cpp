#include "train/trainer.h"

#include "core/clock.h"
#include "core/log.h"
#include "core/threading.h"
#include "model/face_shapes.h"
#include "model/image_ops.h"
#include "platform/process.h"
#include "state/expression_state.h"
#include "train/face_adapt.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <set>

namespace {
const babble::log::Logger LOG("train");
}

namespace babble::train {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr char kMagic1[8] = {'B', 'B', 'L', 'T', 'R', 'N', '0', '1'};   // Older takes, see trainer.h.
constexpr char kMagic[8] = {'B', 'B', 'L', 'T', 'R', 'N', '0', '2'};
constexpr int kScoreVersion = 1;   // Raise it when score_take() changes, so that every take is looked at again.
constexpr double kDotLagS = 0.3;   // How long the face is behind the dot or the wave.
static_assert(face::kShapes.size() == kShapeCount && kShapeCount + face::kExtraShapes.size() == kLabelCount);
constexpr uint64_t kFramesTimeoutNs = 1'000'000'000ull;

// TrainerDeps::base_model of the built-in face model ("builtin:<file>"); "" (not known) counts as built-in.
bool is_builtin(const std::string &base_model) {
    return base_model.empty() || base_model.rfind("builtin:", 0) == 0;
}

size_t shape_index(const std::string &name) {
    for (size_t i = 0; i < face::kShapes.size(); i++)
        if (name == face::kShapes[i])
            return i;
    for (size_t i = 0; i < face::kExtraShapes.size(); i++)
        if (name == face::kExtraShapes[i].name)
            return kShapeCount + i;
    return SIZE_MAX;
}

bool valid_id(const std::string &s) {
    return !s.empty() && s.size() <= 48 &&
           std::all_of(s.begin(), s.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; });
}

bool write_text(const fs::path &p, const std::string &text) {
    const fs::path tmp = p.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << text;
        if (!f)
            return false;
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
    return !ec;
}

json read_json(const fs::path &p) {
    std::ifstream f(p);
    if (!f)
        return nullptr;
    json j = json::parse(f, nullptr, false);
    return j.is_discarded() ? json() : j;
}

// The JSON object in a file, or an empty object if it is missing or not an object (so .value() is safe).
json read_object(const fs::path &p) {
    json j = read_json(p);
    return j.is_object() ? j : json::object();
}

json label_names() {
    json j = json::array();
    for (const char *s : face::kShapes)
        j.push_back(s);
    for (const auto &e : face::kExtraShapes)
        j.push_back(e.name);
    return j;
}

// {extra shape: its base shape}, for the trainer script.
json extra_bases() {
    json j = json::object();
    for (const auto &e : face::kExtraShapes)
        if (*e.base)
            j[e.name] = e.base;
    return j;
}

}

// ---- Routine -------------------------------------------------------------------------------------------------------

Routine default_routine() {
    Routine r;
    const auto step = [&](const char *id, const char *group, const char *label, const char *instruction,
                          std::map<std::string, float> targets, double hold = 2.0) {
        r.steps.push_back(Step{id, label, instruction, std::move(targets), hold, group});
    };
    // The one-sided steps are hard to do, and a correction does not need them (see train_correction()).
    const auto extra = [&](const char *id, const char *group, const char *label, const char *instruction,
                           std::map<std::string, float> targets) {
        step(id, group, label, instruction, std::move(targets));
        r.steps.back().optional = true;
    };
    step("neutral", "Neutral", "Neutral face", "Relax your face completely and keep it still", {}, 3.0);
    step("jaw_open", "Jaw", "Jaw open", "Open your jaw as wide as you can", {{"jawOpen", 1}});
    // The mouth is open in every tongue step. These show it without the tongue, or a model takes one for the other.
    step("jaw_wave", "Jaw", "Open and close", "Slowly open and close your mouth with the bar. Keep your tongue inside",
         {{"jawOpen", 1}}, 12.0);
    r.steps.back().path = "wave";
    // Talking shows the tongue behind the teeth for moments, which no held step does.
    step("talk", "Neutral", "Talk", "Count out loud from one to thirty, as you normally talk. Do not stick your tongue out",
         {}, 24.0);
    r.steps.back().path = "talk";
    step("jaw_left", "Jaw", "Jaw left", "Slide your jaw to the left", {{"jawLeft", 1}});
    step("jaw_right", "Jaw", "Jaw right", "Slide your jaw to the right", {{"jawRight", 1}});
    step("jaw_forward", "Jaw", "Jaw forward", "Push your jaw forward", {{"jawForward", 1}});
    step("mouth_close", "Jaw", "Closed mouth, jaw open", "Open your jaw halfway but keep your lips together",
         {{"jawOpen", 0.5f}, {"mouthClose", 0.5f}});
    step("smile", "Mouth", "Smile", "Smile wide with both corners", {{"mouthSmileLeft", 1}, {"mouthSmileRight", 1}});
    step("smile_open", "Mouth", "Open smile", "Smile wide with your mouth open. Keep your tongue inside",
         {{"mouthSmileLeft", 1}, {"mouthSmileRight", 1}, {"jawOpen", 0.4f}});
    extra("smile_left", "Mouth", "Smile left", "Smile with only the left corner of your mouth", {{"mouthSmileLeft", 1}});
    extra("smile_right", "Mouth", "Smile right", "Smile with only the right corner of your mouth",
          {{"mouthSmileRight", 1}});
    step("frown", "Mouth", "Frown", "Pull both mouth corners down", {{"mouthFrownLeft", 1}, {"mouthFrownRight", 1}});
    extra("frown_left", "Mouth", "Frown left", "Pull only the left mouth corner down", {{"mouthFrownLeft", 1}});
    extra("frown_right", "Mouth", "Frown right", "Pull only the right mouth corner down", {{"mouthFrownRight", 1}});
    step("dimple", "Mouth", "Dimple", "Press both mouth corners back into your cheeks",
         {{"mouthDimpleLeft", 1}, {"mouthDimpleRight", 1}});
    step("stretch", "Mouth", "Stretch", "Stretch your mouth corners sideways and down, like a grimace",
         {{"mouthStretchLeft", 1}, {"mouthStretchRight", 1}});
    step("mouth_left", "Mouth", "Mouth left", "Move your closed mouth to the left", {{"mouthLeft", 1}});
    step("mouth_right", "Mouth", "Mouth right", "Move your closed mouth to the right", {{"mouthRight", 1}});
    step("pucker", "Lips", "Pucker", "Pucker your lips like a kiss", {{"mouthPucker", 1}});
    step("funnel", "Lips", "Funnel", "Make an O shape with your lips, as in 'ooh'", {{"mouthFunnel", 1}});
    step("press", "Lips", "Press lips", "Press your lips together hard", {{"mouthPressLeft", 1}, {"mouthPressRight", 1}});
    step("roll_upper", "Lips", "Roll upper lip", "Roll your upper lip in over your teeth", {{"mouthRollUpper", 1}});
    step("roll_lower", "Lips", "Roll lower lip", "Roll your lower lip in over your teeth", {{"mouthRollLower", 1}});
    step("shrug_upper", "Lips", "Raise upper lip", "Push your upper lip up, like a pout", {{"mouthShrugUpper", 1}});
    step("shrug_lower", "Lips", "Raise lower lip", "Push your lower lip up and out, like a pout",
         {{"mouthShrugLower", 1}});
    step("upper_up", "Lips", "Upper lip up", "Raise your upper lip to show your top teeth",
         {{"mouthUpperUpLeft", 1}, {"mouthUpperUpRight", 1}});
    step("lower_down", "Lips", "Lower lip down", "Pull your lower lip down to show your bottom teeth",
         {{"mouthLowerDownLeft", 1}, {"mouthLowerDownRight", 1}});
    step("cheek_puff", "Cheeks", "Puff cheeks", "Puff out both cheeks with air", {{"cheekPuffLeft", 1}, {"cheekPuffRight", 1}});
    step("cheek_suck", "Cheeks", "Suck cheeks", "Suck your cheeks in", {{"cheekSuckLeft", 1}, {"cheekSuckRight", 1}});
    step("sneer", "Nose", "Sneer", "Wrinkle your nose, like a sneer", {{"noseSneerLeft", 1}, {"noseSneerRight", 1}});
    step("tongue_out", "Tongue", "Tongue out", "Stick your tongue straight out", {{"tongueOut", 1}, {"jawOpen", 0.3f}});
    step("tongue_up", "Tongue", "Tongue up", "Stick your tongue out and point it up",
         {{"tongueOut", 1}, {"tongueUp", 1}, {"jawOpen", 0.3f}});
    step("tongue_down", "Tongue", "Tongue down", "Stick your tongue out and point it down",
         {{"tongueOut", 1}, {"tongueDown", 1}, {"jawOpen", 0.3f}});
    step("tongue_left", "Tongue", "Tongue left", "Stick your tongue out and point it to the left",
         {{"tongueOut", 1}, {"tongueLeft", 1}, {"jawOpen", 0.3f}});
    step("tongue_right", "Tongue", "Tongue right", "Stick your tongue out and point it to the right",
         {{"tongueOut", 1}, {"tongueRight", 1}, {"jawOpen", 0.3f}});
    step("tongue_curl_up", "Tongue", "Tongue curl up", "Stick your tongue out and curl the tip up and back",
         {{"tongueOut", 1}, {"tongueCurlUp", 1}, {"jawOpen", 0.3f}});
    step("tongue_bend_down", "Tongue", "Tongue bend down", "Stick your tongue out and bend the tip down over your lip",
         {{"tongueOut", 1}, {"tongueBendDown", 1}, {"jawOpen", 0.3f}});
    step("tongue_flat", "Tongue", "Tongue flat", "Stick your tongue out and make it wide and flat",
         {{"tongueOut", 1}, {"tongueFlat", 1}, {"jawOpen", 0.3f}});
    step("tongue_squish", "Tongue", "Tongue narrow", "Stick your tongue out and make it narrow and pointed",
         {{"tongueOut", 1}, {"tongueSquish", 1}, {"jawOpen", 0.3f}});
    step("tongue_roll", "Tongue", "Tongue roll", "Roll the sides of your tongue up into a tube, or skip it",
         {{"tongueOut", 1}, {"tongueRoll", 1}, {"jawOpen", 0.3f}});
    step("tongue_twist_left", "Tongue", "Tongue twist left", "Turn the top of your tongue to the left, or skip it",
         {{"tongueOut", 1}, {"tongueTwistLeft", 1}, {"jawOpen", 0.3f}});
    step("tongue_twist_right", "Tongue", "Tongue twist right", "Turn the top of your tongue to the right, or skip it",
         {{"tongueOut", 1}, {"tongueTwistRight", 1}, {"jawOpen", 0.3f}});
    // The dot covers every direction and all mixes of them, which the fixed steps do not.
    step("tongue_follow", "Tongue", "Follow the dot", "Stick your tongue out and follow the dot with its tip",
         {{"tongueOut", 1}, {"tongueUp", 1}, {"tongueDown", 1}, {"tongueLeft", 1}, {"tongueRight", 1}, {"jawOpen", 0.3f}},
         24.0);
    r.steps.back().path = "dot";
    extra("tongue_follow_wide", "Tongue", "Follow the dot, jaw open", "Open your jaw wide and follow the dot with your tongue tip",
          {{"tongueOut", 1}, {"tongueUp", 1}, {"tongueDown", 1}, {"tongueLeft", 1}, {"tongueRight", 1}, {"jawOpen", 0.8f}});
    r.steps.back().path = "dot_wide";
    r.steps.back().hold_s = 24.0;
    // Shapes that the built-in model does not have, for an add-on model. A split shape also is half of its base shape.
    const char *more = "More shapes";
    extra("funnel_upper", more, "Funnel upper lip", "Curl only your upper lip out, like a trumpet",
          {{"lipFunnelUpper", 1}, {"lipFunnelLower", 0}, {"mouthFunnel", 0.5f}});
    extra("funnel_lower", more, "Funnel lower lip", "Curl only your lower lip out, like a trumpet",
          {{"lipFunnelLower", 1}, {"lipFunnelUpper", 0}, {"mouthFunnel", 0.5f}});
    extra("pucker_upper", more, "Pucker upper lip", "Push only your upper lip forward, like half a kiss",
          {{"lipPuckerUpper", 1}, {"lipPuckerLower", 0}, {"mouthPucker", 0.5f}});
    extra("pucker_lower", more, "Pucker lower lip", "Push only your lower lip forward, like half a kiss",
          {{"lipPuckerLower", 1}, {"lipPuckerUpper", 0}, {"mouthPucker", 0.5f}});
    extra("mouth_upper_left", more, "Upper lip left", "Move only your upper lip to the left",
          {{"mouthUpperLeft", 1}, {"mouthLowerLeft", 0}, {"mouthLeft", 0.5f}});
    extra("mouth_upper_right", more, "Upper lip right", "Move only your upper lip to the right",
          {{"mouthUpperRight", 1}, {"mouthLowerRight", 0}, {"mouthRight", 0.5f}});
    extra("mouth_lower_left", more, "Lower lip left", "Move only your lower lip to the left",
          {{"mouthLowerLeft", 1}, {"mouthUpperLeft", 0}, {"mouthLeft", 0.5f}});
    extra("mouth_lower_right", more, "Lower lip right", "Move only your lower lip to the right",
          {{"mouthLowerRight", 1}, {"mouthUpperRight", 0}, {"mouthRight", 0.5f}});
    extra("corner_slant", more, "Corners up", "Pull your mouth corners sharply up, not out, like a smirk",
          {{"mouthCornerSlantLeft", 1}, {"mouthCornerSlantRight", 1}});
    extra("tightener", more, "Tight lips", "Make your lips narrow and tight, without pressing them together",
          {{"mouthTightenerLeft", 1}, {"mouthTightenerRight", 1}});
    extra("corner_suck", more, "Suck in corners", "Suck both corners of your mouth in between your teeth",
          {{"lipSuckCornerLeft", 1}, {"lipSuckCornerRight", 1}});
    extra("jaw_backward", more, "Jaw back", "Pull your jaw back", {{"jawBackward", 1}});
    extra("jaw_clench", more, "Clench teeth", "Bite your teeth together hard", {{"jawClench", 1}});
    extra("nose_flare", more, "Flare nostrils", "Make your nostrils wide", {{"nasalDilationLeft", 1}, {"nasalDilationRight", 1}});
    return r;
}

json to_json(const Routine &r) {
    json steps = json::array();
    for (const auto &s : r.steps) {
        steps.push_back({{"id", s.id},
                         {"label", s.label},
                         {"instruction", s.instruction},
                         {"targets", s.targets},
                         {"hold_s", s.hold_s},
                         {"group", s.group},
                         {"optional", s.optional}});
        if (!s.path.empty())
            steps.back()["path"] = s.path;
    }
    return {{"name", r.name}, {"prep_s", r.prep_s}, {"relax_s", r.relax_s}, {"ramp_s", r.ramp_s},
            {"release_s", r.release_s}, {"steps", steps}};
}

std::optional<Routine> routine_from_json(const json &j, std::string *error) {
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        return std::optional<Routine>();
    };
    if (!j.is_object() || !j.contains("steps") || !j["steps"].is_array())
        return fail("routine: expected {\"steps\": [...]}");
    Routine r;
    try {
        r.name = j.value("name", r.name);
        r.prep_s = j.value("prep_s", r.prep_s);
        r.relax_s = j.value("relax_s", r.relax_s);
        r.ramp_s = j.value("ramp_s", r.ramp_s);
        r.release_s = j.value("release_s", r.release_s);
        std::set<std::string> ids;
        for (const auto &s : j["steps"]) {
            Step st;
            st.id = s.at("id").get<std::string>();
            st.label = s.value("label", st.id);
            st.instruction = s.value("instruction", st.label);
            st.hold_s = s.value("hold_s", 2.0);
            st.group = s.value("group", "Other");
            st.optional = s.value("optional", false);
            st.path = s.value("path", "");
            if (!st.path.empty() && st.path != "dot" && st.path != "dot_wide" && st.path != "wave" &&
                st.path != "talk")
                return fail("routine step " + st.id + ": unknown path " + st.path);
            const json targets = s.value("targets", json::object());   // Named: items() would dangle on a temporary.
            for (const auto &[k, v] : targets.items()) {
                if (shape_index(k) == SIZE_MAX)
                    return fail("routine step " + st.id + ": unknown shape " + k);
                st.targets[k] = v.get<float>();
            }
            if (!valid_id(st.id) || !ids.insert(st.id).second)
                return fail("routine: bad or duplicate step id " + st.id);
            r.steps.push_back(std::move(st));
        }
    } catch (const json::exception &e) {
        return fail(std::string("routine: ") + e.what());
    }
    for (double v : {r.prep_s, r.relax_s, r.ramp_s, r.release_s})
        if (!(v >= 0 && v <= 30))
            return fail("routine: phase times must be in 0..30 s");
    return r;
}

std::optional<float> step_label(const Routine &r, const Step &s, double t) {
    if (t < 0)
        return std::nullopt;
    if (t < r.relax_s)
        return 0.0f;
    t -= r.relax_s;
    if (t < r.ramp_s)
        return r.ramp_s > 0 ? float(t / r.ramp_s) : 1.0f;
    t -= r.ramp_s;
    if (t < s.hold_s) {
        if (s.path != "wave")
            return 1.0f;
        // Down to 0 and back up about every 4 seconds, at an even speed: a half-open mouth is as important as the ends.
        const double x = std::max(1.0, std::round(s.hold_s / 4)) * t / s.hold_s;
        return float(std::fabs(2 * (x - std::floor(x)) - 1));
    }
    t -= s.hold_s;
    if (t < r.release_s)
        return r.release_s > 0 ? float(1.0 - t / r.release_s) : 0.0f;
    return std::nullopt;
}

std::optional<Dot> dot_at(const Routine &r, const Step &s, double t) {
    if (s.path != "dot" && s.path != "dot_wide")
        return std::nullopt;
    const double h = t - r.relax_s - r.ramp_s;
    if (h <= 0 || h >= s.hold_s)
        return Dot{};
    // A Lissajous curve: it starts and ends at the centre, and crosses the circle in every direction.
    const double w = 2 * M_PI * h / s.hold_s;
    double x = std::sin(3 * w), y = std::sin(2 * w);
    if (s.path == "dot_wide")
        std::swap(x, y);
    const double len = std::max(1.0, std::hypot(x, y));
    return Dot{float(x / len), float(y / len)};
}

void step_values(const Routine &r, const Step &s, double t, float *out) {
    std::fill_n(out, kLabelCount, 0.0f);
    const float label = step_label(r, s, s.path == "wave" ? std::max(0.0, t - kDotLagS) : t).value_or(0.0f);
    const auto dot = dot_at(r, s, t - kDotLagS);
    for (const auto &[shape, v] : s.targets) {
        const size_t i = shape_index(shape);
        if (i >= kLabelCount)
            continue;
        float k = 1;
        if (dot && shape == "tongueLeft")
            k = std::max(0.0f, -dot->x);
        else if (dot && shape == "tongueRight")
            k = std::max(0.0f, dot->x);
        else if (dot && shape == "tongueUp")
            k = std::max(0.0f, dot->y);
        else if (dot && shape == "tongueDown")
            k = std::max(0.0f, -dot->y);
        out[i] = label * v * k;
    }
    for (size_t e = 0; e < face::kExtraShapes.size(); e++)
        if (const auto &x = face::kExtraShapes[e]; *x.base && !s.targets.count(x.name))
            out[kShapeCount + e] = out[shape_index(x.base)];
}

const char *to_string(Status::Phase p) {
    switch (p) {
    case Status::Phase::Prep: return "prep";
    case Status::Phase::Relax: return "relax";
    case Status::Phase::Ramp: return "ramp";
    case Status::Phase::Hold: return "hold";
    case Status::Phase::Release: return "release";
    default: return "idle";
    }
}

json to_json(const Status &s) {
    json steps = json::array();
    for (const auto &st : s.steps)
        steps.push_back({{"id", st.id}, {"label", st.label}, {"group", st.group}, {"recorded", st.recorded},
                         {"samples", st.samples}, {"quality", st.quality}, {"recorded_at", st.recorded_at},
                         {"base_model", st.base_model}, {"optional", st.optional}, {"other_side", st.other_side},
                         {"checking", st.checking}, {"judged", st.judged}});
    json sets = json::array();
    for (const auto &si : s.sets)
        sets.push_back({{"name", si.name}, {"default", si.is_default}, {"steps", si.steps}, {"samples", si.samples},
                        {"created", si.created}, {"modified", si.modified}});
    json models = json::array();
    for (const auto &m : s.models) {
        json j = {{"id", m.id},           {"name", m.name},     {"kind", m.kind},     {"set", m.set},
                  {"created", m.created}, {"steps", m.steps},   {"frames", m.frames}, {"active", m.active}};
        if (m.kind == "correction" || m.kind == "adapted") {
            j["error_before"] = m.error_before;
            j["error_after"] = m.error_after;
        }
        if (m.kind == "correction") {
            j["base_model"] = m.base_model;
        } else {
            j["val_loss"] = m.val_loss;
            j["shapes"] = m.shapes;
        }
        models.push_back(std::move(j));
    }
    return {{"available", s.available},
            {"set", s.set},
            {"base_model", s.base_model},
            {"phase", to_string(s.phase)},
            {"step_id", s.step_id},
            {"step_label", s.step_label},
            {"instruction", s.instruction},
            {"phase_left_s", s.phase_left_s},
            {"label", s.label},
            {"dot", s.dot ? json{{"x", s.dot->x}, {"y", s.dot->y}} : json()},
            {"queue_pos", s.queue_pos},
            {"queue_len", s.queue_len},
            {"frames_ok", s.frames_ok},
            {"steps", steps},
            {"sets", sets},
            {"models", models},
            {"correction_ready", s.correction_ready},
            {"correction_active", s.correction_active},
            {"correction_error", s.correction_error},
            {"active_correction", s.active_correction},
            {"active_personal", s.active_personal},
            {"active_addon", s.active_addon},
            {"adapt_available", s.adapt_available},
            {"adapt_unavailable", s.adapt_unavailable},
            {"adapt_running", s.adapt_running},
            {"adapt_progress", s.adapt_progress},
            {"adapt_text", s.adapt_text},
            {"adapted_model", s.adapted_model},
            {"active_adapted", s.active_adapted},
            {"cnn_available", s.cnn_available},
            {"cnn_unavailable", s.cnn_unavailable},
            {"setup_available", s.setup_available},
            {"setup_running", s.setup_running},
            {"setup_text", s.setup_text},
            {"cnn_running", s.cnn_running},
            {"cnn_progress", s.cnn_progress},
            {"cnn_text", s.cnn_text},
            {"cnn_model", s.cnn_model},
            {"message", s.message}};
}

// ---- Trainer -------------------------------------------------------------------------------------------------------

struct Trainer::Impl {
    TrainerDeps deps;
    Routine *routine = nullptr;
    mutable std::mutex mu;

    fs::path set_dir;
    std::string set;
    std::map<std::string, StepStatus> steps;   // By id, the recorded takes of the open set.
    std::vector<SetInfo> sets_cache;           // Refreshed when sets or takes change.
    std::vector<ModelInfo> models_cache;       // Newest first; refreshed when the library changes.
    std::string base_now;                      // The face model that runs now (TrainerDeps::base_model).

    // The recording.
    std::vector<std::string> queue;
    size_t queue_pos = 0;
    const Step *step = nullptr;
    uint64_t step_start_ns = 0;     // The start of the prep of the current step.
    FILE *file = nullptr;           // The .tmp file of the current take.
    fs::path file_path;
    uint32_t samples = 0;
    uint64_t last_frame_ns = 0;
    std::string take_base;          // The face model while the queue records.
    Status::Phase spoken = Status::Phase::Idle;
    // The base model's output for each shape: the index in the raw state, found once per take.
    std::vector<int> base_index;
    std::vector<Signal> raw_values;
    std::vector<uint8_t> image;
    // Per target shape of the take: sums for the correlation of the base output with the label.
    struct Corr {
        size_t shape;
        double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    };
    std::vector<Corr> corr;
    // The same for left minus right of each pair that the take moves to one side; `shape` is the left one.
    std::vector<Corr> sides;

    // Training.
    bool correction_on = false;
    std::string correction_model;   // The library id of the applied correction.
    std::unique_ptr<Process> cnn;
    std::string cnn_id;             // The library id the running personal model will get.
    std::string cnn_set;
    std::string replacement_addon;  // See take_replacement_addon().
    std::vector<std::string> cnn_steps;
    uint64_t cnn_frames = 0;
    float cnn_val_loss = 0;
    std::vector<std::string> cnn_shapes;   // What the trainer kept.
    std::string addon_now;          // TrainerDeps::addon_model.
    std::string cnn_out_buf;
    std::optional<bool> cnn_worn;   // The headset state that the trainer's CPUs are set for.
    // The trainer would inherit the CPUs of the main loop, which are the slowest ones.
    void place_cnn(bool worn) {
        if (!cnn || cnn_worn == worn)
            return;
        cnn_worn = worn;
        if (!set_process_cpus(cnn->pid(), worn ? deps.cpus_worn : deps.cpus))
            LOG.warn("training: cannot choose the CPUs of the trainer: %s", strerror(errno));
    }
    float cnn_progress = 0;
    std::string cnn_text;
    std::unique_ptr<Process> setup;   // install_pytorch.sh
    std::string setup_out, setup_text;
    std::string message;

    fs::path pytorch_dir() const { return deps.data_dir / "pytorch"; }
    fs::path setup_script() const { return deps.script.parent_path() / "install_pytorch.sh"; }
    // The Python with torch: the one from install_pytorch(), else the configured one; "" if neither has it.
    std::string python() const {
        const fs::path p = pytorch_dir() / "venv/bin/python";
        if (fs::exists(pytorch_dir() / "ok") && fs::exists(p))
            return p.string();
        return configured_python_works ? deps.python : std::string();
    }
    // The configured Python can exist without a usable torch: a venv on the Python of the OS loses its packages when an
    // OS update brings a new Python version. This only looks for torch, because an import takes seconds.
    bool configured_python_works = false;
    void check_configured_python() {
        if (deps.python.empty() || !fs::exists(deps.python))
            return;
        std::string out, err;
        configured_python_works =
            Process::run({deps.python, "-c",
                          "import importlib.util, sys; sys.exit(importlib.util.find_spec('torch') is None)"},
                         &out, &err, 5000) == 0;
        if (!configured_python_works)
            LOG.warn("training: %s has no PyTorch; not using it", deps.python.c_str());
    }
    // The last line that the CNN trainer wrote to stderr, which names the error of a crash.
    std::string last_trainer_error() const {
        std::ifstream f(library_dir() / cnn_id / "train.log");
        std::string line, last;
        while (std::getline(f, line))
            if (line.find_first_not_of(" \t\r") != std::string::npos)
                last = line;
        return last.substr(0, 200);
    }

    fs::path training_dir() const { return deps.data_dir / "training"; }
    fs::path sets_dir() const { return training_dir() / "sets"; }
    fs::path library_dir() const { return training_dir() / "models"; }

    // Audio cues on the headset (it has no text-to-speech voice): short tones played with pw-play, which returns
    // at once while the sound plays. The text of each step shows on the Train page.
    std::unique_ptr<Process> sound;
    void cue(const char *name) {
        static const bool have = Process::find_in_path("pw-play").has_value();
        if (!have || !deps.speak)
            return;
        const fs::path wav = training_dir() / "sounds" / (std::string(name) + ".wav");
        if (!fs::exists(wav))
            return;
        sound = std::make_unique<Process>();   // Replacing the last one stops a sound that still plays.
        if (!sound->spawn({"pw-play", wav.string()}, Process::Options{}))
            sound.reset();
    }
    // Writes the cue sounds once: 16-bit mono WAV files of sine tones with soft edges.
    void write_sounds() const {
        const fs::path dir = training_dir() / "sounds";
        std::error_code ec;
        fs::create_directories(dir, ec);
        const auto tones = [&](const char *name, std::vector<std::pair<double, double>> parts) {   // (Hz, s), 0 Hz = pause
            const fs::path p = dir / (std::string(name) + ".wav");
            if (fs::exists(p))
                return;
            const int rate = 22050;
            std::vector<int16_t> pcm;
            for (const auto &[hz, secs] : parts) {
                const size_t n = size_t(secs * rate);
                for (size_t i = 0; i < n; i++) {
                    const double edge = std::min({1.0, double(i) / 300.0, double(n - i) / 300.0});
                    pcm.push_back(hz > 0 ? int16_t(9000 * edge * std::sin(2 * M_PI * hz * double(i) / rate)) : 0);
                }
            }
            const uint32_t data = uint32_t(pcm.size() * 2);
            std::ofstream f(p, std::ios::binary);
            const auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); };
            const auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char *>(&v), 2); };
            f.write("RIFF", 4);
            u32(36 + data);
            f.write("WAVEfmt ", 8);
            u32(16);
            u16(1);
            u16(1);
            u32(rate);
            u32(rate * 2);
            u16(2);
            u16(16);
            f.write("data", 4);
            u32(data);
            f.write(reinterpret_cast<const char *>(pcm.data()), data);
        };
        tones("prep", {{523, 0.09}, {0, 0.06}, {523, 0.09}});
        tones("now", {{988, 0.16}});
        tones("relax", {{659, 0.14}});
        tones("done", {{523, 0.1}, {659, 0.1}, {784, 0.18}});
    }

    // ---- Sets ----

    std::vector<std::string> set_names() const {
        std::vector<std::string> out;
        std::error_code ec;
        for (fs::directory_iterator it(sets_dir(), ec), end; !ec && it != end; it.increment(ec))
            if (it->is_directory(ec) && fs::exists(it->path() / "session.json"))
                out.push_back(it->path().filename().string());
        std::sort(out.begin(), out.end(), [](const std::string &x, const std::string &y) {
            if ((x == kDefault) != (y == kDefault))
                return x == kDefault;   // "default" first.
            return x < y;
        });
        return out;
    }
    static constexpr const char *kDefault = Trainer::kDefaultSet;

    bool write_set(const fs::path &dir, const std::string &name, const Routine &r) const {
        std::error_code ec;
        fs::create_directories(dir, ec);
        const json session = {{"name", name},
                              {"extra_base", extra_bases()},
                              {"created", double(time(nullptr))},
                              {"routine", to_json(r)},
                              {"shapes", label_names()},
                              {"image", {{"width", kImageSize}, {"height", kImageSize}}}};
        return !ec && write_text(dir / "session.json", session.dump(2));
    }

    void remember_set() const { write_text(training_dir() / "state.json", json{{"set", set}}.dump(2)); }

    void refresh_sets() {
        sets_cache.clear();
        for (const auto &name : set_names()) {
            SetInfo si{name, name == kDefault};
            const fs::path dir = sets_dir() / name;
            si.created = read_object(dir / "session.json").value("created", 0.0);
            std::error_code ec;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const std::string f = it->path().filename().string();
                if (f.rfind("step_", 0) != 0 || it->path().extension() != ".json")
                    continue;
                const json j = read_json(it->path());
                if (!j.is_object() || !fs::exists(dir / (f.substr(0, f.size() - 5) + ".bin")))
                    continue;
                si.steps++;
                si.samples += j.value("samples", 0u);
                si.modified = std::max(si.modified, j.value("recorded_at", 0.0));
            }
            sets_cache.push_back(std::move(si));
        }
    }

    void refresh_steps() {
        steps.clear();
        for (const auto &s : routine->steps) {
            StepStatus st{s.id, s.label, s.group};
            st.optional = s.optional;
            const json j = read_json(set_dir / ("step_" + s.id + ".json"));
            if (j.is_object() && fs::exists(set_dir / ("step_" + s.id + ".bin"))) {
                st.recorded = true;
                st.samples = j.value("samples", 0u);
                st.quality = j.value("quality", 0.0f);
                st.other_side = j.value("other_side", false);
                st.recorded_at = j.value("recorded_at", 0.0);
                st.base_model = j.value("base_model", "");
                st.judged = j.value("judged", true);
                st.checking = worker_works() && j.value("scored", 0) < kScoreVersion &&
                              !unreadable.count({(set_dir / s.id).string(), st.recorded_at});
            }
            steps[s.id] = st;
        }
    }

    bool open(const std::string &name, std::string *error) {
        const fs::path dir = sets_dir() / name;
        const json j = read_json(dir / "session.json");
        if (!Trainer::valid_set_name(name) || !j.is_object()) {
            if (error)
                *error = "no recording set " + name;
            return false;
        }
        // The set keeps its routine. A set of an older runtime gets the steps that the default routine has now; the
        // takes hold their own labels, so they stay valid. The trainer script reads the routine from the file.
        *routine = default_routine();
        if (j.contains("routine"))
            if (auto r = routine_from_json(j["routine"])) {
                if (r->name == routine->name) {
                    Routine merged = *routine;
                    for (auto &s : r->steps)
                        if (std::none_of(merged.steps.begin(), merged.steps.end(), [&](const Step &d) { return d.id == s.id; }))
                            merged.steps.push_back(std::move(s));
                    r->steps = std::move(merged.steps);
                }
                *routine = std::move(*r);
            }
        json updated = j;
        updated["routine"] = to_json(*routine);
        updated["shapes"] = label_names();
        updated["extra_base"] = extra_bases();
        updated["image"] = {{"width", kImageSize}, {"height", kImageSize}};
        if (updated != j) {
            if (!write_text(dir / "session.json", updated.dump(2)))
                LOG.warn("training: cannot update the routine of the set %s", name.c_str());
        }
        set_dir = dir;
        set = name;
        refresh_steps();
        refresh_sets();
        remember_set();
        wake.notify_all();
        return true;
    }

    // ---- The worker: the quality of the takes, and "Adapt to my face" ----

    std::thread worker;
    std::condition_variable_any wake;
    std::atomic<bool> stopping{false}, adapt_cancel{false};
    bool adapt_running = false;
    float adapt_progress = 0;
    std::string adapt_text, adapt_set, adapted_new;
    std::string model_failed;   // Why the face model cannot run; the worker does nothing then.
    std::set<std::pair<std::string, double>> unreadable;   // Takes that the worker cannot read: path without "step_", time.

    bool worker_works() const { return worker.joinable() && model_failed.empty(); }
    std::string next_unscored() const {
        for (const auto &s : routine->steps)
            if (const auto it = steps.find(s.id); it != steps.end() && it->second.checking)
                return s.id;
        return "";
    }

    void work() {
        std::unique_ptr<IFaceFeatures> model;
        std::optional<face::FaceHead> head;
        std::unique_lock lock(mu);
        while (!stopping) {
            const std::string id = next_unscored();
            if (model_failed.empty() && !adapt_running && id.empty()) {
                model.reset();   // It needs about 50 MB.
                wake.wait(lock);
                continue;
            }
            if (!model_failed.empty()) {
                wake.wait(lock);
                continue;
            }
            if (!model) {
                lock.unlock();
                std::string err;
                if (!head)
                    head = face::FaceHead::load(deps.face_head, &err);
                if (head)
                    model = deps.face_features(&err);
                if (model && model->size() != head->features) {
                    err = "the last layer does not fit the face model";
                    model.reset();
                }
                lock.lock();
                if (!model) {
                    model_failed = err.empty() ? "the face model does not load" : err;
                    LOG.error("training: %s", model_failed.c_str());
                    if (std::exchange(adapt_running, false))
                        message = "Adapt to my face: " + model_failed;
                    refresh_steps();
                }
                continue;
            }
            if (adapt_running)
                run_adapt(lock, *model, *head);
            else
                run_score(lock, *model, *head, id);
        }
    }

    // Looks at one take of the open set. `lock` is open while the model runs.
    void run_score(std::unique_lock<std::mutex> &lock, IFaceFeatures &model, const face::FaceHead &head, const std::string &id) {
        const fs::path dir = set_dir;
        const StepStatus before = steps[id];
        const Step s = *std::find_if(routine->steps.begin(), routine->steps.end(), [&](const Step &x) { return x.id == id; });
        lock.unlock();
        TakeData take;
        const bool ok = read_take(dir / ("step_" + id + ".bin"), model, [&] { return !stopping && !adapt_waiting(); }, &take);
        const TakeScore sc = ok ? score_take(s, take, head, is_builtin(before.base_model)) : TakeScore{};
        lock.lock();
        if (!ok) {
            // It can have been replaced or moved meanwhile; then the next round finds the new one.
            if (!stopping && !adapt_running && dir == set_dir && steps[id].recorded_at == before.recorded_at) {
                LOG.warn("training: cannot check the take %s", id.c_str());
                unreadable.insert({(dir / id).string(), before.recorded_at});
                refresh_steps();
            }
            return;
        }
        const fs::path meta = dir / ("step_" + id + ".json");
        json j = read_json(meta);
        if (!j.is_object() || j.value("recorded_at", 0.0) != before.recorded_at) {
            refresh_steps();
            return;
        }
        j["scored"] = kScoreVersion;
        j["quality"] = sc.quality;
        j["judged"] = sc.judged;
        j["other_side"] = sc.other_side;
        if (!write_text(meta, j.dump(2)))
            unreadable.insert({(dir / id).string(), before.recorded_at});
        LOG.info("training: checked %s: %s%s", id.c_str(),
                 sc.judged ? ("quality " + std::to_string(int(std::lround(sc.quality * 100))) + "%").c_str() : "no model knows it",
                 sc.other_side ? ", on the other side" : "");
        if (sc.other_side && !before.other_side)
            message = s.label + wrong_side_text;
        refresh_steps();
    }
    static constexpr const char *wrong_side_text = " was done to the other side; redo it (L in the picture is your own left)";
    std::atomic<bool> adapt_asked{false};
    bool adapt_waiting() const { return adapt_asked; }   // The check of a take makes room for it.

    void run_adapt(std::unique_lock<std::mutex> &lock, IFaceFeatures &model, const face::FaceHead &head) {
        adapt_asked = false;
        const fs::path dir = set_dir;
        const std::string from = set;
        std::vector<Step> todo;
        for (const auto &s : routine->steps)
            if (const auto it = steps.find(s.id); it != steps.end() && it->second.recorded)
                todo.push_back(s);
        std::map<std::string, StepStatus> info = steps;
        lock.unlock();
        const auto go_on = [&] { return !stopping && !adapt_cancel; };
        const auto report = [&](float p, std::string text) {
            std::lock_guard l(mu);
            adapt_progress = p;
            adapt_text = std::move(text);
        };
        AdaptData data;
        data.features = model.size();
        data.shapes = label_names();
        std::vector<std::string> used, wrong;
        std::string err;
        for (size_t i = 0; i < todo.size() && go_on(); i++) {
            report(0.6f * float(i) / float(todo.size()), "Looking at your recordings");
            TakeData take;
            if (!read_take(dir / ("step_" + todo[i].id + ".bin"), model, go_on, &take)) {
                LOG.warn("training: the take %s is left out", todo[i].id.c_str());
                continue;
            }
            // A take to the wrong side would teach the wrong thing.
            if (score_take(todo[i], take, head, is_builtin(info[todo[i].id].base_model)).other_side) {
                wrong.push_back(todo[i].label);
                continue;
            }
            data.x.insert(data.x.end(), take.x.begin(), take.x.end());
            data.y.insert(data.y.end(), take.y.begin(), take.y.end());
            data.tongue_only.insert(data.tongue_only.end(), take.size, todo[i].path == "talk");
            used.push_back(todo[i].id);
        }
        std::optional<face::FaceHead> result;
        if (go_on()) {
            report(0.6f, "Learning your face");
            result = adapt_head(head, data, [&](float p) {
                report(0.6f + 0.4f * p, "Learning your face");
                return go_on();
            });
            if (!result)
                err = "record at least one expression step first";
        }
        const float before = result ? head_error(head, data) : 0, after = result ? head_error(*result, data) : 0;
        lock.lock();
        adapt_running = false;
        adapt_text.clear();
        if (!go_on()) {
            message = "Adapting to your face was cancelled";
            return;
        }
        if (result) {
            ModelInfo m{new_model_id("f"), unique_model_name(default_model_name(from, "adapted")), "adapted", from,
                        double(time(nullptr)), used, data.size()};
            m.error_before = before;
            m.error_after = after;
            m.shapes = result->outputs;
            std::error_code ec;
            fs::create_directories(library_dir() / m.id, ec);
            if (ec || !result->save(library_dir() / m.id / "adapted.head") || !save_model(m)) {
                fs::remove_all(library_dir() / m.id, ec);
                err = "cannot save the model to " + library_dir().string();
            } else {
                refresh_library();
                adapted_new = m.id;
                message = "Adapted to your face from " + std::to_string(used.size()) + (used.size() == 1 ? " step" : " steps");
                if (!wrong.empty()) {
                    message += "; left out, as they went to the other side: ";
                    for (size_t i = 0; i < wrong.size(); i++)
                        message += (i ? ", " : "") + wrong[i];
                }
                LOG.info("training: adapted model %s from set %s, %zu frames, mean error %.3f -> %.3f", m.id.c_str(),
                         from.c_str(), data.size(), before, after);
            }
        }
        if (!err.empty()) {
            message = "Adapt to my face: " + err;
            LOG.error("training: %s", message.c_str());
        }
    }

    // ---- The model library ----

    std::string new_model_id(const char *prefix) const {
        const time_t t = time(nullptr);
        struct tm tm {};
        localtime_r(&t, &tm);
        char buf[64];
        strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &tm);
        std::string id = std::string(prefix) + "-" + buf;
        for (int n = 2; fs::exists(library_dir() / id); n++)
            id = std::string(prefix) + "-" + buf + "-" + std::to_string(n);
        return id;
    }

    static std::string default_model_name(const std::string &set_name, const std::string &kind) {
        const time_t t = time(nullptr);
        struct tm tm {};
        localtime_r(&t, &tm);
        char buf[32];
        strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tm);
        return set_name + " " + (kind == "addon" ? "add-on" : kind == "personal" ? "personal model" : kind) + " " + buf;
    }

    static ModelInfo model_from_json(const json &j) {
        ModelInfo m;
        m.id = j.value("id", "");
        m.name = j.value("name", m.id);
        m.kind = j.value("kind", "");
        m.set = j.value("set", "");
        m.created = j.value("created", 0.0);
        m.steps = j.value("steps", std::vector<std::string>{});
        m.frames = j.value("frames", uint64_t(0));
        m.base_model = j.value("base_model", "");
        m.error_before = j.value("error_before", 0.0f);
        m.error_after = j.value("error_after", 0.0f);
        m.val_loss = j.value("val_loss", 0.0f);
        m.shapes = j.value("shapes", std::vector<std::string>{});
        return m;
    }
    static json model_to_json(const ModelInfo &m) {
        json j = {{"id", m.id}, {"name", m.name}, {"kind", m.kind}, {"set", m.set},
                  {"created", m.created}, {"steps", m.steps}, {"frames", m.frames}};
        if (m.kind == "correction" || m.kind == "adapted") {
            j["error_before"] = m.error_before;
            j["error_after"] = m.error_after;
        }
        if (m.kind == "correction") {
            j["base_model"] = m.base_model;
        } else {
            j["val_loss"] = m.val_loss;
            j["shapes"] = m.shapes;
        }
        return j;
    }
    // The name, with " (2)", " (3)"... if a model of the library has it (two runs in the same minute).
    std::string unique_model_name(const std::string &name) const {
        const auto taken = [&](const std::string &n) {
            return std::any_of(models_cache.begin(), models_cache.end(), [&](const ModelInfo &m) { return m.name == n; });
        };
        std::string out = name;
        for (int n = 2; taken(out); n++)
            out = name + " (" + std::to_string(n) + ")";
        return out;
    }
    bool save_model(const ModelInfo &m) const { return write_text(library_dir() / m.id / "model.json", model_to_json(m).dump(2)); }

    void refresh_library() {
        models_cache.clear();
        std::error_code ec;
        for (fs::directory_iterator it(library_dir(), ec), end; !ec && it != end; it.increment(ec)) {
            const json j = read_json(it->path() / "model.json");
            if (!j.is_object())
                continue;
            ModelInfo m = model_from_json(j);
            m.id = it->path().filename().string();   // The folder is the truth.
            if (m.kind == "correction" ? fs::exists(it->path() / "correction.json")
                : m.kind == "adapted"  ? fs::exists(it->path() / "adapted.head")
                                       : (m.kind == "personal" || m.kind == "addon") && fs::exists(it->path() / "personal.onnx"))
                models_cache.push_back(std::move(m));
        }
        std::sort(models_cache.begin(), models_cache.end(), [](const ModelInfo &x, const ModelInfo &y) {
            return x.created != y.created ? x.created > y.created : x.id > y.id;
        });
    }

    const ModelInfo *find_model(const std::string &id) const {
        for (const auto &m : models_cache)
            if (m.id == id)
                return &m;
        return nullptr;
    }

    // The library id in the name of an installed model file: <prefix><id>.onnx or .head.
    std::string installed_id(const std::string &file, const std::string &prefix) const {
        if (file.rfind(prefix, 0) != 0 || file.size() < prefix.size() + 5 ||
            (!file.ends_with(".onnx") && !file.ends_with(".head")))
            return "";
        const std::string id = file.substr(prefix.size(), file.size() - prefix.size() - 5);
        return find_model(id) ? id : "";
    }

    // Whether the correction / add-on in use was trained from the set `from`.
    bool in_use(const std::string &kind, const std::string &from) const {
        const ModelInfo *m = kind == "correction" ? (correction_on ? find_model(correction_model) : nullptr)
                                                  : find_model(installed_id(addon_now, "addon-"));
        return m && m->kind == kind && m->set == from;
    }

    std::string latest(const std::string &kind) const {
        for (const auto &m : models_cache)   // Newest first.
            if (m.kind == kind && m.set == set)
                return m.id;
        return "";
    }

    // Moves the per-session folders of older runtimes (training/<session>/) to sets/, and their trained correction
    // and model into the library.
    void migrate() {
        std::error_code ec;
        fs::create_directories(sets_dir(), ec);
        fs::create_directories(library_dir(), ec);
        std::string newest;
        double newest_t = -1;
        std::vector<fs::path> old;
        for (fs::directory_iterator it(training_dir(), ec), end; !ec && it != end; it.increment(ec)) {
            const std::string f = it->path().filename().string();
            if (it->is_directory(ec) && f != "sets" && f != "models" && f != "sounds" &&
                fs::exists(it->path() / "session.json"))
                old.push_back(it->path());
        }
        for (const fs::path &dir : old) {
            const std::string name = dir.filename().string();
            if (!Trainer::valid_set_name(name) || fs::exists(sets_dir() / name)) {
                LOG.warn("training: cannot move the older session %s to the recording sets", dir.c_str());
                continue;
            }
            const double created = read_object(dir / "session.json").value("created", 0.0);
            std::vector<std::string> recorded;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const std::string f = it->path().filename().string();
                if (f.rfind("step_", 0) == 0 && it->path().extension() == ".bin")
                    recorded.push_back(f.substr(5, f.size() - 9));
            }
            std::sort(recorded.begin(), recorded.end());
            if (fs::exists(dir / "correction.json")) {
                ModelInfo m{new_model_id("c"), name + " correction", "correction", name, created, recorded};
                fs::create_directories(library_dir() / m.id, ec);
                fs::rename(dir / "correction.json", library_dir() / m.id / "correction.json", ec);
                if (!ec)
                    save_model(m);
            }
            if (fs::exists(dir / "model" / "personal.onnx")) {
                ModelInfo m{new_model_id("p"), name + " personal model", "personal", name, created, recorded};
                fs::rename(dir / "model", library_dir() / m.id, ec);
                if (!ec) {
                    fs::rename(dir / "train.log", library_dir() / m.id / "train.log", ec);
                    save_model(m);
                }
            }
            fs::rename(dir, sets_dir() / name, ec);
            if (ec) {
                LOG.warn("training: cannot move %s: %s", dir.c_str(), ec.message().c_str());
                continue;
            }
            LOG.info("training: moved the older session %s to the recording sets", name.c_str());
            if (created > newest_t) {
                newest_t = created;
                newest = name;
            }
        }
        // Open the newest moved session, so the user finds their recording where they left it.
        if (!newest.empty() && !fs::exists(training_dir() / "state.json"))
            write_text(training_dir() / "state.json", json{{"set", newest}}.dump(2));
    }

    // ---- Recording ----

    void abort_take() {
        if (file) {
            fclose(file);
            file = nullptr;
            std::error_code ec;
            fs::remove(file_path, ec);
        }
        step = nullptr;
    }

    void begin_take(uint64_t now) {
        step = nullptr;
        while (queue_pos < queue.size()) {
            const auto it = std::find_if(routine->steps.begin(), routine->steps.end(),
                                         [&](const Step &s) { return s.id == queue[queue_pos]; });
            if (it != routine->steps.end()) {
                step = &*it;
                break;
            }
            queue_pos++;
        }
        if (!step)
            return;
        step_start_ns = now;
        samples = 0;
        spoken = Status::Phase::Idle;
        corr.clear();
        for (const auto &[shape, v] : step->targets)
            if (v != 0 && shape_index(shape) < kShapeCount)   // The built-in model does not have the extra shapes.
                corr.push_back({shape_index(shape)});
        sides.clear();
        const auto target = [&](const std::string &shape) {
            const auto it = step->targets.find(shape);
            return it == step->targets.end() ? 0.0f : it->second;
        };
        for (size_t i = 0; i < kShapeCount; i++)
            if (const std::string left = face::kShapes[i]; left.ends_with("Left")) {
                const std::string right = left.substr(0, left.size() - 4) + "Right";
                if (target(left) != target(right) || (target(left) != 0 && step->path.rfind("dot", 0) == 0))
                    sides.push_back({i});
            }
        // The base outputs: the face shapes in the raw state.
        base_index.assign(kShapeCount, -1);
        if (deps.raw) {
            const auto names = deps.raw->names();
            for (size_t i = 0; i < kShapeCount; i++)
                for (size_t k = 0; k < names.size(); k++)
                    if (names[k] == face::kShapes[i])
                        base_index[i] = int(k);
        }
        file_path = set_dir / ("step_" + step->id + ".bin.tmp");
        file = fopen(file_path.c_str(), "wb");
        if (!file) {
            message = "cannot write " + file_path.string();
            LOG.error("%s", message.c_str());
            step = nullptr;
            queue.clear();
            return;
        }
        const uint32_t head[4] = {uint32_t(kImageSize), uint32_t(kImageSize), uint32_t(kLabelCount), uint32_t(kShapeCount)};
        fwrite(kMagic, 1, sizeof(kMagic), file);
        fwrite(head, sizeof(uint32_t), 4, file);
    }

    float take_quality() const {
        if (corr.empty())
            return 1.0f;   // Neutral or only extra shapes: nothing to follow.
        double q = 0;
        for (const auto &c : corr) {
            const double vx = c.n * c.sxx - c.sx * c.sx, vy = c.n * c.syy - c.sy * c.sy;
            const double r = vx > 1e-12 && vy > 1e-12 ? (c.n * c.sxy - c.sx * c.sy) / std::sqrt(vx * vy) : 0.0;
            q += std::clamp(r, 0.0, 1.0);
        }
        return float(q / double(corr.size()));
    }

    // Whether the built-in model clearly saw the take on the other side: the user moved to the wrong one.
    bool other_side() const {
        for (const auto &c : sides) {
            const double vx = c.n * c.sxx - c.sx * c.sx, vy = c.n * c.syy - c.sy * c.sy;
            if (c.n > 0 && vx > 0.01 * c.n * c.n && vy > 1e-12 && (c.n * c.sxy - c.sx * c.sy) / std::sqrt(vx * vy) < -0.5)
                return true;
        }
        return false;
    }

    void finish_take(uint64_t now) {
        if (!file || !step)
            return;
        fclose(file);
        file = nullptr;
        const fs::path final_path = set_dir / ("step_" + step->id + ".bin");
        if (samples < 10) {
            std::error_code ec;
            fs::remove(file_path, ec);
            message = step->label + ": only " + std::to_string(samples) + " frames, take not kept (is the face camera on?)";
            LOG.warn("training: %s", message.c_str());
        } else {
            std::error_code ec;
            fs::rename(file_path, final_path, ec);
            const json meta = {{"id", step->id},
                               {"samples", samples},
                               {"recorded_at", double(time(nullptr))},
                               {"duration_s", routine->step_duration(*step)},
                               {"base", std::any_of(base_index.begin(), base_index.end(), [](int i) { return i >= 0; })},
                               {"base_model", take_base},
                               {"quality", take_quality()},
                               // The worker finds this out, if there is one.
                               {"other_side", !worker_works() && is_builtin(take_base) && other_side()}};
            write_text(set_dir / ("step_" + step->id + ".json"), meta.dump(2));
            LOG.info("training: recorded %s in set %s (%u frames, quality %.2f%s)", step->id.c_str(), set.c_str(), samples,
                     take_quality(), meta["other_side"] ? ", on the other side" : "");
            if (meta["other_side"])
                message = step->label + wrong_side_text;
        }
        refresh_steps();
        wake.notify_all();
        next_take(now);
    }

    void next_take(uint64_t now) {
        queue_pos++;
        begin_take(now);
        if (!step) {
            queue.clear();
            queue_pos = 0;
            refresh_sets();
            if (message.empty() || (message.find("not kept") == std::string::npos &&
                                    message.find("the other side") == std::string::npos))
                message = "Recording done";
            cue("done");
        }
    }

    Status::Phase phase_at(uint64_t now, float *left, float *label) const {
        if (!step)
            return Status::Phase::Idle;
        const double t = double(now - step_start_ns) * 1e-9;
        const Routine &r = *routine;
        double edges[] = {r.prep_s, r.relax_s, r.ramp_s, step->hold_s, r.release_s};
        const Status::Phase phases[] = {Status::Phase::Prep, Status::Phase::Relax, Status::Phase::Ramp,
                                        Status::Phase::Hold, Status::Phase::Release};
        double acc = 0;
        for (int i = 0; i < 5; i++) {
            if (t < acc + edges[i]) {
                if (left)
                    *left = float(acc + edges[i] - t);
                if (label)
                    *label = i == 0 ? 0.0f : step_label(r, *step, t - r.prep_s).value_or(0.0f);
                return phases[i];
            }
            acc += edges[i];
        }
        if (left)
            *left = 0;
        return Status::Phase::Release;
    }

    // Ends an add-on model run: on success it joins the library, else its folder goes.
    void end_cnn(bool ok) {
        const fs::path dir = library_dir() / cnn_id;
        std::error_code ec;
        if (ok && fs::exists(dir / "personal.onnx") && fs::exists(dir / "personal.json")) {
            ModelInfo m{cnn_id, unique_model_name(default_model_name(cnn_set, "addon")), "addon", cnn_set, double(time(nullptr)),
                        cnn_steps, cnn_frames};
            m.val_loss = cnn_val_loss;
            m.shapes = cnn_shapes;
            save_model(m);
            refresh_library();
        } else {
            fs::remove_all(dir, ec);
        }
        cnn.reset();
        cnn_id.clear();
    }
};

namespace {
std::string fail_with(std::string *error, const std::string &m) {
    if (error)
        *error = m;
    return m;
}
// "<prefix> 2026-12-03 14.05", shortened to fit a set name, with " 2", " 3"... if that set exists.
std::string dated_set_name(const fs::path &sets_dir, std::string prefix) {
    const time_t t = time(nullptr);
    struct tm tm {};
    localtime_r(&t, &tm);
    char buf[32];
    strftime(buf, sizeof(buf), " %Y-%m-%d %H.%M", &tm);
    const std::string stamp = buf;
    if (prefix.size() + stamp.size() + 3 > 48)
        prefix.resize(48 - stamp.size() - 3);
    while (!prefix.empty() && prefix.back() == ' ')
        prefix.pop_back();
    std::string name = prefix + stamp;
    for (int n = 2; fs::exists(sets_dir / name); n++)
        name = prefix + stamp + " " + std::to_string(n);
    return name;
}
}

bool Trainer::valid_set_name(const std::string &name) {
    return !name.empty() && name.size() <= 48 && name[0] != '.' && name[0] != ' ' && name.back() != ' ' &&
           std::all_of(name.begin(), name.end(), [](char c) {
               return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == ' ' ||
                      c == '-' || c == '_' || c == '.';
           });
}

Trainer::Trainer(TrainerDeps deps) : impl_(std::make_unique<Impl>()), routine_(default_routine()) {
    impl_->deps = std::move(deps);
    impl_->routine = &routine_;
    std::lock_guard lock(impl_->mu);
    impl_->check_configured_python();
    impl_->migrate();
    impl_->refresh_library();
    impl_->refresh_sets();
    if (impl_->deps.speak)
        impl_->write_sounds();
    if (impl_->deps.face_features)
        impl_->worker = start_thread({"adapt", impl_->deps.cpus_adapt, 19}, [im = impl_.get()] { im->work(); });
}

Trainer::~Trainer() { stop(); }

void Trainer::stop() {
    if (impl_->worker.joinable()) {
        {
            std::lock_guard lock(impl_->mu);
            impl_->stopping = true;
        }
        impl_->wake.notify_all();
        impl_->worker.join();
    }
    std::lock_guard lock(impl_->mu);
    impl_->abort_take();
    impl_->queue.clear();
    if (impl_->cnn) {
        impl_->cnn->terminate(1000);
        impl_->end_cnn(false);
    }
    if (impl_->setup) {
        impl_->setup->terminate(2000);
        impl_->setup.reset();
    }
}

// ---- Sets ----------------------------------------------------------------------------------------------------------

std::vector<std::string> Trainer::sets() const {
    std::lock_guard lock(impl_->mu);
    return impl_->set_names();
}

bool Trainer::open_set(const std::string &name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    std::string pick = name;
    if (pick.empty()) {
        pick = read_object(im.training_dir() / "state.json").value("set", "");
        if (!valid_set_name(pick) || !fs::exists(im.sets_dir() / pick / "session.json"))
            pick = kDefaultSet;
    }
    if (pick == kDefaultSet && !fs::exists(im.sets_dir() / pick / "session.json") &&
        !im.write_set(im.sets_dir() / pick, pick, default_routine())) {
        fail_with(error, "cannot create " + (im.sets_dir() / pick).string());
        return false;
    }
    if (!im.open(pick, error))
        return false;
    im.message = "Opened the recording set \"" + pick + "\"";
    return true;
}

bool Trainer::create_set(const std::string &name_in, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    const std::string name = name_in.empty() ? dated_set_name(im.sets_dir(), "set") : name_in;
    if (!valid_set_name(name)) {
        fail_with(error, "a set name has 1 to 48 letters, digits, spaces, '-', '_' or '.'");
        return false;
    }
    const fs::path dir = im.sets_dir() / name;
    if (fs::exists(dir)) {
        fail_with(error, "a set named " + name + " exists");
        return false;
    }
    if (!im.write_set(dir, name, default_routine())) {
        fail_with(error, "cannot create " + dir.string());
        return false;
    }
    LOG.info("training: new recording set %s", name.c_str());
    if (!im.open(name, error))
        return false;
    im.message = "New recording set \"" + name + "\"";
    return true;
}

bool Trainer::copy_set(const std::string &name_in, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    const std::string new_name = name_in.empty() ? dated_set_name(im.sets_dir(), im.set) : name_in;
    if (!valid_set_name(new_name)) {
        fail_with(error, "a set name has 1 to 48 letters, digits, spaces, '-', '_' or '.'");
        return false;
    }
    const fs::path dir = im.sets_dir() / new_name;
    if (fs::exists(dir)) {
        fail_with(error, "a set named " + new_name + " exists");
        return false;
    }
    std::error_code ec;
    fs::create_directories(dir, ec);
    for (fs::directory_iterator it(im.set_dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path &p = it->path();
        if (!it->is_regular_file() || p.extension() == ".tmp")
            continue;
        std::error_code cec;
        fs::copy_file(p, dir / p.filename(), fs::copy_options::overwrite_existing, cec);
        if (cec) {
            fs::remove_all(dir, ec);
            fail_with(error, "cannot copy " + p.filename().string() + ": " + cec.message());
            return false;
        }
    }
    json session = read_json(dir / "session.json");
    if (session.is_object()) {
        session["name"] = new_name;
        session["copied_from"] = im.set;
        write_text(dir / "session.json", session.dump(2));
    }
    im.refresh_sets();
    im.message = "Saved a copy of \"" + im.set + "\" as \"" + new_name + "\"";
    LOG.info("training: copied set %s to %s", im.set.c_str(), new_name.c_str());
    return true;
}

bool Trainer::rename_set(const std::string &new_name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.step) {
        fail_with(error, "stop the recording first");
        return false;
    }
    if (im.set == kDefaultSet) {
        fail_with(error, "the default set keeps its name; save a copy instead");
        return false;
    }
    if (!valid_set_name(new_name) || new_name == kDefaultSet) {
        fail_with(error, "a set name has 1 to 48 letters, digits, spaces, '-', '_' or '.', and is not default");
        return false;
    }
    if (new_name == im.set)
        return true;
    const fs::path dir = im.sets_dir() / new_name;
    if (fs::exists(dir)) {
        fail_with(error, "a set named " + new_name + " exists");
        return false;
    }
    if ((im.cnn && im.cnn_set == im.set) || (im.adapt_running && im.adapt_set == im.set)) {
        fail_with(error, "a model is training from this set");
        return false;
    }
    std::error_code ec;
    fs::rename(im.set_dir, dir, ec);
    if (ec) {
        fail_with(error, "cannot rename: " + ec.message());
        return false;
    }
    if (json session = read_json(dir / "session.json"); session.is_object()) {
        session["name"] = new_name;
        write_text(dir / "session.json", session.dump(2));
    }
    // The models trained from it keep pointing at it.
    for (auto m : im.models_cache)
        if (m.set == im.set) {
            m.set = new_name;
            im.save_model(m);
        }
    const std::string old = im.set;
    im.refresh_library();
    im.open(new_name, nullptr);
    im.message = "Renamed \"" + old + "\" to \"" + new_name + "\"";
    return true;
}

bool Trainer::delete_set(const std::string &name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (name == kDefaultSet) {
        fail_with(error, "the default set cannot be deleted; forget its takes instead");
        return false;
    }
    if (!valid_set_name(name) || !fs::exists(im.sets_dir() / name / "session.json")) {
        fail_with(error, "no recording set " + name);
        return false;
    }
    if (im.step && name == im.set) {
        fail_with(error, "stop the recording first");
        return false;
    }
    if ((im.cnn && im.cnn_set == name) || (im.adapt_running && im.adapt_set == name)) {
        fail_with(error, "a model is training from this set");
        return false;
    }
    std::error_code ec;
    fs::remove_all(im.sets_dir() / name, ec);
    if (ec) {
        fail_with(error, "cannot delete: " + ec.message());
        return false;
    }
    LOG.info("training: deleted recording set %s", name.c_str());
    if (name == im.set) {
        if (!fs::exists(im.sets_dir() / kDefaultSet / "session.json"))
            im.write_set(im.sets_dir() / kDefaultSet, kDefaultSet, default_routine());
        im.open(kDefaultSet, nullptr);
    }
    im.refresh_sets();
    im.message = "Deleted the recording set \"" + name + "\"; its trained models are kept";
    return true;
}

// ---- Recording -----------------------------------------------------------------------------------------------------

bool Trainer::record(const std::vector<std::string> &step_ids, std::string *error) {
    const std::string base = impl_->deps.base_model ? impl_->deps.base_model() : std::string();
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    im.base_now = base;
    if (im.set_dir.empty()) {
        fail_with(error, "no recording set");
        return false;
    }
    if (im.step || im.adapt_running || (im.cnn && im.cnn->running())) {
        fail_with(error, im.step ? "already recording" : "a model is training");
        return false;
    }
    std::vector<std::string> q;
    for (const auto &id : step_ids)
        if (std::any_of(routine_.steps.begin(), routine_.steps.end(), [&](const Step &s) { return s.id == id; }))
            q.push_back(id);
    if (q.empty()) {
        fail_with(error, "no known steps to record");
        return false;
    }
    im.queue = std::move(q);
    im.queue_pos = 0;
    im.take_base = base;
    im.message.clear();
    im.last_frame_ns = mono_ns();
    im.begin_take(mono_ns());
    LOG.info("training: recording %zu steps into set %s", im.queue.size(), im.set.c_str());
    return im.step != nullptr;
}

bool Trainer::record_all(std::string *error) {
    std::vector<std::string> ids;
    for (const auto &s : routine_.steps)
        if (!s.optional)
            ids.push_back(s.id);
    return record(ids, error);
}

bool Trainer::record_missing(std::string *error) {
    std::vector<std::string> ids;
    {
        std::lock_guard lock(impl_->mu);
        for (const auto &s : routine_.steps)
            if (!s.optional && !impl_->steps[s.id].recorded)
                ids.push_back(s.id);
    }
    if (ids.empty()) {
        fail_with(error, "every step is recorded");
        return false;
    }
    return record(ids, error);
}

void Trainer::stop_recording() {
    std::lock_guard lock(impl_->mu);
    if (!impl_->step)
        return;
    impl_->abort_take();
    impl_->queue.clear();
    impl_->queue_pos = 0;
    impl_->refresh_sets();
    impl_->message = "Recording stopped; earlier takes are kept";
}

void Trainer::skip_step() {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (!im.step)
        return;
    LOG.info("training: skipped %s", im.step->id.c_str());
    im.abort_take();
    im.last_frame_ns = mono_ns();
    im.next_take(mono_ns());
}

bool Trainer::forget(const std::string &step_id) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (!valid_id(step_id) || im.set_dir.empty())
        return false;
    std::error_code ec;
    const bool removed = fs::remove(im.set_dir / ("step_" + step_id + ".bin"), ec);
    fs::remove(im.set_dir / ("step_" + step_id + ".json"), ec);
    fs::remove(im.set_dir / ("step_" + step_id + ".feat"), ec);
    im.refresh_steps();
    im.refresh_sets();
    return removed;
}

void Trainer::offer_frames(const std::string &source, const StereoFrame &frames) {
    if (source != impl_->deps.face_source || !frames.left || !frames.left->data)
        return;
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (!im.step || !im.file)
        return;
    const uint64_t now = mono_ns();
    im.last_frame_ns = now;
    const double t = double(now - im.step_start_ns) * 1e-9 - routine_.prep_s;
    const auto label = step_label(routine_, *im.step, t);
    if (!label)
        return;   // tick() finishes the take.
    // The label vector.
    float labels[kLabelCount];
    step_values(routine_, *im.step, t, labels);
    // The base model's current outputs.
    float base[kShapeCount];
    if (im.deps.raw)
        im.deps.raw->values(im.raw_values);
    for (size_t i = 0; i < kShapeCount; i++) {
        const int k = im.base_index[i];
        base[i] = k >= 0 && size_t(k) < im.raw_values.size() ? im.raw_values[size_t(k)].value : NAN;
    }
    for (auto &c : im.corr)
        if (c.shape < kShapeCount && std::isfinite(base[c.shape])) {
            const double x = base[c.shape], y = labels[c.shape];
            c.n++;
            c.sx += x;
            c.sy += y;
            c.sxx += x * x;
            c.syy += y * y;
            c.sxy += x * y;
        }
    for (auto &c : im.sides) {
        static const std::vector<size_t> right_of = [] {
            std::vector<size_t> v(kShapeCount, 0);
            for (size_t i = 0; i < kShapeCount; i++)
                if (const std::string n = face::kShapes[i]; n.ends_with("Left"))
                    v[i] = shape_index(n.substr(0, n.size() - 4) + "Right");
            return v;
        }();
        const size_t l = c.shape, r = right_of[l];
        const double x = double(base[l]) - base[r], y = double(labels[l]) - labels[r];
        if (!std::isfinite(x))
            continue;
        c.n++;
        c.sx += x;
        c.sy += y;
        c.sxx += x * x;
        c.syy += y * y;
        c.sxy += x * y;
    }
    // The image, resized to kImageSize x kImageSize.
    const Frame &f = *frames.left;
    im.image.resize(size_t(kImageSize) * kImageSize);
    img::resize_linear(img::View{f.data, f.width, f.height, f.stride ? f.stride : f.width},
                       img::Mut{im.image.data(), uint32_t(kImageSize), uint32_t(kImageSize), uint32_t(kImageSize)});
    const uint64_t t_ns = now;
    fwrite(&t_ns, sizeof(t_ns), 1, im.file);
    fwrite(labels, sizeof(float), kLabelCount, im.file);
    fwrite(base, sizeof(float), kShapeCount, im.file);
    fwrite(im.image.data(), 1, im.image.size(), im.file);
    im.samples++;
}

void Trainer::tick(uint64_t now) {
    const std::string base = impl_->deps.base_model ? impl_->deps.base_model() : std::string();
    const std::string addon = impl_->deps.addon_model ? impl_->deps.addon_model() : std::string();
    const bool worn = impl_->deps.worn && impl_->deps.worn();
    std::string say;
    {
        std::lock_guard lock(impl_->mu);
        Impl &im = *impl_;
        im.base_now = base;
        im.addon_now = addon;
        im.place_cnn(worn);
        if (im.step) {
            const double t = double(now - im.step_start_ns) * 1e-9;
            if (t >= routine_.prep_s + routine_.step_duration(*im.step)) {
                im.finish_take(now);   // The next step's prep is spoken on the next tick.
            } else {
                const Status::Phase p = im.phase_at(now, nullptr, nullptr);
                if (p != im.spoken) {
                    if (p == Status::Phase::Prep)
                        say = "prep";
                    else if (p == Status::Phase::Ramp)
                        say = "now";
                    else if (p == Status::Phase::Release)
                        say = "relax";
                    im.spoken = p;
                }
            }
        }
        // The PyTorch installer prints a line per step; the last one is the result.
        if (im.setup) {
            const bool ended = !im.setup->running();   // Before the read, so that the last line is not missed.
            im.setup_out += im.setup->read_stdout();
            size_t nl;
            while ((nl = im.setup_out.find('\n')) != std::string::npos) {
                if (nl > 0)
                    im.setup_text = im.setup_out.substr(0, nl);
                im.setup_out.erase(0, nl + 1);
            }
            if (ended) {
                if (im.setup->exit_code() == 0 && !im.python().empty()) {
                    im.message = "PyTorch is installed; you can train an add-on model now";
                    im.setup_text.clear();
                } else {
                    im.message = "PyTorch was not installed: " + im.setup_text;
                }
                LOG.info("training: %s", im.message.c_str());
                im.setup.reset();
            }
        }
        // The CNN trainer's progress lines.
        if (im.cnn) {
            im.cnn_out_buf += im.cnn->read_stdout();
            size_t nl;
            while ((nl = im.cnn_out_buf.find('\n')) != std::string::npos) {
                const std::string line = im.cnn_out_buf.substr(0, nl);
                im.cnn_out_buf.erase(0, nl + 1);
                const json j = json::parse(line, nullptr, false);
                if (!j.is_object())
                    continue;
                const std::string ev = j.value("event", "");
                if (ev == "start") {
                    im.cnn_frames = j.value("samples", uint64_t(0));
                    im.cnn_text = "training on " + std::to_string(im.cnn_frames) + " frames";
                } else if (ev == "epoch") {
                    const int e = j.value("epoch", 0), n = std::max(1, j.value("epochs", 1));
                    im.cnn_progress = float(e) / float(n);
                    char buf[128];
                    snprintf(buf, sizeof(buf), "epoch %d/%d, loss %.4f, val %.4f", e, n, j.value("loss", 0.0),
                             j.value("val_loss", 0.0));
                    im.cnn_text = buf;
                } else if (ev == "done") {
                    im.cnn_progress = 1;
                    im.cnn_val_loss = j.value("val_loss", 0.0f);
                    im.cnn_shapes = j.value("outputs", std::vector<std::string>{});
                    im.cnn_text = std::to_string(im.cnn_shapes.size()) + (im.cnn_shapes.size() == 1 ? " shape" : " shapes");
                } else if (ev == "error") {
                    im.message = "Model training failed: " + j.value("message", std::string("?"));
                }
            }
            if (!im.cnn->running()) {
                const auto code = im.cnn->exit_code();
                const bool ok = code && *code == 0;
                if (ok) {
                    im.message = "Add-on model trained and saved to the library; turn it on to use it";
                    if (im.in_use("addon", im.cnn_set))
                        im.replacement_addon = im.cnn_id;
                    LOG.info("training: add-on model %s trained (%s)", im.cnn_id.c_str(), im.cnn_text.c_str());
                } else if (im.message.find("failed") == std::string::npos) {
                    const std::string why = im.last_trainer_error();
                    im.message = "Model training failed: " +
                                 (!why.empty() ? why : code ? "exit " + std::to_string(*code) : std::string("signal"));
                }
                if (!ok)
                    LOG.error("training: %s", im.message.c_str());
                im.end_cnn(ok);
            }
        }
    }
    if (!say.empty())
        impl_->cue(say.c_str());
}

Status Trainer::status() const {
    std::lock_guard lock(impl_->mu);
    const Impl &im = *impl_;
    Status s;
    s.available = true;
    s.set = im.set;
    s.base_model = im.base_now;
    const uint64_t now = mono_ns();
    if (im.step) {
        s.phase = im.phase_at(now, &s.phase_left_s, &s.label);
        s.step_id = im.step->id;
        s.step_label = im.step->label;
        s.instruction = im.step->instruction;
        s.dot = dot_at(routine_, *im.step, double(now - im.step_start_ns) * 1e-9 - routine_.prep_s);
        s.queue_pos = im.queue_pos + 1;
        s.queue_len = im.queue.size();
        s.frames_ok = now - im.last_frame_ns < kFramesTimeoutNs || s.phase == Status::Phase::Prep;
    }
    for (const auto &st : routine_.steps) {
        const auto it = im.steps.find(st.id);
        s.steps.push_back(it != im.steps.end() ? it->second : StepStatus{st.id, st.label, st.group});
    }
    s.sets = im.sets_cache;
    s.active_correction = im.correction_on && im.find_model(im.correction_model) ? im.correction_model : "";
    s.active_personal = im.installed_id(im.base_now, "custom:personal-");
    s.active_addon = im.installed_id(im.addon_now, "addon-");
    s.active_adapted = im.installed_id(im.base_now, "adapted:adapted-");
    s.adapted_model = im.latest("adapted");
    s.adapt_running = im.adapt_running;
    s.adapt_progress = im.adapt_progress;
    s.adapt_text = im.adapt_text;
    s.adapt_unavailable = !im.deps.no_models.empty() ? "This does not work in this build: " + im.deps.no_models
                          : !im.worker.joinable()    ? "The face model is missing"
                                                     : im.model_failed;
    s.adapt_available = s.adapt_unavailable.empty();
    s.models = im.models_cache;
    for (auto &m : s.models) {
        m.active = m.id == (m.kind == "correction" ? s.active_correction : m.kind == "adapted" ? s.active_adapted
                                                                       : m.kind == "addon"   ? s.active_addon
                                                                                        : s.active_personal);
    }
    const std::string corr = im.latest("correction");
    s.correction_ready = !corr.empty();
    s.correction_active = im.correction_on;
    if (const ModelInfo *m = im.find_model(corr))
        s.correction_error = m->error_after;
    std::string why;
    if (!im.deps.no_models.empty()) {
        why = "Add-on models do not work in this build: " + im.deps.no_models;
    } else if (!fs::exists(im.deps.script)) {
        why = "train_face.py not found";
    } else if (im.python().empty()) {
        s.setup_available = fs::exists(im.setup_script());
        why = s.setup_available ? "Training needs PyTorch: a one-time download of about 250 MB" : "PyTorch not found";
    }
    s.setup_running = im.setup != nullptr;
    s.setup_text = im.setup_text;
    s.cnn_available = why.empty();
    s.cnn_unavailable = why;
    s.cnn_running = im.cnn != nullptr;
    s.cnn_progress = im.cnn_progress;
    s.cnn_text = im.cnn_text;
    s.cnn_model = im.latest("addon");
    s.message = im.message;
    return s;
}

void Trainer::set_correction_active(bool on, const std::string &model_id) {
    std::lock_guard lock(impl_->mu);
    impl_->correction_on = on;
    impl_->correction_model = on ? model_id : std::string();
}

// ---- The correction: ridge regression from the base outputs to the labels ------------------------------------------

namespace {

// Solves A x = b for a symmetric positive definite A (n x n, row-major) with Cholesky, in place. False if singular.
bool cholesky_solve(std::vector<double> &a, size_t n, std::vector<double> &b, size_t cols) {
    for (size_t j = 0; j < n; j++) {
        double d = a[j * n + j];
        for (size_t k = 0; k < j; k++)
            d -= a[j * n + k] * a[j * n + k];
        if (d <= 1e-12)
            return false;
        d = std::sqrt(d);
        a[j * n + j] = d;
        for (size_t i = j + 1; i < n; i++) {
            double s = a[i * n + j];
            for (size_t k = 0; k < j; k++)
                s -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = s / d;
        }
    }
    for (size_t c = 0; c < cols; c++) {
        for (size_t i = 0; i < n; i++) {   // L y = b
            double s = b[i * cols + c];
            for (size_t k = 0; k < i; k++)
                s -= a[i * n + k] * b[k * cols + c];
            b[i * cols + c] = s / a[i * n + i];
        }
        for (size_t i = n; i-- > 0;) {   // L^T x = y
            double s = b[i * cols + c];
            for (size_t k = i + 1; k < n; k++)
                s -= a[k * n + i] * b[k * cols + c];
            b[i * cols + c] = s / a[i * n + i];
        }
    }
    return true;
}

}

std::optional<Trainer::Trained> Trainer::train_correction(std::string *error) {
    const std::string base_now = impl_->deps.base_model ? impl_->deps.base_model() : std::string();
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        std::lock_guard lock(impl_->mu);
        impl_->message = "Correction: " + m;
        return std::optional<Trained>();
    };
    fs::path dir;
    std::string set;
    {
        std::lock_guard lock(impl_->mu);
        impl_->base_now = base_now;
        if (impl_->step)
            return fail("stop the recording first");
        dir = impl_->set_dir;
        set = impl_->set;
    }
    if (dir.empty())
        return fail("no recording set");
    // A correction adjusts the built-in face model's outputs, so it learns only from the takes recorded while that
    // model ran (a take of unknown model counts).
    std::vector<const Step *> used;
    size_t personal_takes = 0;
    for (const auto &st : routine_.steps) {
        if (!fs::exists(dir / ("step_" + st.id + ".bin")) || st.path == "talk")   // Only part of its labels is known.
            continue;
        if (is_builtin(read_object(dir / ("step_" + st.id + ".json")).value("base_model", "")))
            used.push_back(&st);
        else
            personal_takes++;
    }
    if (used.empty() && personal_takes)
        return fail("corrections are for the built-in model; switch to it and record again");
    // The outputs are the shapes of the used steps only: a shape without a recorded step has label 0 in every frame,
    // and correcting it would switch it off. Every shape is an input.
    std::vector<size_t> outs;
    for (size_t i = 0; i < kShapeCount; i++)
        for (const Step *s : used)
            if (s->targets.count(face::kShapes[i]) && s->targets.at(face::kShapes[i]) != 0) {
                outs.push_back(i);
                break;
            }
    if (outs.empty())
        return fail("record at least one expression step (not only Neutral)");
    const size_t D = kShapeCount + 1, K = outs.size();
    std::vector<double> xtx(D * D, 0.0), xty(D * K, 0.0);
    size_t n = 0;
    std::vector<std::string> steps_used;
    std::vector<std::vector<float>> xs, ys;   // Kept for the error afterwards.
    for (const Step *st : used) {
        const fs::path p = dir / ("step_" + st->id + ".bin");
        FILE *f = fopen(p.c_str(), "rb");
        if (!f)
            continue;
        char magic[8];
        uint32_t wh[2], counts[2] = {uint32_t(kShapeCount), uint32_t(kShapeCount)};   // Labels, base values.
        if (fread(magic, 1, 8, f) != 8 || fread(wh, 4, 2, f) != 2 ||
            (memcmp(magic, kMagic1, 8) != 0 && (memcmp(magic, kMagic, 8) != 0 || fread(counts, 4, 2, f) != 2)) ||
            counts[0] < kShapeCount || counts[0] > 1024 || counts[1] != kShapeCount) {
            fclose(f);
            continue;
        }
        const size_t img = size_t(wh[0]) * wh[1];
        steps_used.push_back(st->id);
        uint64_t t;
        std::vector<float> lab(counts[0]);
        float base[kShapeCount];
        while (fread(&t, 8, 1, f) == 1 && fread(lab.data(), 4, lab.size(), f) == lab.size() &&
               fread(base, 4, kShapeCount, f) == kShapeCount && fseek(f, long(img), SEEK_CUR) == 0) {
            if (!std::all_of(base, base + kShapeCount, [](float v) { return std::isfinite(v); }))
                continue;
            double x[kShapeCount + 1];
            for (size_t i = 0; i < kShapeCount; i++)
                x[i] = base[i];
            x[kShapeCount] = 1.0;
            for (size_t a = 0; a < D; a++) {
                for (size_t b = 0; b < D; b++)
                    xtx[a * D + b] += x[a] * x[b];
                for (size_t k = 0; k < K; k++)
                    xty[a * K + k] += x[a] * lab[outs[k]];
            }
            xs.emplace_back(base, base + kShapeCount);
            std::vector<float> y(K);
            for (size_t k = 0; k < K; k++)
                y[k] = lab[outs[k]];
            ys.push_back(std::move(y));
            n++;
        }
        fclose(f);
    }
    if (steps_used.empty())
        return fail("no recorded steps");
    if (n < 100)
        return fail("not enough frames with face model values (" + std::to_string(n) +
                    "); is the face model running while recording?");
    // Ridge: shrink toward 0, scaled to the data, but not the bias.
    double tr = 0;
    for (size_t i = 0; i < kShapeCount; i++)
        tr += xtx[i * D + i];
    const double lambda = 0.02 * tr / double(kShapeCount) + 1e-6;
    for (size_t i = 0; i < kShapeCount; i++)
        xtx[i * D + i] += lambda;
    if (!cholesky_solve(xtx, D, xty, K))
        return fail("the recording does not have enough variation to solve");
    // A pair of left and right shapes whose labels are the same in every used take has two equal rows now, which would
    // make the expression always even. Add the left/right difference of the base outputs to them, without the part
    // that also shows in the even expression and scaled like the expression itself. With m the mean and d half the
    // difference of the two base outputs, and the label y: out = row +- gain * (d - (slope * m + offset)).
    const auto same_sides = [&](size_t l, size_t r) {
        const char *left = face::kShapes[l], *right = face::kShapes[r];
        return std::all_of(used.begin(), used.end(), [&](const Step *s) {
            const auto a = s->targets.find(left), b = s->targets.find(right);
            if (s->path.rfind("dot", 0) == 0 && (a != s->targets.end() || b != s->targets.end()))
                return false;   // The dot moves to each side on its own.
            return (a == s->targets.end() ? 0.0f : a->second) == (b == s->targets.end() ? 0.0f : b->second);
        });
    };
    for (size_t kl = 0; kl < K; kl++) {
        const std::string left = face::kShapes[outs[kl]];
        if (left.size() < 5 || left.compare(left.size() - 4, 4, "Left") != 0)
            continue;
        const size_t l = outs[kl], r = shape_index(left.substr(0, left.size() - 4) + "Right");
        const auto it = std::find(outs.begin(), outs.end(), r);
        if (it == outs.end() || !same_sides(l, r))
            continue;
        const size_t kr = size_t(it - outs.begin());
        double sm = 0, sy = 0, sd = 0, smm = 0, smy = 0, smd = 0;
        for (size_t s = 0; s < xs.size(); s++) {
            const double m = (xs[s][l] + xs[s][r]) / 2, d = (xs[s][l] - xs[s][r]) / 2, y = ys[s][kl];
            sm += m, sy += y, sd += d, smm += m * m, smy += m * y, smd += m * d;
        }
        const double cnt = double(xs.size()), var = cnt * smm - sm * sm;
        if (var < 1e-6 * cnt * cnt)
            continue;   // The base model does not see this expression at all.
        const double gain = std::clamp((cnt * smy - sm * sy) / var, 0.0, 4.0);
        const double slope = (cnt * smd - sm * sd) / var, offset = (sd - slope * sm) / cnt;
        for (const auto &[k, sign] : {std::pair<size_t, double>{kl, 1.0}, {kr, -1.0}}) {
            xty[l * K + k] += sign * gain * (0.5 - slope / 2);
            xty[r * K + k] += sign * gain * (-0.5 - slope / 2);
            xty[kShapeCount * K + k] -= sign * gain * offset;
        }
    }
    // The error before (the base output itself) and after.
    double err_before = 0, err_after = 0;
    for (size_t s = 0; s < xs.size(); s++)
        for (size_t k = 0; k < K; k++) {
            double v = xty[kShapeCount * K + k];
            for (size_t i = 0; i < kShapeCount; i++)
                v += xty[i * K + k] * xs[s][i];
            v = std::clamp(v, 0.0, 1.0);
            err_after += std::fabs(v - ys[s][k]);
            err_before += std::fabs(double(xs[s][outs[k]]) - ys[s][k]);
        }
    err_before /= double(xs.size() * K);
    err_after /= double(xs.size() * K);

    json inputs = json::array(), outputs = json::array(), weights = json::array();
    for (const char *s : face::kShapes)
        inputs.push_back(s);
    for (size_t k = 0; k < K; k++) {
        outputs.push_back(face::kShapes[outs[k]]);
        for (size_t i = 0; i < D; i++)
            weights.push_back(float(xty[i * K + k]));
    }

    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    ModelInfo m{im.new_model_id("c"), im.unique_model_name(Impl::default_model_name(set, "correction")), "correction", set,
                double(time(nullptr)), steps_used, n};
    m.base_model = "builtin";
    m.error_before = float(err_before);
    m.error_after = float(err_after);
    const json corr = {{"enabled", true}, {"session", set},       {"model", m.id},   {"inputs", inputs},
                       {"outputs", outputs}, {"weights", weights}, {"mix", 1.0},      {"out_min", 0.0},
                       {"out_max", 1.0}};
    std::error_code ec;
    fs::create_directories(im.library_dir() / m.id, ec);
    if (ec || !write_text(im.library_dir() / m.id / "correction.json", corr.dump()) || !im.save_model(m)) {
        fs::remove_all(im.library_dir() / m.id, ec);
        if (error)
            *error = "cannot save the correction to " + im.library_dir().string();
        im.message = "Correction: cannot save it";
        return std::nullopt;
    }
    im.refresh_library();
    char buf[200];
    snprintf(buf, sizeof(buf), "Correction trained on %zu frames: error %.3f -> %.3f", n, err_before, err_after);
    im.message = buf;
    if (personal_takes)
        im.message += personal_takes == 1 ? std::string("; 1 step recorded on a personal model was left out")
                                          : "; " + std::to_string(personal_takes) +
                                                " steps recorded on a personal model were left out";
    LOG.info("training: correction %s from set %s for %zu shapes from %zu frames, mean error %.3f -> %.3f",
             m.id.c_str(), set.c_str(), K, n, err_before, err_after);
    return Trained{m.id, corr};
}

bool Trainer::adapt(std::string *error) {
    const Status st = status();
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        im.message = "Adapt to my face: " + m;
        return false;
    };
    if (!st.adapt_available)
        return fail(st.adapt_unavailable);
    if (im.adapt_running)
        return fail("already running");
    if (im.step)
        return fail("stop the recording first");
    if (std::none_of(im.steps.begin(), im.steps.end(), [](const auto &s) { return s.second.recorded; }))
        return fail("record some steps first");
    im.adapt_running = true;
    im.adapt_asked = true;
    im.adapt_cancel = false;
    im.adapt_progress = 0;
    im.adapt_text = "Starting";
    im.adapt_set = im.set;
    im.message = "Adapting to your face from the recordings in " + im.set;
    im.wake.notify_all();
    return true;
}

void Trainer::cancel_adapt() {
    std::lock_guard lock(impl_->mu);
    if (impl_->adapt_running)
        impl_->adapt_cancel = true;
}

std::string Trainer::take_adapted() {
    std::lock_guard lock(impl_->mu);
    return std::exchange(impl_->adapted_new, {});
}

bool Trainer::train_cnn(int epochs, std::string *error) {
    const Status st = status();
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const auto fail = [&](const std::string &m) {
        if (error)
            *error = m;
        im.message = "Model: " + m;
        return false;
    };
    if (!st.cnn_available)
        return fail(st.cnn_unavailable);
    if (im.cnn)
        return fail("already training");
    if (im.step)
        return fail("stop the recording first");
    std::vector<std::string> recorded;
    for (const auto &s : st.steps)
        if (s.recorded)
            recorded.push_back(s.id);
    if (recorded.empty())
        return fail("record some steps first");
    const std::string id = im.new_model_id("a");
    const fs::path out = im.library_dir() / id;
    std::error_code ec;
    fs::create_directories(out, ec);
    std::vector<std::string> argv = {"nice", "-n", "15", im.python(), im.deps.script.string(),
                                     "--addon", "--session", im.set_dir.string(), "--out", out.string(), "--threads", "4"};
    if (epochs > 0) {
        argv.push_back("--epochs");
        argv.push_back(std::to_string(epochs));
    }
    Process::Options opt;
    opt.stdout_pipe = true;
    opt.stderr_file = (out / "train.log").string();
    auto p = std::make_unique<Process>();
    std::string err;
    if (!p->spawn(argv, opt, &err)) {
        fs::remove_all(out, ec);
        return fail("cannot start Python: " + err);
    }
    im.cnn = std::move(p);
    im.cnn_worn.reset();   // The next tick chooses the CPUs.
    im.cnn_id = id;
    im.cnn_set = im.set;
    im.cnn_steps = std::move(recorded);
    im.cnn_frames = 0;
    im.cnn_val_loss = 0;
    im.cnn_shapes.clear();
    im.cnn_out_buf.clear();
    im.cnn_progress = 0;
    im.cnn_text = "starting";
    im.message = "Training an add-on model from " + im.set + "; faster while you are not wearing the headset";
    LOG.info("training: started %s for %s from set %s", im.deps.script.c_str(), id.c_str(), im.set.c_str());
    return true;
}

void Trainer::cancel_cnn() {
    std::lock_guard lock(impl_->mu);
    if (impl_->cnn) {
        impl_->cnn->terminate(2000);
        impl_->end_cnn(false);
        impl_->cnn_text = "cancelled";
        impl_->message = "Model training cancelled";
    }
}

bool Trainer::install_pytorch(std::string *error) {
    const Status st = status();
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    if (im.setup) {
        fail_with(error, "already installing PyTorch");
        return false;
    }
    if (!st.setup_available) {
        fail_with(error, st.cnn_available ? "PyTorch is already there" : st.cnn_unavailable);
        return false;
    }
    std::error_code ec;
    fs::create_directories(im.pytorch_dir(), ec);
    const fs::path log = im.pytorch_dir() / "install.log";
    fs::remove(log, ec);
    Process::Options opt;
    opt.stdout_pipe = true;
    opt.stderr_file = log.string();
    auto p = std::make_unique<Process>();
    std::string err;
    if (!p->spawn({"nice", "-n", "15", "bash", im.setup_script().string(), im.pytorch_dir().string()}, opt, &err)) {
        fail_with(error, "cannot start the installer: " + err);
        return false;
    }
    im.setup = std::move(p);
    im.setup_out.clear();
    im.setup_text = "Starting";
    im.message = "Installing PyTorch; this can take a few minutes";
    LOG.info("training: installing PyTorch into %s", im.pytorch_dir().c_str());
    return true;
}

void Trainer::cancel_pytorch() {
    std::lock_guard lock(impl_->mu);
    if (impl_->setup) {
        impl_->setup->terminate(5000);
        impl_->setup.reset();
        impl_->setup_text.clear();
        impl_->message = "PyTorch installation cancelled";
    }
}

// ---- The model library ---------------------------------------------------------------------------------------------

std::vector<ModelInfo> Trainer::models() const { return status().models; }

std::optional<ModelInfo> Trainer::model(const std::string &id) const {
    for (auto &m : models())
        if (m.id == id)
            return m;
    return std::nullopt;
}

std::string Trainer::latest_model(const std::string &kind) const {
    std::lock_guard lock(impl_->mu);
    return impl_->latest(kind);
}

bool Trainer::set_in_use(const std::string &kind) const {
    std::lock_guard lock(impl_->mu);
    return impl_->in_use(kind, impl_->set);
}

std::string Trainer::take_replacement_addon() {
    std::lock_guard lock(impl_->mu);
    return std::exchange(impl_->replacement_addon, {});
}

std::optional<json> Trainer::load_correction(const std::string &id, std::string *error) const {
    std::lock_guard lock(impl_->mu);
    const Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (!m || m->kind != "correction") {
        fail_with(error, "no correction " + id + " in the library");
        return std::nullopt;
    }
    json j = read_json(im.library_dir() / id / "correction.json");
    if (!j.is_object()) {
        fail_with(error, "cannot read the correction " + id);
        return std::nullopt;
    }
    j["enabled"] = true;
    j["model"] = id;
    return j;
}

std::optional<std::string> Trainer::install_model(const std::string &id, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (m && m->kind == "adapted") {
        const std::string name = "adapted-" + id + ".head";
        std::error_code ec;
        fs::create_directories(im.deps.models_dir, ec);
        fs::copy_file(im.library_dir() / id / "adapted.head", im.deps.models_dir / name, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            fail_with(error, "cannot copy the model: " + ec.message());
            return std::nullopt;
        }
        return name;
    }
    const fs::path src = im.library_dir() / id / "personal.onnx", desc = im.library_dir() / id / "personal.json";
    if (!m || (m->kind != "personal" && m->kind != "addon") || !fs::exists(src) || !fs::exists(desc)) {
        fail_with(error, "no such model " + id + " in the library");
        return std::nullopt;
    }
    const std::string stem = m->kind + "-" + id, name = stem + ".onnx";
    std::error_code ec;
    fs::create_directories(im.deps.models_dir, ec);
    fs::copy_file(src, im.deps.models_dir / name, fs::copy_options::overwrite_existing, ec);
    if (!ec)
        fs::copy_file(desc, im.deps.models_dir / (stem + ".json"), fs::copy_options::overwrite_existing, ec);
    if (ec) {
        fail_with(error, "cannot copy the model: " + ec.message());
        return std::nullopt;
    }
    im.message = (m->kind == "addon" ? "Using the add-on model " : "Running the personal model ") + m->name;
    return name;
}

bool Trainer::rename_model(const std::string &id, const std::string &name, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (!m) {
        fail_with(error, "no model " + id + " in the library");
        return false;
    }
    if (name.empty() || name.size() > 80 ||
        std::any_of(name.begin(), name.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20; })) {
        fail_with(error, "a model name has 1 to 80 characters");
        return false;
    }
    ModelInfo copy = *m;
    copy.name = name;
    if (!im.save_model(copy)) {
        fail_with(error, "cannot save the name");
        return false;
    }
    im.refresh_library();
    return true;
}

bool Trainer::delete_model(const std::string &id, std::string *error) {
    std::lock_guard lock(impl_->mu);
    Impl &im = *impl_;
    const ModelInfo *m = im.find_model(id);
    if (!m || !valid_set_name(id)) {
        fail_with(error, "no model " + id + " in the library");
        return false;
    }
    const std::string name = m->name;
    // The installed copy of an add-on or personal model goes too, unless it runs now.
    if (m->kind == "adapted") {   // The pipeline keeps it in memory, and the owner turns it off before.
        std::error_code ec;
        fs::remove(im.deps.models_dir / ("adapted-" + id + ".head"), ec);
    } else if (m->kind != "correction" && im.installed_id(im.base_now, "custom:personal-") != id &&
        im.installed_id(im.addon_now, "addon-") != id) {
        std::error_code ec;
        fs::remove(im.deps.models_dir / (m->kind + "-" + id + ".onnx"), ec);
        fs::remove(im.deps.models_dir / (m->kind + "-" + id + ".json"), ec);
    }
    std::error_code ec;
    fs::remove_all(im.library_dir() / id, ec);
    if (ec) {
        fail_with(error, "cannot delete: " + ec.message());
        return false;
    }
    im.refresh_library();
    im.message = "Deleted " + name;
    LOG.info("training: deleted model %s", id.c_str());
    return true;
}

}
