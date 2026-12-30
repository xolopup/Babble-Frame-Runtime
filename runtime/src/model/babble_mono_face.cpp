#include "model/babble_mono_face.h"

#include "core/clock.h"
#include "core/log.h"
#include "core/paths.h"
#include "model/executorch_runner.h"
#include "model/face_head.h"
#include "model/half.h"
#include "model/image_ops.h"
#include "model/onnx_runner.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>

namespace {
const babble::log::Logger LOG("pipe.face");
}

namespace babble {

namespace {

constexpr size_t kMaxSide = 1024;      // This is the largest image side, in pixels, that prepare() uses.
constexpr size_t kMaxOutputs = 1024;   // A sanity limit for the values of one model output.

bool is_float(DType t) { return t == DType::F32 || t == DType::F16; }

std::string lower_ext(const std::filesystem::path &p) {
    std::string e = p.extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return e;
}

std::string shape_text(const std::vector<int64_t> &s) {
    std::string t = "[";
    for (size_t i = 0; i < s.size(); i++)
        t += (i ? "," : "") + std::to_string(s[i]);
    return t + "]";
}

}

// One loaded model with everything that running it needs.
struct BabbleMonoFace::Model {
    std::unique_ptr<IModelRunner> runner;
    Kind kind = Kind::Builtin;
    std::optional<face::FaceHead> head;        // Adapted: the last layer, which makes the values from the model output.
    std::filesystem::path path;
    std::string backend;
    model::ModelSpec spec;
    model::InputShape shape;
    TensorSpec in_spec;                        // The input with its dynamic dimensions filled in.
    size_t out_index = 0;
    std::vector<std::vector<uint8_t>> out_buf;   // One buffer per model output (the runner fills all of them).
    std::vector<std::string> names;            // The signal of each output value ("" = dropped).
    std::vector<SignalId> ids;                 // The id of each named value, in the order of `names`.
    std::vector<size_t> id_index;              // The output value index of each id.
    std::unique_ptr<OneEuro> filter;
    std::unique_ptr<face::Calibration> calibration;
    std::vector<float> input, values;
    std::vector<uint16_t> half_in;
    std::vector<uint8_t> u8_in;
    uint64_t last_capture_ns = 0;
};

BabbleMonoFace::BabbleMonoFace(const nlohmann::json &cfg, PipelineDeps deps)
    : PipelineBase(cfg, std::move(deps), "infM") {}

BabbleMonoFace::~BabbleMonoFace() = default;

const char *BabbleMonoFace::kind_name(Kind k) {
    return k == Kind::Custom ? "custom" : k == Kind::Adapted ? "adapted" : k == Kind::Addon ? "add-on" : "builtin";
}

std::filesystem::path BabbleMonoFace::models_dir() { return paths::config_dir() / "models"; }

std::unique_ptr<BabbleMonoFace::Model> BabbleMonoFace::load_model(Kind kind, const std::string &path_in,
                                                                  std::string *error) {
    const auto fail = [&](const std::string &msg) {
        if (error)
            *error = msg;
        return nullptr;
    };
    auto m = std::make_unique<Model>();
    m->kind = kind;
    nlohmann::json spec_json = nlohmann::json::object();
    if (kind == Kind::Builtin) {
        m->path = model_path("model");
    } else {
        if (path_in.empty())
            return fail(kind == Kind::Adapted ? "the model is not adapted to a face yet" : "no custom model is chosen");
        std::filesystem::path p = path_in;
        if (path_in.rfind("~/", 0) == 0 && getenv("HOME"))
            p = std::filesystem::path(getenv("HOME")) / path_in.substr(2);
        else if (p.is_relative())
            p = models_dir() / p;
        m->path = p;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec))
            return fail("model " + p.string() + " does not exist");
        std::string why;
        if (kind == Kind::Adapted && !(m->head = face::FaceHead::load(p, &why)))
            return fail(why);
        // The description next to the model, then the inline one from the config.
        std::filesystem::path side = p;
        side.replace_extension(".json");
        if (kind != Kind::Adapted && std::filesystem::is_regular_file(side, ec)) {
            std::ifstream f(side);
            spec_json = nlohmann::json::parse(f, nullptr, false);
            if (spec_json.is_discarded())
                return fail(side.string() + " is not valid JSON");
        }
        if (kind == Kind::Custom)
            spec_json = model::merge_spec_json(spec_json, cfg_.value("custom", nlohmann::json::object()));
    }
    std::string err;
    const auto spec = model::spec_from_json(spec_json, &err);
    if (!spec)
        return fail("model description: " + err);
    m->spec = *spec;

    const std::filesystem::path file = m->head ? model_path("adapted_model") : m->path;
    const std::string ext = lower_ext(file);
    if (ext == ".onnx") {
        auto r = std::make_unique<OnnxRunner>();
        if (m->head) {
            auto cpus = cfg_.value("adapted_cpus", std::vector<int>{});
            const int threads = 1 + int(cpus.size());
            const long have = sysconf(_SC_NPROCESSORS_CONF);
            std::erase_if(cpus, [&](int c) { return c < 0 || c >= have; });
            r->set_threads(threads, cpus);
        }
        if (!r->load(file))
            return fail(file.filename().string() + ": " + r->error());
        m->runner = std::move(r);
        m->backend = "onnx";
    } else if (ext == ".pte") {
        auto r = std::make_unique<ExecuTorchRunner>();
        if (!r->load(m->path))
            return fail(m->path.filename().string() + ": ExecuTorch could not load it (see the log)");
        m->runner = std::move(r);
        m->backend = "executorch";
    } else {
        return fail(m->path.filename().string() + ": unknown model type (use .pte or .onnx)");
    }

    const auto in = m->runner->inputs();
    if (in.size() != 1)
        return fail("the model has " + std::to_string(in.size()) + " inputs; a face model needs one image input");
    if (!is_float(in[0].dtype) && in[0].dtype != DType::U8)
        return fail("the model input must be float32, float16 or uint8");
    const auto shape = model::input_shape(in[0], m->spec, &err);
    if (!shape)
        return fail("model input " + shape_text(in[0].shape) + ": " + err);
    m->shape = *shape;
    m->in_spec = in[0];
    m->in_spec.shape = model::resolved_shape(in[0], m->shape);
    const bool dynamic = std::any_of(in[0].shape.begin(), in[0].shape.end(), [](int64_t d) { return d <= 0; });
    if (dynamic) {
        const std::vector<int64_t> shapes[] = {m->in_spec.shape};
        if (!m->runner->resolve(shapes))
            return fail("the model does not run with input " + shape_text(m->in_spec.shape));
    }
    const auto outs = m->runner->outputs();   // After resolve(), dynamic outputs have their real shapes.
    if (m->spec.output_index >= outs.size())
        return fail("output_index " + std::to_string(m->spec.output_index) + " but the model has " +
                    std::to_string(outs.size()) + " outputs");
    m->out_index = m->spec.output_index;
    for (size_t i = 0; m->head && i < outs.size(); i++)
        if (outs[i].name == face::kFeatureOutput)
            m->out_index = i;
    for (const auto &o : outs) {
        if (!is_float(o.dtype) && o.dtype != DType::U8)
            return fail("model output " + o.name + " must be float32, float16 or uint8");
        if (std::any_of(o.shape.begin(), o.shape.end(), [](int64_t d) { return d <= 0; }))
            return fail("model output " + o.name + " has a dynamic shape " + shape_text(o.shape));
        m->out_buf.emplace_back(o.bytes());
    }
    if (m->head && (outs[m->out_index].name != face::kFeatureOutput || outs[m->out_index].dtype != DType::F32 ||
                    outs[m->out_index].elements() != m->head->features))
        return fail(m->path.filename().string() + " does not fit the face model " + file.filename().string());
    const size_t n = m->head ? m->head->outputs.size() : outs[m->out_index].elements();
    if (n == 0 || n > kMaxOutputs)
        return fail("the model output has " + std::to_string(n) + " values");
    if (m->head) {
        m->names = m->head->outputs;
    } else {
        const auto names = model::output_names(m->spec, n, face::kShapes, &err);
        if (!names)
            return fail(err);
        m->names = *names;
    }
    for (size_t i = 0; i < n; i++)
        if (!m->names[i].empty()) {
            if (kind == Kind::Addon) {
                deps_.state.add_signal(m->names[i]);   // So that a shape the main model lacks is a signal too.
                m->ids.push_back(deps_.state.add_signal(std::string(face::kAddonPrefix) + m->names[i]));
            } else {
                m->ids.push_back(deps_.state.add_signal(m->names[i]));
            }
            m->id_index.push_back(i);
        }
    if (m->ids.empty())
        return fail("the model description drops every output");

    if (const auto euro = one_euro_params(cfg_.value("one_euro", nlohmann::json::object()), face::kOneEuro))
        m->filter = std::make_unique<OneEuro>(n, *euro);
    const auto cal = cfg_.value("calibration", nlohmann::json::object());
    face::CalibMode mode = face::CalibMode::Auto;
    if (!face::parse_mode(cal.value("mode", "auto"), &mode))
        return fail("calibration mode must be auto, raw or manual");
    if (kind == Kind::Addon)
        mode = face::CalibMode::Raw;   // It learned the user's own full range.
    m->calibration = m->head ? std::make_unique<face::Calibration>(n, mode, m->head->seed)
                             : std::make_unique<face::Calibration>(n, mode);
    // A short glimpse of the tongue while talking is no full tongue out. Only a clear one sets the strength.
    if (m->head)
        for (size_t i = 0; i < n; i++)
            for (const char *s : {"tongueOut", "tongueUp", "tongueDown", "tongueLeft", "tongueRight"})
                if (m->names[i] == s)
                    m->calibration->set_seed(i, std::max(m->head->seed, 0.7f));
    const auto ranges = cal.value("ranges", nlohmann::json::object());
    for (size_t i = 0; i < n; i++) {
        const auto r = ranges.find(m->names[i]);
        if (r != ranges.end() && r->is_array() && r->size() == 2)
            m->calibration->set_range(i, (*r)[0].get<float>(), (*r)[1].get<float>());
    }
    m->input.resize(m->in_spec.elements());
    m->values.resize(n);
    return m;
}

bool BabbleMonoFace::init() {
    if (!bind_input())
        return false;

    const auto roi = cfg_.value("roi", nlohmann::json::array());
    if (roi.is_array() && roi.size() == 4)
        roi_ = {roi[0].get<uint32_t>(), roi[1].get<uint32_t>(), roi[2].get<uint32_t>(), roi[3].get<uint32_t>()};
    gain_ = cfg_.value("gain", 1.0f);
    const int rot = cfg_.value("rotate", 0);
    if (rot != 0 && rot != 90 && rot != 180 && rot != 270) {
        LOG.error("pipeline %s: rotate must be 0/90/180/270, got %d", name_.c_str(), rot);
        return false;
    }
    quarter_turns_ = rot / 90;
    const std::string flip = cfg_.value("flip", "none");
    flip_h_ = flip.find('h') != std::string::npos;
    flip_v_ = flip.find('v') != std::string::npos;

    const std::string kind = cfg_.value("model_source", "builtin");
    kind_ = kind == "custom" ? Kind::Custom : kind == "adapted" ? Kind::Adapted : Kind::Builtin;
    custom_path_ = cfg_.value("custom_model", "");
    adapted_path_ = cfg_.value("adapted_head", "");
    std::error_code ec;
    std::filesystem::create_directories(models_dir(), ec);   // So that there is a place to copy models to.

    std::string err, custom_err;
    if (kind_ != Kind::Builtin) {
        model_ = load_model(kind_, path_of(kind_), &custom_err);
        if (!model_)
            LOG.error("pipeline %s: %s model: %s; using the built-in model", name_.c_str(), kind_name(kind_),
                      custom_err.c_str());
    }
    if (!model_) {
        model_ = load_model(Kind::Builtin, "", &err);
        if (!model_) {
            LOG.error("pipeline %s: %s", name_.c_str(), err.c_str());
            return false;
        }
    }

    const Model &m = *model_;
    LOG.info("pipeline %s: %s face model %s (%s, input %s %s, %zu values) on %s (roi %s, rotate %d, flip %s, gain "
             "%.2f, calibration %s)",
             name_.c_str(), kind_name(m.kind), m.path.filename().c_str(), m.backend.c_str(),
             shape_text(m.in_spec.shape).c_str(), m.in_spec.dtype == DType::F16 ? "fp16" : "fp32", m.values.size(),
             source_.c_str(),
             roi_.w ? (std::to_string(roi_.x) + "," + std::to_string(roi_.y) + " " + std::to_string(roi_.w) + "x" +
                       std::to_string(roi_.h)).c_str()
                    : "full",
             rot, flip.c_str(), gain_, cfg_.value("calibration", nlohmann::json::object()).value("mode", "auto").c_str());
    {
        std::lock_guard lock(mutex_);
        info_ = {{"model_source", kind_name(kind_)},
                 {"custom_model", custom_path_},
                 {"adapted_head", adapted_path_},
                 {"active", kind_name(m.kind)},
                 {"model", m.path.filename().string()},
                 {"backend", m.backend},
                 {"input", m.in_spec.shape},
                 {"outputs", m.values.size()},
                 {"signals", m.ids.size()},
                 {"error", custom_err},
                 {"pending", false},
                 {"models_dir", models_dir().string()},
                 {"addon_model", ""},
                 {"addon_shapes", nlohmann::json::array()},
                 {"addon_error", ""}};
        if (const std::string addon = cfg_.value("addon_model", ""); !addon.empty()) {
            pending_addon_ = addon;
            has_pending_ = true;
        }
    }
    apply_addon();
    return true;
}

bool BabbleMonoFace::set_option(const std::string &key, const nlohmann::json &value) {
    std::lock_guard lock(mutex_);
    if (key == "model_source" && value.is_string()) {
        const std::string v = value.get<std::string>();
        if (v != "builtin" && v != "custom" && v != "adapted")
            return false;
        kind_ = v == "custom" ? Kind::Custom : v == "adapted" ? Kind::Adapted : Kind::Builtin;
    } else if (key == "custom_model" && value.is_string()) {
        custom_path_ = value.get<std::string>();
        if (kind_ != Kind::Custom)
            return true;   // Remembered for when the custom model is turned on.
    } else if (key == "adapted_head" && value.is_string()) {
        adapted_path_ = value.get<std::string>();
        if (kind_ != Kind::Adapted)
            return true;
    } else if (key == "addon_model" && value.is_string()) {
        pending_addon_ = value.get<std::string>();
        has_pending_ = true;
        return true;
    } else {
        return false;
    }
    pending_ = Request{kind_, path_of(kind_)};
    has_pending_ = true;
    info_["model_source"] = kind_name(kind_);
    info_["custom_model"] = custom_path_;
    info_["adapted_head"] = adapted_path_;
    info_["pending"] = true;
    return true;
}

nlohmann::json BabbleMonoFace::info() const {
    std::lock_guard lock(mutex_);
    return info_;
}

void BabbleMonoFace::apply_addon() {
    std::string path;
    {
        std::lock_guard lock(mutex_);
        if (!pending_addon_)
            return;
        path = *pending_addon_;
        pending_addon_.reset();
        has_pending_ = pending_.has_value();
    }
    std::string err;
    std::unique_ptr<Model> next = path.empty() ? nullptr : load_model(Kind::Addon, path, &err);
    if (!path.empty() && !next)
        LOG.error("pipeline %s: add-on model: %s; running without it", name_.c_str(), err.c_str());
    // Confidence 0 gives the shapes of the old add-on back to the main model.
    std::vector<std::pair<SignalId, Signal>> off;
    if (addon_)
        for (SignalId id : addon_->ids)
            off.emplace_back(id, Signal{0.0f, 0.0f, mono_ns()});
    if (!off.empty())
        publish(off);
    addon_ = std::move(next);
    nlohmann::json shapes = nlohmann::json::array();
    if (addon_) {
        for (size_t i : addon_->id_index)
            shapes.push_back(addon_->names[i]);
        LOG.info("pipeline %s: add-on model %s (%s, input %s) gives %zu shapes", name_.c_str(),
                 addon_->path.filename().c_str(), addon_->backend.c_str(), shape_text(addon_->in_spec.shape).c_str(),
                 addon_->ids.size());
    }
    std::lock_guard lock(mutex_);
    info_["addon_model"] = addon_ ? addon_->path.filename().string() : "";
    info_["addon_shapes"] = std::move(shapes);
    info_["addon_error"] = err;
}

void BabbleMonoFace::apply_pending() {
    if (!has_pending_.load())
        return;
    apply_addon();
    Request req;
    {
        std::lock_guard lock(mutex_);
        if (!pending_)
            return;
        req = *pending_;
        pending_.reset();
        has_pending_ = false;
    }
    std::string err;
    auto next = load_model(req.kind, req.path, &err);
    std::lock_guard lock(mutex_);
    info_["pending"] = has_pending_.load();
    if (!next) {
        LOG.error("pipeline %s: cannot switch to the %s model: %s; keeping %s", name_.c_str(),
                  kind_name(req.kind), err.c_str(), model_->path.filename().c_str());
        info_["error"] = err;
        return;
    }
    // Signals that the new model does not write go to 0 once, so nothing is left stuck.
    std::vector<std::pair<SignalId, Signal>> zero;
    const uint64_t now = mono_ns();
    for (SignalId id : model_->ids)
        if (std::find(next->ids.begin(), next->ids.end(), id) == next->ids.end()) {
            zero.emplace_back(id, Signal{0.0f, 0.0f, now});
            retired_.push_back(id);
        }
    retired_.erase(std::remove_if(retired_.begin(), retired_.end(),
                                  [&](SignalId id) {
                                      return std::find(next->ids.begin(), next->ids.end(), id) != next->ids.end();
                                  }),
                   retired_.end());
    model_ = std::move(next);
    const Model &m = *model_;
    LOG.info("pipeline %s: switched to the %s model %s (%s, input %s, %zu values)", name_.c_str(),
             kind_name(m.kind), m.path.filename().c_str(), m.backend.c_str(),
             shape_text(m.in_spec.shape).c_str(), m.values.size());
    info_["active"] = kind_name(m.kind);
    info_["model"] = m.path.filename().string();
    info_["backend"] = m.backend;
    info_["input"] = m.in_spec.shape;
    info_["outputs"] = m.values.size();
    info_["signals"] = m.ids.size();
    info_["error"] = "";
    if (!zero.empty())
        publish(zero);
}

void BabbleMonoFace::prepare(const Frame &f, float *input) { prepare(f, *model_, input); }

void BabbleMonoFace::prepare(const Frame &f, const Model &m, float *input) {
    const model::InputShape &shape = m.shape;
    // An ROI that is empty or does not fit selects the full image, as in the Baballonia ImageTransformer.
    img::View cur{f.data, f.width, f.height, f.stride};
    if (roi_.w && roi_.h && roi_.x + roi_.w <= f.width && roi_.y + roi_.h <= f.height)
        cur = {f.data + size_t(roi_.y) * f.stride + roi_.x, roi_.w, roi_.h, f.stride};
    const uint32_t w = std::min<uint32_t>(cur.width, kMaxSide), h = std::min<uint32_t>(cur.height, kMaxSide);
    cur.width = w;
    cur.height = h;
    // The USB source already applies the rotation and flips of each camera, so these are for special setups.
    if ((gain_ != 1.0f || flip_h_ || flip_v_ || quarter_turns_) && tmp_a_.size() < size_t(w) * h) {
        tmp_a_.resize(size_t(w) * h);
        tmp_b_.resize(size_t(w) * h);
    }

    if (gain_ != 1.0f) {   // The gain saturates and rounds as the OpenCV convertTo does.
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++)
                tmp_a_[size_t(y) * w + x] =
                    uint8_t(std::clamp(std::lround(cur.data[size_t(y) * cur.stride + x] * gain_), 0L, 255L));
        cur = {tmp_a_.data(), w, h, w};
    }
    if (flip_h_ || flip_v_) {
        uint8_t *dst = cur.data == tmp_a_.data() ? tmp_b_.data() : tmp_a_.data();
        if (flip_h_) {
            img::flip_horizontal(cur, {dst, w, h, w});
            cur = {dst, w, h, w};
        }
        if (flip_v_) {
            uint8_t *dst2 = cur.data == tmp_a_.data() ? tmp_b_.data() : tmp_a_.data();
            img::flip_vertical(cur, {dst2, w, h, w});
            cur = {dst2, w, h, w};
        }
    }
    if (quarter_turns_) {
        uint8_t *dst = cur.data == tmp_a_.data() ? tmp_b_.data() : tmp_a_.data();
        const bool swap_wh = quarter_turns_ % 2 == 1;
        img::Mut rotated{dst, swap_wh ? h : w, swap_wh ? w : h, swap_wh ? h : w};
        img::rotate(cur, rotated, quarter_turns_);
        cur = rotated;
    }
    const uint32_t ow = uint32_t(shape.width), oh = uint32_t(shape.height);
    small_.resize(size_t(ow) * oh);
    img::Mut small{small_.data(), ow, oh, ow};
    if (m.head) {   // Through the size of the takes that it learned from, so it sees the same images here.
        constexpr uint32_t t = face::kTakeSize;
        take_.resize(size_t(t) * t);
        img::resize_linear(cur, img::Mut{take_.data(), t, t, t});
        cur = {take_.data(), t, t, t};
    }
    img::resize_linear(cur, small);
    model::fill_input(small_.data(), ow, shape, m.spec, input);
}

std::vector<std::pair<SignalId, Signal>> BabbleMonoFace::neutral(uint64_t now) const {
    std::vector<std::pair<SignalId, Signal>> updates;
    if (model_)
        for (SignalId id : model_->ids)
            updates.emplace_back(id, Signal{0.0f, 0.0f, now});
    if (addon_)
        for (SignalId id : addon_->ids)
            updates.emplace_back(id, Signal{0.0f, 0.0f, now});
    return updates;
}

bool BabbleMonoFace::run_model(Model &m, const Frame &f, uint64_t capture_ns) {
    const uint64_t t0 = mono_ns();
    prepare(f, m, m.input.data());
    const uint64_t t1 = mono_ns();

    const TensorSpec &is = m.in_spec;
    void *in = m.input.data();
    if (is.dtype == DType::F16) {
        m.half_in.resize(is.elements());
        to_half(m.input.data(), m.half_in.data(), is.elements());
        in = m.half_in.data();
    } else if (is.dtype == DType::U8) {
        m.u8_in.resize(is.elements());
        for (size_t i = 0; i < m.u8_in.size(); i++)
            m.u8_in[i] = uint8_t(std::clamp(std::lround(m.input[i]), 0L, 255L));
        in = m.u8_in.data();
    }
    const auto outs = m.runner->outputs();
    TensorView iv[] = {{in, &is}};
    std::vector<TensorView> ov(outs.size());
    for (size_t i = 0; i < outs.size(); i++)
        ov[i] = {m.out_buf[i].data(), &outs[i]};
    if (!m.runner->run(iv, ov))
        return false;
    const TensorSpec &os = outs[m.out_index];
    const void *raw = m.out_buf[m.out_index].data();
    if (m.head) {
        m.head->apply(static_cast<const float *>(raw), m.values.data());
    } else if (os.dtype == DType::F16) {
        from_half(static_cast<const uint16_t *>(raw), m.values.data(), m.values.size());
    } else if (os.dtype == DType::U8) {
        const auto *u = static_cast<const uint8_t *>(raw);
        for (size_t i = 0; i < m.values.size(); i++)
            m.values[i] = float(u[i]);
    } else {
        std::copy_n(static_cast<const float *>(raw), m.values.size(), m.values.begin());
    }
    const uint64_t t2 = mono_ns();

    model::apply_outputs(m.spec, m.values.data(), m.values.size());
    if (m.filter) {
        const double dt = m.last_capture_ns && capture_ns > m.last_capture_ns
                              ? double(capture_ns - m.last_capture_ns) / 1e9
                              : 0.0;
        m.filter->apply(m.values, dt);
    }
    m.last_capture_ns = capture_ns;
    m.calibration->apply(m.values);

    preprocess_.add(t1 - t0);
    inference_.add(t2 - t1);
    return true;
}

void BabbleMonoFace::process(const StereoFrame &sf) {
    apply_pending();
    if (!sf.left)
        return;
    if (reset_pending_.exchange(false))
        for (Model *m : {model_.get(), addon_.get()})
            if (m) {
                if (m->filter)
                    m->filter->reset();
                m->calibration->reset();
                m->last_capture_ns = 0;
            }
    if (!run_model(*model_, *sf.left, sf.capture_ns))
        return;
    const bool addon_ok = addon_ && run_model(*addon_, *sf.left, sf.capture_ns);

    // Both models go out in one update, so no reader sees them mixed from two frames.
    std::vector<std::pair<SignalId, Signal>> updates;
    updates.reserve(model_->ids.size() + (addon_ ? addon_->ids.size() : 0));
    for (size_t k = 0; k < model_->ids.size(); k++)
        updates.emplace_back(model_->ids[k], Signal{model_->values[model_->id_index[k]], 1.0f, sf.capture_ns});
    if (addon_)
        for (size_t k = 0; k < addon_->ids.size(); k++)
            updates.emplace_back(addon_->ids[k], Signal{addon_ok ? addon_->values[addon_->id_index[k]] : 0.0f,
                                                        addon_ok ? 1.0f : 0.0f, sf.capture_ns});
    publish(updates);
}

}
