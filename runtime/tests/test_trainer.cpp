// The prompted recorder and the correction trainer, with a fast routine and synthetic frames and model outputs.

#include <doctest/doctest.h>

#include "core/clock.h"
#include "model/face_shapes.h"
#include "remap/remap.h"
#include "state/expression_state.h"
#include "train/trainer.h"

#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <set>
#include <thread>

using namespace babble;
using json = nlohmann::json;
using doctest::Approx;
namespace fs = std::filesystem;

TEST_CASE("training routine: the default routine is valid and the timeline gives the labels") {
    const train::Routine r = train::default_routine();
    REQUIRE(r.steps.size() > 20);
    std::set<std::string> ids, groups;
    for (const auto &s : r.steps) {
        CHECK(ids.insert(s.id).second);
        groups.insert(s.group);
        for (const auto &[shape, v] : s.targets)
            CHECK_MESSAGE((face::find_extra(shape) ||
                           std::find(face::kShapes.begin(), face::kShapes.end(), shape) != face::kShapes.end()), shape);
    }
    CHECK(groups.count("Tongue"));
    // The steps that "Record All" covers reach every shape; the optional ones add one-sided takes and extra shapes.
    std::set<std::string> covered, extra_covered;
    for (const auto &s : r.steps)
        for (const auto &[shape, v] : s.targets)
            if (v > 0)
                (s.optional ? extra_covered : covered).insert(shape);
    for (const auto &e : face::kExtraShapes)
        CHECK_MESSAGE(extra_covered.count(e.name), e.name);
    for (const char *shape : face::kShapes)
        CHECK_MESSAGE(covered.count(shape), shape);
    for (const auto &s : r.steps)
        CHECK_MESSAGE(s.optional == (s.id == "smile_left" || s.id == "smile_right" || s.id == "frown_left" ||
                                     s.id == "frown_right" || s.id == "tongue_follow_wide" || s.group == "More shapes"), s.id);
    std::string err;
    const auto back = train::routine_from_json(train::to_json(r), &err);
    REQUIRE_MESSAGE(back, err);
    CHECK(back->steps.size() == r.steps.size());
    CHECK(train::to_json(*back) == train::to_json(r));
    CHECK_FALSE(train::routine_from_json(json{{"steps", {{{"id", "x"}, {"targets", {{"notAShape", 1}}}}}}}));
    CHECK_FALSE(train::routine_from_json(json{{"steps", {{{"id", "Bad Id"}}}}}));

    const train::Step &s = r.steps[1];
    CHECK_FALSE(train::step_label(r, s, -0.1));
    CHECK(*train::step_label(r, s, r.relax_s / 2) == 0.0f);
    CHECK(*train::step_label(r, s, r.relax_s + r.ramp_s / 2) == Approx(0.5f));
    CHECK(*train::step_label(r, s, r.relax_s + r.ramp_s + s.hold_s / 2) == 1.0f);
    CHECK_FALSE(train::step_label(r, s, r.step_duration(s) + 0.01));
}

namespace {

// A recording set folder (in sets/, or directly in training/ like older runtimes) with a very short routine: two
// steps of about 0.5 s.
std::string fast_session(const fs::path &data, const std::string &name = "session-test", bool old_layout = false) {
    const fs::path dir = old_layout ? data / "training" / name : data / "training" / "sets" / name;
    fs::create_directories(dir);
    train::Routine r;
    r.name = "fast";   // Opening a set of the "face" routine adds the default steps.
    r.prep_s = 0.05;
    r.relax_s = 0.08;
    r.ramp_s = 0.1;
    r.release_s = 0.08;
    r.steps = {train::Step{"jaw_open", "Jaw open", "Open", {{"jawOpen", 1}}, 0.25, "Jaw"},
               train::Step{"smile", "Smile", "Smile", {{"mouthSmileLeft", 1}, {"mouthSmileRight", 1}}, 0.25, "Mouth"}};
    json shapes = json::array();
    for (const char *s : face::kShapes)
        shapes.push_back(s);
    std::ofstream(dir / "session.json")
        << json{{"name", name}, {"created", 1000.0}, {"routine", train::to_json(r)}, {"shapes", shapes},
                {"image", {{"width", 128}, {"height", 128}}}};
    return name;
}

// The fake face camera and face model: the model reaches `gain` of each prompted expression.
struct FakeFace {
    ExpressionState raw;
    std::vector<SignalId> ids;
    std::vector<uint8_t> px = std::vector<uint8_t>(64 * 64, 80);
    std::shared_ptr<Frame> frame = std::make_shared<Frame>();
    FakeFace() {
        for (const char *s : face::kShapes)
            ids.push_back(raw.add_signal(s));
        frame->width = frame->height = frame->stride = 64;
        frame->data = px.data();
        frame->size = px.size();
    }
    bool run_until_idle(train::Trainer &t, double gain, int max_ms = 5000) {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(max_ms)) {
            const train::Status st = t.status();
            if (st.phase == train::Status::Phase::Idle)
                return true;
            std::vector<std::pair<SignalId, Signal>> v;
            for (size_t i = 0; i < ids.size(); i++) {
                float target = 0;
                for (const auto &s : t.routine().steps)
                    if (s.id == st.step_id && s.targets.count(face::kShapes[i]))
                        target = s.targets.at(face::kShapes[i]);
                v.push_back({ids[i], Signal{float(gain * st.label * target) + 0.05f, 1, mono_ns()}});
            }
            raw.update(v);
            std::fill(px.begin(), px.end(), uint8_t(80 + 100 * st.label));
            StereoFrame sf;
            sf.left = frame;
            t.offer_frames("face", sf);
            t.tick(mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    }
};

fs::path temp_data(const char *tag) {
    const fs::path data = fs::temp_directory_path() / (std::string("babble-train-") + tag + "-" + std::to_string(getpid()));
    fs::remove_all(data);
    return data;
}

}

TEST_CASE("training: per-step takes, redo of one step, stop, forget and the correction") {
    const fs::path data = fs::temp_directory_path() / ("babble-train-test-" + std::to_string(getpid()));
    fs::remove_all(data);
    const std::string name = fast_session(data);

    ExpressionState raw;
    std::vector<SignalId> ids;
    for (const char *s : face::kShapes)
        ids.push_back(raw.add_signal(s));
    train::TrainerDeps deps;
    deps.raw = &raw;
    deps.data_dir = data;
    deps.speak = false;
    deps.python = "";   // No CNN here.
    train::Trainer t(deps);
    REQUIRE(t.open_set(name));
    REQUIRE(t.routine().steps.size() == 2);

    // A 64x64 face camera frame, and a "model" that only reaches half of each expression.
    std::vector<uint8_t> px(64 * 64, 80);
    auto frame = std::make_shared<Frame>();
    frame->width = frame->height = frame->stride = 64;
    frame->data = px.data();
    frame->size = px.size();
    const auto run_until_idle = [&](double model_gain, int max_ms = 5000) {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(max_ms)) {
            const train::Status st = t.status();
            if (st.phase == train::Status::Phase::Idle)
                return true;
            std::vector<std::pair<SignalId, Signal>> v;
            for (size_t i = 0; i < ids.size(); i++) {
                float target = 0;
                for (const auto &s : t.routine().steps)
                    if (s.id == st.step_id && s.targets.count(face::kShapes[i]))
                        target = s.targets.at(face::kShapes[i]);
                v.push_back({ids[i], Signal{float(model_gain * st.label * target) + 0.05f, 1, mono_ns()}});
            }
            raw.update(v);
            std::fill(px.begin(), px.end(), uint8_t(80 + 100 * st.label));
            StereoFrame sf;
            sf.left = frame;
            t.offer_frames("face", sf);
            t.offer_frames("eye", sf);   // Other sources are ignored.
            t.tick(mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };

    std::string err;
    CHECK_FALSE(t.record({"nope"}, &err));
    REQUIRE(t.record_all(&err));
    CHECK_FALSE(t.record_all(&err));   // Already recording.
    REQUIRE(run_until_idle(0.5));
    train::Status st = t.status();
    REQUIRE(st.steps.size() == 2);
    for (const auto &s : st.steps) {
        CHECK_MESSAGE(s.recorded, s.id);
        CHECK(s.samples > 20);
        CHECK(s.quality > 0.8f);   // The model follows the prompts (only weaker).
    }
    const fs::path dir = data / "training" / "sets" / name;
    REQUIRE(fs::exists(dir / "step_jaw_open.bin"));
    REQUIRE(fs::exists(dir / "step_smile.bin"));
    const auto smile_time = fs::last_write_time(dir / "step_smile.bin");
    const auto jaw_size = fs::file_size(dir / "step_jaw_open.bin");
    CHECK(jaw_size == 24 + st.steps[0].samples * (8 + (63 + 45) * 4 + 224 * 224));

    // Redo only the jaw step: the smile take stays as it was.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(t.record({"jaw_open"}, &err));
    REQUIRE(run_until_idle(0.5));
    CHECK(fs::last_write_time(dir / "step_smile.bin") == smile_time);
    CHECK(t.status().steps[0].recorded);

    // A stopped take keeps the earlier one.
    REQUIRE(t.record({"smile"}, &err));
    t.stop_recording();
    CHECK(t.status().phase == train::Status::Phase::Idle);
    CHECK(fs::last_write_time(dir / "step_smile.bin") == smile_time);
    CHECK_FALSE(fs::exists(dir / "step_smile.bin.tmp"));
    CHECK(t.record_missing(&err) == false);   // Nothing is missing.

    // The correction learns that the model reaches only half: corrected = about 2 x (base - 0.05).
    const auto trained = t.train_correction(&err);
    REQUIRE_MESSAGE(trained, err);
    const json *corr = &trained->correction;
    CHECK(fs::exists(data / "training" / "models" / trained->id / "correction.json"));
    CHECK(fs::exists(data / "training" / "models" / trained->id / "model.json"));
    CHECK(t.status().correction_ready);
    CHECK(t.status().correction_error < 0.05f);
    const auto fc = remap::face_correction_from_json(*corr);
    REQUIRE(fc);
    CHECK(fc->model == trained->id);
    CHECK(fc->session == name);
    CHECK(fc->outputs == std::vector<std::string>{"jawOpen", "mouthSmileLeft", "mouthSmileRight"});
    remap::Engine e;
    remap::Profile p;
    p.correction = *fc;
    e.set_profile(p);
    ExpressionState::Snapshot snap;
    for (const char *s : face::kShapes) {
        snap.names.push_back(s);
        snap.signals.push_back(Signal{std::string(s) == "jawOpen" ? 0.3f : 0.05f, 1, 1});
    }
    std::vector<remap::Engine::Output> out;
    e.process(snap, 1, out);
    for (const auto &o : out)
        if (o.name == "jawOpen")
            CHECK(o.mapped.value == Approx(0.5f).epsilon(0.1));   // 2 x (0.3 - 0.05)
        else if (o.name == "tongueOut")
            CHECK(o.mapped.value == Approx(0.05f));               // Not an output: unchanged.

    // The CNN needs Python.
    CHECK_FALSE(t.status().cnn_available);
    CHECK_FALSE(t.train_cnn(0, &err));

    CHECK(t.forget("smile"));
    CHECK_FALSE(t.status().steps[1].recorded);
    CHECK_FALSE(fs::exists(dir / "step_smile.bin"));
    // Without a smile take, the correction must leave the smile shapes alone instead of learning "always 0".
    const auto jaw_only = t.train_correction(&err);
    REQUIRE_MESSAGE(jaw_only, err);
    CHECK(jaw_only->correction["outputs"] == json{"jawOpen"});
    // Each run is a new model in the library; the earlier one is kept.
    CHECK(jaw_only->id != trained->id);
    CHECK(t.models().size() == 2);
    CHECK(t.models().front().id == jaw_only->id);   // Newest first.
    CHECK(t.latest_model("correction") == jaw_only->id);
    REQUIRE(t.record_missing(&err));   // Now smile is missing.
    t.stop_recording();
    fs::remove_all(data);
}

TEST_CASE("training: the dot step labels the tongue by the dot, and split shapes follow their base shape") {
    const train::Routine r = train::default_routine();
    const auto step = [&](const char *id) {
        return *std::find_if(r.steps.begin(), r.steps.end(), [&](const train::Step &s) { return s.id == id; });
    };
    const auto value = [&](const std::vector<float> &v, const std::string &name) {
        for (size_t i = 0; i < face::kShapes.size(); i++)
            if (name == face::kShapes[i])
                return v[i];
        for (size_t i = 0; i < face::kExtraShapes.size(); i++)
            if (name == face::kExtraShapes[i].name)
                return v[face::kShapes.size() + i];
        return -1.0f;
    };
    std::vector<float> v(train::kLabelCount);
    CHECK_FALSE(train::dot_at(r, step("tongue_up"), 5));
    for (const char *id : {"tongue_follow", "tongue_follow_wide"}) {
        const train::Step s = step(id);
        std::set<int> octants;
        train::Dot last{};
        for (double t = 0; t < r.step_duration(s); t += 0.02) {
            const auto d = train::dot_at(r, s, t);
            REQUIRE(d);
            CHECK(std::hypot(d->x, d->y) <= 1.001);
            CHECK(std::hypot(d->x - last.x, d->y - last.y) < 0.03);   // It never jumps (at most 1.5 radii per second).
            last = *d;
            if (std::hypot(d->x, d->y) > 0.8)
                octants.insert(int(std::floor((std::atan2(d->y, d->x) + M_PI) / (M_PI / 4)) + 8) % 8);
            // The labels are those of the dot a moment ago, and never both sides at once.
            train::step_values(r, s, t, v.data());
            const auto lag = train::dot_at(r, s, t - 0.3);
            const float label = *train::step_label(r, s, t);
            CHECK(value(v, "tongueRight") - value(v, "tongueLeft") == Approx(label * lag->x));
            CHECK(value(v, "tongueUp") - value(v, "tongueDown") == Approx(label * lag->y));
            CHECK(value(v, "tongueLeft") * value(v, "tongueRight") == 0.0f);
            CHECK(value(v, "tongueOut") == label);
        }
        CHECK(octants.size() == 8);
    }
    const double hold = r.relax_s + r.ramp_s + 0.5;
    train::step_values(r, step("funnel"), hold, v.data());
    CHECK(value(v, "mouthFunnel") == 1.0f);
    CHECK(value(v, "lipFunnelUpper") == 1.0f);
    CHECK(value(v, "lipFunnelLower") == 1.0f);
    CHECK(value(v, "mouthTightenerLeft") == 0.0f);
    train::step_values(r, step("funnel_upper"), hold, v.data());
    CHECK(value(v, "mouthFunnel") == 0.5f);
    CHECK(value(v, "lipFunnelUpper") == 1.0f);
    CHECK(value(v, "lipFunnelLower") == 0.0f);
}

TEST_CASE("training: takes of older runtimes still train a correction, and add-on models live in the library") {
    const fs::path data = temp_data("addon");
    const std::string name = fast_session(data);
    const fs::path dir = data / "training" / "sets" / name;
    {   // A take in the older format: 45 labels, 128 x 128 images. The base value is half the label.
        std::ofstream f(dir / "step_jaw_open.bin", std::ios::binary);
        f.write("BBLTRN01", 8);
        const uint32_t wh[2] = {128, 128};
        f.write(reinterpret_cast<const char *>(wh), 8);
        const std::vector<char> img(128 * 128);
        for (uint64_t i = 0; i < 200; i++) {
            float label[45] = {}, base[45] = {};
            label[4] = float(i % 100) / 99;   // jawOpen
            base[4] = label[4] / 2;
            f.write(reinterpret_cast<const char *>(&i), 8);
            f.write(reinterpret_cast<const char *>(label), sizeof(label));
            f.write(reinterpret_cast<const char *>(base), sizeof(base));
            f.write(img.data(), std::streamsize(img.size()));
        }
        std::ofstream(dir / "step_jaw_open.json") << json{{"id", "jaw_open"}, {"samples", 200}};
    }
    const fs::path lib = data / "training" / "models" / "a-1";
    fs::create_directories(lib);
    std::ofstream(lib / "personal.onnx") << "onnx";
    std::ofstream(lib / "personal.json") << "{}";
    std::ofstream(lib / "model.json") << json{{"id", "a-1"}, {"name", "My add-on"}, {"kind", "addon"}, {"set", name},
                                              {"created", 5.0}, {"shapes", {"tongueUp", "jawClench"}}};
    std::string addon;
    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.models_dir = data / "installed";
    deps.speak = false;
    deps.addon_model = [&] { return addon; };
    train::Trainer t(deps);
    REQUIRE(t.open_set(name));
    std::string err;
    const auto trained = t.train_correction(&err);
    REQUIRE_MESSAGE(trained, err);
    CHECK(t.status().correction_error < 0.03f);
    // The set describes the new take format now.
    json session = json::parse(std::ifstream(dir / "session.json"));
    CHECK(session["shapes"].size() == train::kLabelCount);
    CHECK(session["image"]["width"] == train::kImageSize);
    CHECK(session["extra_base"]["lipFunnelUpper"] == "mouthFunnel");

    CHECK(t.latest_model("addon") == "a-1");
    CHECK(t.status().cnn_model == "a-1");
    REQUIRE(t.model("a-1"));
    CHECK(t.model("a-1")->shapes == std::vector<std::string>{"tongueUp", "jawClench"});
    const auto file = t.install_model("a-1", &err);
    REQUIRE_MESSAGE(file, err);
    CHECK(*file == "addon-a-1.onnx");
    CHECK(fs::exists(deps.models_dir / "addon-a-1.json"));
    addon = *file;
    t.tick(mono_ns());
    CHECK(t.status().active_addon == "a-1");
    CHECK(t.status().active_personal.empty());
    addon.clear();
    t.tick(mono_ns());
    CHECK(t.status().active_addon.empty());
    CHECK(t.delete_model("a-1", &err));
    CHECK_FALSE(fs::exists(deps.models_dir / "addon-a-1.onnx"));
    fs::remove_all(data);
}

TEST_CASE("training: PyTorch installs from the Train page when it is missing") {
    const fs::path data = temp_data("pytorch");
    const fs::path scripts = data / "scripts";
    fs::create_directories(scripts);
    std::ofstream(scripts / "train_face.py") << "";
    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.script = scripts / "train_face.py";
    deps.python = "/nonexistent/python";
    deps.speak = false;
    const auto wait = [](train::Trainer &t, auto done) {
        for (int i = 0; i < 1000 && !done(t.status()); i++) {
            t.tick(mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return done(t.status());
    };
    const auto write_script = [&](const std::string &body) {
        std::ofstream(scripts / "install_pytorch.sh") << body;
    };
    std::string err;
    train::Trainer t(deps);
    CHECK_FALSE(t.status().cnn_available);
    CHECK_FALSE(t.status().setup_available);   // No installer script.
    CHECK_FALSE(t.install_pytorch(&err));

    write_script("echo 'Downloading (1/3)'\necho 'The download failed'\nexit 1\n");
    CHECK(t.status().setup_available);
    REQUIRE_MESSAGE(t.install_pytorch(&err), err);
    CHECK(t.status().setup_running);
    CHECK_FALSE(t.install_pytorch(&err));   // Only one at a time.
    REQUIRE(wait(t, [](const train::Status &s) { return !s.setup_running; }));
    CHECK(t.status().message == "PyTorch was not installed: The download failed");
    CHECK(t.status().setup_text == "The download failed");
    CHECK(t.status().setup_available);

    write_script("echo 'Downloading (1/3)'\nexec sleep 60\n");
    REQUIRE(t.install_pytorch(&err));
    REQUIRE(wait(t, [](const train::Status &s) { return s.setup_text == "Downloading (1/3)"; }));
    t.cancel_pytorch();
    CHECK_FALSE(t.status().setup_running);

    write_script("mkdir -p \"$1/venv/bin\"\ntouch \"$1/venv/bin/python\" \"$1/ok\"\necho 'PyTorch is installed'\n");
    REQUIRE(t.install_pytorch(&err));
    REQUIRE(wait(t, [](const train::Status &s) { return !s.setup_running; }));
    CHECK(t.status().cnn_available);
    CHECK_FALSE(t.status().setup_available);
    CHECK_FALSE(t.install_pytorch(&err));

    // A build that cannot run ONNX models offers neither training nor the download.
    deps.no_models = "no ONNX Runtime";
    fs::remove(data / "pytorch" / "ok");
    train::Trainer none(deps);
    CHECK_FALSE(none.status().cnn_available);
    CHECK_FALSE(none.status().setup_available);
    CHECK(none.status().cnn_unavailable.find("no ONNX Runtime") != std::string::npos);
    fs::remove_all(data);
}

TEST_CASE("training: a configured Python without PyTorch does not hide the installer") {
    const fs::path data = temp_data("oldpython");
    const std::string name = fast_session(data);
    std::ofstream(data / "train_face.py") << "";
    std::ofstream(data / "install_pytorch.sh") << "";
    FakeFace face;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.script = data / "train_face.py";
    deps.python = (data / "python").string();
    deps.speak = false;
    const auto write_python = [&](const std::string &body) {
        std::ofstream(deps.python) << "#!/bin/sh\n" << body;
        fs::permissions(deps.python, fs::perms::owner_all);
    };
    write_python("exit 1\n");   // find_spec() finds no torch.
    {
        train::Trainer t(deps);
        CHECK_FALSE(t.status().cnn_available);
        CHECK(t.status().setup_available);
    }
    // With torch it is used. When the trainer crashes, the message has the last line of its error output.
    write_python("[ \"$1\" = -c ] && exit 0\necho 'Traceback' >&2\necho 'ImportError: broken torch' >&2\nexit 1\n");
    train::Trainer t(deps);
    CHECK(t.status().cnn_available);
    CHECK_FALSE(t.status().setup_available);
    REQUIRE(t.open_set(name));
    REQUIRE(t.record({"smile"}));
    REQUIRE(face.run_until_idle(t, 0.5));
    std::string err;
    REQUIRE_MESSAGE(t.train_cnn(0, &err), err);
    for (int i = 0; i < 1000 && t.status().cnn_running; i++) {
        t.tick(mono_ns());
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(t.status().message == "Model training failed: ImportError: broken torch");
    fs::remove_all(data);
}

TEST_CASE("training: the trainer runs on the fast CPUs, and on the slow ones while the headset is worn") {
    if (std::thread::hardware_concurrency() < 2)
        return;
    const fs::path data = temp_data("cpus");
    const std::string name = fast_session(data);
    std::ofstream(data / "train_face.py") << "";
    FakeFace face;
    bool worn = false;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.script = data / "train_face.py";
    deps.python = (data / "python").string();
    deps.speak = false;
    deps.cpus = {1};
    deps.cpus_worn = {0};
    deps.worn = [&] { return worn; };
    std::ofstream(deps.python) << "#!/bin/sh\n[ \"$1\" = -c ] && exit 0\nwhile :; do grep Cpus_allowed_list "
                                  "/proc/$$/status > '" << (data / "now").string() << "'; sleep 0.05; done\n";
    fs::permissions(deps.python, fs::perms::owner_all);
    train::Trainer t(deps);
    REQUIRE(t.open_set(name));
    REQUIRE(t.record({"smile"}));
    REQUIRE(face.run_until_idle(t, 0.5));
    std::string err;
    REQUIRE_MESSAGE(t.train_cnn(0, &err), err);
    const auto runs_on = [&](const std::string &cpu) {
        for (int i = 0; i < 600; i++) {
            t.tick(mono_ns());
            std::ifstream f(data / "now");
            std::string key, value;
            if (f >> key >> value && value == cpu)
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return false;
    };
    CHECK(runs_on("1"));
    worn = true;
    CHECK(runs_on("0"));
    worn = false;
    CHECK(runs_on("1"));
    t.cancel_cnn();
    fs::remove_all(data);
}

TEST_CASE("training: a retrained model replaces the one in use only if that came from the same set") {
    const fs::path data = temp_data("replace");
    fast_session(data, "one");
    fast_session(data, "two");
    std::ofstream(data / "train_face.py") << "";
    FakeFace face;
    std::string addon;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.models_dir = data / "installed";
    deps.script = data / "train_face.py";
    deps.python = (data / "python").string();
    deps.speak = false;
    deps.addon_model = [&] { return addon; };
    // A stand-in trainer that writes a model into the folder after --out.
    std::ofstream(deps.python) << "#!/bin/sh\n[ \"$1\" = -c ] && exit 0\nwhile [ \"$1\" != --out ]; do shift; done\n"
                                  "echo x > \"$2/personal.onnx\"; echo '{}' > \"$2/personal.json\"\n";
    fs::permissions(deps.python, fs::perms::owner_all);
    train::Trainer t(deps);
    std::string err;
    for (const char *set : {"one", "two"}) {
        REQUIRE(t.open_set(set));
        REQUIRE(t.record_all());
        REQUIRE(face.run_until_idle(t, 0.5));
    }
    const auto train_addon = [&] {
        REQUIRE_MESSAGE(t.train_cnn(0, &err), err);
        for (int i = 0; i < 1000 && t.status().cnn_running; i++) {
            t.tick(mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE_FALSE(t.status().cnn_running);
        return t.latest_model("addon");
    };
    // None is in use: the new one stays off.
    const std::string first = train_addon();
    REQUIRE_FALSE(first.empty());
    CHECK(t.take_replacement_addon().empty());
    // The first one is in use: the next one of the same set replaces it, once.
    const auto file = t.install_model(first, &err);
    REQUIRE_MESSAGE(file, err);
    addon = *file;
    const std::string second = train_addon();
    CHECK(second != first);
    CHECK(t.take_replacement_addon() == second);
    CHECK(t.take_replacement_addon().empty());
    // Training another set leaves it alone.
    REQUIRE(t.open_set("one"));
    train_addon();
    CHECK(t.take_replacement_addon().empty());

    // The same rule for a correction.
    const auto c = t.train_correction(&err);
    REQUIRE_MESSAGE(c, err);
    CHECK_FALSE(t.set_in_use("correction"));
    t.set_correction_active(true, c->id);
    CHECK(t.set_in_use("correction"));
    REQUIRE(t.open_set("two"));
    CHECK_FALSE(t.set_in_use("correction"));
    t.set_correction_active(false, "");
    REQUIRE(t.open_set("one"));
    CHECK_FALSE(t.set_in_use("correction"));
    fs::remove_all(data);
}

TEST_CASE("training: a wave step labels the jaw by the bar, down and up again") {
    const train::Routine r = train::default_routine();
    const auto s = *std::find_if(r.steps.begin(), r.steps.end(), [](const auto &x) { return x.id == "jaw_wave"; });
    CHECK_FALSE(train::dot_at(r, s, 5));
    std::vector<float> v(train::kLabelCount);
    const double hold = r.relax_s + r.ramp_s;
    const size_t jaw = std::find(face::kShapes.begin(), face::kShapes.end(), std::string("jawOpen")) - face::kShapes.begin();
    const size_t out = std::find(face::kShapes.begin(), face::kShapes.end(), std::string("tongueOut")) - face::kShapes.begin();
    CHECK(*train::step_label(r, s, hold + 0.001) == Approx(1).epsilon(0.01));
    CHECK(*train::step_label(r, s, hold + 2) == Approx(0).epsilon(0.01));
    CHECK(*train::step_label(r, s, hold + 4) == Approx(1).epsilon(0.01));
    CHECK(*train::step_label(r, s, hold + s.hold_s - 0.001) == Approx(1).epsilon(0.01));
    float last = 0;
    for (double t = 0; t < r.step_duration(s); t += 0.02) {
        train::step_values(r, s, t, v.data());
        CHECK(std::fabs(v[jaw] - last) < 0.05f);   // It never jumps.
        CHECK(v[out] == 0.0f);
        last = v[jaw];
    }
    train::step_values(r, s, hold + 2.3, v.data());   // The face is a moment behind the bar.
    CHECK(v[jaw] < 0.01f);
}

TEST_CASE("training: a take to the wrong side is reported") {
    const fs::path data = temp_data("side");
    const std::string name = fast_session(data);
    {
        std::ifstream in(data / "training" / "sets" / name / "session.json");
        json j = json::parse(in);
        j["routine"]["steps"].push_back({{"id", "tongue_left"}, {"targets", {{"tongueLeft", 1}, {"tongueOut", 1}}}, {"hold_s", 0.3}});
        j["routine"]["steps"].push_back({{"id", "tongue_right"}, {"targets", {{"tongueRight", 1}, {"tongueOut", 1}}}, {"hold_s", 0.3}});
        std::ofstream(data / "training" / "sets" / name / "session.json") << j;
    }
    FakeFace face;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    const auto step = [](const train::Trainer &t, const std::string &id) {
        for (const auto &s : t.status().steps)
            if (s.id == id)
                return s;
        return train::StepStatus{};
    };
    {
        train::Trainer t(deps);
        REQUIRE(t.open_set(name));
        REQUIRE(t.record({"tongue_left", "smile"}));
        REQUIRE(face.run_until_idle(t, 0.8));
        CHECK(step(t, "tongue_left").recorded);
        CHECK_FALSE(step(t, "tongue_left").other_side);
        CHECK(t.status().message == "Recording done");
        // The face goes left while the step asks for right.
        std::swap(face.ids[std::find(face::kShapes.begin(), face::kShapes.end(), std::string("tongueLeft")) - face::kShapes.begin()],
                  face.ids[std::find(face::kShapes.begin(), face::kShapes.end(), std::string("tongueRight")) - face::kShapes.begin()]);
        REQUIRE(t.record({"tongue_right", "smile"}));
        REQUIRE(face.run_until_idle(t, 0.8));
        CHECK(step(t, "tongue_right").other_side);
        CHECK_FALSE(step(t, "smile").other_side);   // Both sides alike: no side to get wrong.
        CHECK(t.status().message.find("other side") != std::string::npos);
    }
    train::Trainer t(deps);   // It is saved with the take.
    REQUIRE(t.open_set(name));
    CHECK(step(t, "tongue_right").other_side);
    fs::remove_all(data);
}

TEST_CASE("training: skip goes on with the next step and keeps the earlier take") {
    const fs::path data = temp_data("skip");
    const std::string name = fast_session(data);
    const fs::path dir = data / "training" / "sets" / name;
    FakeFace face;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    train::Trainer t(deps);
    REQUIRE(t.open_set(name));
    t.skip_step();   // Nothing records: no effect.
    CHECK(t.status().phase == train::Status::Phase::Idle);
    REQUIRE(t.record_all());
    CHECK(t.status().step_id == "jaw_open");
    t.skip_step();
    CHECK(t.status().step_id == "smile");
    CHECK(t.status().queue_pos == 2);
    REQUIRE(face.run_until_idle(t, 0.5));
    CHECK_FALSE(t.status().steps[0].recorded);
    REQUIRE(t.status().steps[1].recorded);
    CHECK_FALSE(fs::exists(dir / "step_jaw_open.bin.tmp"));
    // Skipping the last step ends the recording, and its take from before stays.
    const auto before = fs::last_write_time(dir / "step_smile.bin");
    REQUIRE(t.record({"smile"}));
    t.skip_step();
    CHECK(t.status().phase == train::Status::Phase::Idle);
    CHECK(t.status().steps[1].recorded);
    CHECK(fs::last_write_time(dir / "step_smile.bin") == before);
    fs::remove_all(data);
}

TEST_CASE("training: a two-sided take keeps the left/right difference of the built-in model") {
    const fs::path data = temp_data("sides");
    const std::string name = fast_session(data);
    FakeFace face;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    train::Trainer t(deps);
    REQUIRE(t.open_set(name));
    REQUIRE(t.record_all());
    REQUIRE(face.run_until_idle(t, 0.5));   // The model gives 0.05 at rest and 0.55 at full strength, on both sides.
    std::string err;
    const auto trained = t.train_correction(&err);
    REQUIRE_MESSAGE(trained, err);
    const auto fc = remap::face_correction_from_json(trained->correction);
    REQUIRE(fc);
    remap::Profile p;
    p.correction = *fc;
    const auto smile = [&](float left, float right) {
        remap::Engine e;
        e.set_profile(p);
        ExpressionState::Snapshot snap;
        for (const char *s : face::kShapes) {
            const std::string n = s;
            snap.names.push_back(n);
            snap.signals.push_back(Signal{n == "mouthSmileLeft" ? left : n == "mouthSmileRight" ? right : 0.05f, 1, 1});
        }
        std::vector<remap::Engine::Output> out;
        e.process(snap, 1, out);
        std::pair<float, float> r{-1.0f, -1.0f};
        for (const auto &o : out)
            if (o.name == "mouthSmileLeft")
                r.first = o.mapped.value;
            else if (o.name == "mouthSmileRight")
                r.second = o.mapped.value;
        return r;
    };
    const auto even = smile(0.55f, 0.55f), rest = smile(0.05f, 0.05f), left = smile(0.55f, 0.05f), right = smile(0.05f, 0.55f);
    CHECK(even.first > 0.85f);
    CHECK(even.second == Approx(even.first).epsilon(0.02));
    CHECK(rest.first < 0.1f);
    CHECK(rest.second < 0.1f);
    CHECK(left.first > 0.8f);
    CHECK(left.second < 0.15f);
    CHECK(right.first < 0.15f);
    CHECK(right.second > 0.8f);
    fs::remove_all(data);
}

TEST_CASE("training sets: a set of an older runtime gets the new steps and keeps its takes") {
    const fs::path data = temp_data("upgrade");
    const std::string name = fast_session(data);
    const fs::path dir = data / "training" / "sets" / name;
    json j = json::parse(std::ifstream(dir / "session.json"));
    j["routine"]["name"] = "face";
    j["routine"]["steps"].push_back({{"id", "my_step"}, {"targets", {{"jawOpen", 1}}}});
    for (auto &s : j["routine"]["steps"])
        s.erase("optional");
    std::ofstream(dir / "session.json") << j;
    std::ofstream(dir / "step_jaw_open.bin") << "take";
    std::ofstream(dir / "step_jaw_open.json") << json{{"samples", 5}};
    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.speak = false;
    train::Trainer t(deps);
    REQUIRE(t.open_set(name));
    const auto steps = t.status().steps;
    CHECK(steps.size() == train::default_routine().steps.size() + 1);
    const auto find = [&](const char *id) {
        return *std::find_if(steps.begin(), steps.end(), [&](const auto &s) { return s.id == id; });
    };
    CHECK(find("jaw_open").recorded);
    CHECK(find("my_step").id == "my_step");
    CHECK(find("frown_left").optional);
    CHECK_FALSE(find("tongue_roll").optional);
    CHECK(t.routine().prep_s == Approx(0.05));   // Its times stay.
    // The file has the new routine too (the trainer script reads it), and nothing else changed.
    const json after = json::parse(std::ifstream(dir / "session.json"));
    CHECK(after["routine"] == train::to_json(t.routine()));
    CHECK(after["created"] == j["created"]);
    CHECK(after["shapes"].size() == train::kLabelCount);   // The new takes have the extra shapes too.
    // "Record all" leaves the optional steps out.
    REQUIRE(t.record_all());
    CHECK(t.status().queue_len ==
          size_t(std::count_if(steps.begin(), steps.end(), [](const auto &x) { return !x.optional; })));
    t.stop_recording();
    fs::remove_all(data);
}

TEST_CASE("training sets: default set, new, copy, rename, delete, and the set that was open last") {
    const fs::path data = temp_data("sets");
    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.speak = false;
    {
        train::Trainer t(deps);
        std::string err;
        REQUIRE(t.open_set("", &err));   // Nothing yet: the default set is made.
        CHECK(t.status().set == "default");
        CHECK(fs::exists(data / "training" / "sets" / "default" / "session.json"));
        CHECK(t.sets() == std::vector<std::string>{"default"});

        // A take in the default set (written by hand: the recorder is tested above).
        const fs::path def = data / "training" / "sets" / "default";
        std::ofstream(def / "step_neutral.bin") << "x";
        std::ofstream(def / "step_neutral.json") << json{{"id", "neutral"}, {"samples", 42}, {"recorded_at", 5.0}};
        REQUIRE(t.open_set("default", &err));
        CHECK(t.status().steps[0].recorded);

        // Save a copy: the takes are copied, the default set stays open.
        REQUIRE_MESSAGE(t.copy_set("Evening light", &err), err);
        CHECK(t.status().set == "default");
        CHECK(fs::exists(data / "training" / "sets" / "Evening light" / "step_neutral.bin"));
        CHECK_FALSE(t.copy_set("Evening light", &err));   // Exists.
        CHECK_FALSE(t.copy_set("../escape", &err));
        CHECK_FALSE(t.copy_set(".hidden", &err));
        REQUIRE(t.copy_set("", &err));   // A dated name.
        CHECK(t.sets().size() == 3);
        CHECK(t.sets().front() == "default");
        const auto st = t.status();
        const auto it = std::find_if(st.sets.begin(), st.sets.end(), [](auto &s) { return s.name == "Evening light"; });
        REQUIRE(it != st.sets.end());
        CHECK(it->steps == 1);
        CHECK(it->samples == 42);

        // The default set keeps its name and cannot be deleted.
        CHECK_FALSE(t.rename_set("other", &err));
        CHECK_FALSE(t.delete_set("default", &err));

        // A new set opens empty; rename it; it is remembered as the open set.
        REQUIRE(t.create_set("tongue", &err));
        CHECK(t.status().set == "tongue");
        CHECK_FALSE(t.status().steps[0].recorded);
        CHECK_FALSE(t.rename_set("default", &err));
        REQUIRE(t.rename_set("tongue v2", &err));
        CHECK(t.status().set == "tongue v2");
        CHECK_FALSE(fs::exists(data / "training" / "sets" / "tongue"));
    }
    {
        train::Trainer t(deps);
        REQUIRE(t.open_set(""));
        CHECK(t.status().set == "tongue v2");
        // Deleting the open set opens the default set.
        std::string err;
        REQUIRE(t.delete_set("tongue v2", &err));
        CHECK(t.status().set == "default");
        CHECK(t.status().steps[0].recorded);
        CHECK_FALSE(t.delete_set("tongue v2", &err));
    }
    fs::remove_all(data);
}

TEST_CASE("training library: a correction learns only from takes of the built-in model") {
    const fs::path data = temp_data("library");
    fast_session(data, "mixed");
    FakeFace face;
    std::string base = "builtin:face.pte";
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    deps.models_dir = data / "installed";
    deps.base_model = [&base] { return base; };
    train::Trainer t(deps);
    REQUIRE(t.open_set("mixed"));
    std::string err;

    // jaw_open with the built-in model, smile with a personal model.
    REQUIRE(t.record({"jaw_open"}, &err));
    REQUIRE(face.run_until_idle(t, 0.5));
    base = "custom:personal-p-1.onnx";
    REQUIRE(t.record({"smile"}, &err));
    REQUIRE(face.run_until_idle(t, 0.5));
    const auto st = t.status();
    CHECK(st.steps[0].base_model == "builtin:face.pte");
    CHECK(st.steps[1].base_model == "custom:personal-p-1.onnx");

    // Only the jaw take (built-in model) is used, whichever model runs now.
    const auto a = t.train_correction(&err);
    REQUIRE_MESSAGE(a, err);
    CHECK(a->correction["outputs"] == json{"jawOpen"});
    CHECK(t.status().message.find("1 step recorded on a personal model was left out") != std::string::npos);
    base = "builtin:face.pte";
    const auto m = t.model(a->id);
    REQUIRE(m);
    CHECK(m->kind == "correction");
    CHECK(m->set == "mixed");
    CHECK(m->base_model == "builtin");
    CHECK(m->steps == std::vector<std::string>{"jaw_open"});
    CHECK(m->error_after < m->error_before);

    // Applied: the library knows it is in use.
    t.set_correction_active(true, a->id);
    CHECK(t.model(a->id)->active);
    const auto loaded = t.load_correction(a->id, &err);
    REQUIRE(loaded);
    CHECK((*loaded)["model"] == a->id);
    CHECK((*loaded)["enabled"] == true);
    t.tick(mono_ns());
    CHECK(t.latest_model("correction") == a->id);

    // Rename survives a restart; delete removes it.
    REQUIRE(t.rename_model(a->id, "jaw fix: wide", &err));
    CHECK_FALSE(t.rename_model(a->id, "", &err));
    {
        train::Trainer t2(deps);
        REQUIRE(t2.open_set(""));
        CHECK(t2.status().set == "mixed");
        REQUIRE(t2.model(a->id));
        CHECK(t2.model(a->id)->name == "jaw fix: wide");
    }
    // Renaming the set keeps the models pointing at it.
    REQUIRE(t.rename_set("mixed 2", &err));
    CHECK(t.model(a->id)->set == "mixed 2");
    REQUIRE(t.delete_model(a->id, &err));
    CHECK_FALSE(t.model(a->id));
    CHECK_FALSE(fs::exists(data / "training" / "models" / a->id));
    CHECK_FALSE(t.delete_model(a->id, &err));
    CHECK_FALSE(t.install_model(a->id, &err));   // Not a personal model (and gone).
    fs::remove_all(data);
}

TEST_CASE("training: sessions of older runtimes move to the sets, and their results to the library") {
    const fs::path data = temp_data("migrate");
    fast_session(data, "session-20260101-120000", true);
    const fs::path old = data / "training" / "session-20260101-120000";
    std::ofstream(old / "step_jaw_open.bin") << "x";
    std::ofstream(old / "step_jaw_open.json") << json{{"id", "jaw_open"}, {"samples", 10}};
    remap::FaceCorrection c;
    c.enabled = true;
    c.session = "session-20260101-120000";
    std::ofstream(old / "correction.json") << remap::to_json(c);
    fs::create_directories(old / "model");
    std::ofstream(old / "model" / "personal.onnx") << "onnx";
    std::ofstream(old / "model" / "personal.json") << "{}";

    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.speak = false;
    deps.models_dir = data / "installed";
    train::Trainer t(deps);
    REQUIRE(t.open_set(""));
    CHECK(t.status().set == "session-20260101-120000");   // The user lands where they left off.
    CHECK(t.status().steps[0].recorded);
    CHECK_FALSE(fs::exists(old));
    const auto models = t.models();
    REQUIRE(models.size() == 2);
    std::set<std::string> kinds;
    for (const auto &m : models) {
        kinds.insert(m.kind);
        CHECK(m.set == "session-20260101-120000");
        CHECK(m.steps == std::vector<std::string>{"jaw_open"});
    }
    CHECK(kinds == std::set<std::string>{"correction", "personal"});
    const std::string personal = t.latest_model("personal");
    REQUIRE_FALSE(personal.empty());
    std::string err;
    const auto file = t.install_model(personal, &err);
    REQUIRE_MESSAGE(file, err);
    CHECK(*file == "personal-" + personal + ".onnx");
    CHECK(fs::exists(data / "installed" / *file));
    CHECK(t.sets() == std::vector<std::string>{"session-20260101-120000"});   // default is made when it is opened.
    REQUIRE(t.open_set("default"));
    fs::remove_all(data);
}

TEST_CASE("training library: takes recorded on a personal model train no correction") {
    const fs::path data = temp_data("personal_only");
    fast_session(data, "personal");
    FakeFace face;
    train::TrainerDeps deps;
    deps.raw = &face.raw;
    deps.data_dir = data;
    deps.speak = false;
    deps.models_dir = data / "installed";
    deps.base_model = [] { return std::string("custom:personal-p-1.onnx"); };
    train::Trainer t(deps);
    REQUIRE(t.open_set("personal"));
    std::string err;
    REQUIRE(t.record({"jaw_open"}, &err));
    REQUIRE(face.run_until_idle(t, 0.5));
    CHECK_FALSE(t.train_correction(&err));
    CHECK(err.find("built-in model") != std::string::npos);
    CHECK(t.models().empty());
    fs::remove_all(data);
}
