#define main v35_original_main
#include "direct-runner.cpp"
#undef main

#include <thread>

static int64_t nanos(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

int main(int argc, char **argv) try {
    if (argc != 5) throw std::runtime_error("usage: vision NBG FIXTURES DIRECTORY FPS");
    namespace fs = std::filesystem;
    const fs::path output = argv[3];
    const int fps = std::stoi(argv[4]);
    if (fps != 0 && fps != 15 && fps != 30) throw std::runtime_error("unsupported target FPS");
    std::vector<fs::path> paths;
    for (const auto &entry : fs::directory_iterator(argv[2]))
        if (entry.is_regular_file() && entry.path().extension() == ".bin") paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());
    if (paths.size() != 88) throw std::runtime_error("expected 88 V35 fixtures");

    Runner runner;
    runner.init(argv[1], paths[0].c_str(), paths[1].c_str());
    std::vector<Bytes> inputs;
    std::vector<uint64_t> references;
    Stats setup;
    for (const auto &path : paths) {
        inputs.push_back(read(path.c_str()));
        runner.fill_bytes(0, inputs.back(), setup);
        runner.launch(0, false, setup);
        runner.finish(0, setup);
        references.push_back(runner.decode(0, setup, false));
    }
    {
        std::ofstream ref(output/"references.txt");
        for (auto digest : references) ref << digest << '\n';
        if (!ref) throw std::runtime_error("could not save detection references");
    }
    std::ofstream log(output/"frames.csv");
    log << "index,fixture,offered_ns,start_ns,end_ns\n";
    std::ofstream(output/"ready") << nanos(Clock::now()) << '\n';
    const auto go_timeout = Clock::now() + std::chrono::seconds(120);
    while (!fs::exists(output/"go")) {
        if (Clock::now() >= go_timeout || fs::exists(output/"stop")) return 2;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto base = Clock::now();
    int64_t index = 0;
    const auto bounded = base + std::chrono::minutes(22);
    auto at = [&](int64_t frame) { return base + std::chrono::nanoseconds(frame * 1000000000 / fps); };
    while (Clock::now() < bounded && !fs::exists(output/"stop")) {
        auto offered = Clock::now();
        if (fps) {
            std::this_thread::sleep_until(at(index));
            if (fs::exists(output/"stop")) break;
            const auto elapsed = nanos(Clock::now()) - nanos(base);
            index = std::max(index, elapsed * fps / 1000000000);
            offered = at(index);
        }
        const auto start = Clock::now();
        const auto fixture = index % inputs.size();
        Stats frame;
        runner.fill_bytes(0, inputs[fixture], frame);
        runner.launch(0, false, frame);
        runner.finish(0, frame);
        if (runner.decode(0, frame, false) != references[fixture])
            throw std::runtime_error("detection hash mismatch");
        log << index << ',' << fixture << ',' << nanos(offered) << ',' << nanos(start) << ',' << nanos(Clock::now()) << '\n';
        ++index;
    }
    if (!log) throw std::runtime_error("frame log write failed");
    std::cout << "schedule_start_ns=" << nanos(base) << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
