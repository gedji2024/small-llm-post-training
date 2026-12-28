#include "runner.hpp"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

#include "sse.hpp"
#include "stats.hpp"

using Clock = std::chrono::steady_clock;

static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static Result send_one(httplib::Client& client, const Json& body, Clock::time_point due) {
    Result out;
    SseParser parser;
    Clock::time_point first{};
    bool finished = false;
    std::string raw;  // kept only to explain an error

    auto on_event = [&](std::string_view data) {
        if (data == "[DONE]") {
            finished = true;
            return;
        }
        const Json event = Json::parse(data, nullptr, /*allow_exceptions=*/false);
        if (!event.is_object()) return;
        if (auto usage = event.find("usage"); usage != event.end() && usage->is_object())
            out.output_tokens = usage->value("completion_tokens", 0);
        const auto choices = event.find("choices");
        if (choices == event.end() || !choices->is_array() || choices->empty()) return;
        const Json delta = (*choices)[0].value("delta", Json::object());
        if (auto text = delta.find("content"); text != delta.end() && text->is_string() && !text->empty()) {
            const auto piece = text->get<std::string>();
            if (!piece.empty() && out.text.empty()) first = Clock::now();
            out.text += piece;
        }
    };
    const auto response = client.Post("/v1/chat/completions", httplib::Headers{}, body.dump(), "application/json",
                                      [&](const char* data, size_t n) {
                                          if (raw.size() < 300) raw.append(data, std::min<size_t>(n, 300));
                                          parser.feed({data, n}, on_event);
                                          return true;
                                      });
    const auto end = Clock::now();
    if (!response) {
        out.error = "network: " + httplib::to_string(response.error());
    } else if (response->status != 200) {
        out.error = "HTTP " + std::to_string(response->status) + ": " + raw;
    } else if (!finished) {
        out.error = "stream ended without [DONE]";
    } else {
        out.ok = true;
        out.latency_ms = ms_between(due, end);
        out.ttft_ms = out.text.empty() ? out.latency_ms : ms_between(due, first);
    }
    return out;
}

Run run_load(const Options& opt, const std::vector<Json>& requests) {
    if (opt.concurrency < 1 || opt.rate < 0) throw std::invalid_argument("bad concurrency or rate");
    Run run;
    run.results.resize(requests.size());
    std::atomic<size_t> next{0};  // each index is taken by exactly one thread, so results need no lock
    const auto start = Clock::now();

    auto work = [&] {
        httplib::Client client(opt.host, opt.port);  // one connection per thread, reused
        client.set_keep_alive(true);
        client.set_tcp_nodelay(true);
        client.set_read_timeout(120);
        for (size_t i; (i = next.fetch_add(1)) < requests.size();) {
            auto due = Clock::now();
            if (opt.rate > 0) {
                due = start + std::chrono::duration_cast<Clock::duration>(
                                  std::chrono::duration<double>(static_cast<double>(i) / opt.rate));
                std::this_thread::sleep_until(due);
            }
            run.results[i] = send_one(client, requests[i], due);
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < opt.concurrency; ++t) threads.emplace_back(work);
    for (auto& t : threads) t.join();
    run.wall_s = ms_between(start, Clock::now()) / 1000;
    return run;
}

Json summarize(const Options& opt, const Run& run) {
    std::vector<double> latency, ttft;
    long tokens = 0;
    for (const auto& r : run.results) {
        if (!r.ok) continue;
        latency.push_back(r.latency_ms);
        ttft.push_back(r.ttft_ms);
        tokens += r.output_tokens;
    }
    Json out = {{"concurrency", opt.concurrency}, {"rate", opt.rate},
                {"requests", run.results.size()}, {"errors", run.results.size() - latency.size()},
                {"wall_s", run.wall_s}};
    if (latency.empty()) return out;
    out["requests_per_s"] = static_cast<double>(latency.size()) / run.wall_s;
    out["output_tokens_per_s"] = static_cast<double>(tokens) / run.wall_s;
    for (const int q : {50, 95}) {
        out["latency_p" + std::to_string(q) + "_ms"] = percentile(latency, q);
        out["ttft_p" + std::to_string(q) + "_ms"] = percentile(ttft, q);
    }
    return out;
}
