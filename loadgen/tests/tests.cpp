// Tests against small hand-made cases and a fake server with known delays. No model needed.
#include <httplib.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>

#include "runner.hpp"
#include "sse.hpp"
#include "stats.hpp"

using namespace std::chrono_literals;

static int failures = 0;
#define CHECK(x) \
    do { if (!(x)) { ++failures; std::cerr << "FAILED line " << __LINE__ << ": " #x "\n"; } } while (0)

static void test_percentile() {
    CHECK(percentile({4, 1, 3, 2}, 50) == 2.5);
    CHECK(percentile({7}, 95) == 7);
    CHECK(std::abs(percentile({1, 2, 3, 4, 5}, 95) - 4.8) < 1e-9);  // numpy.percentile gives 4.8
    bool thrown = false;
    try { percentile({}, 50); } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown);
}

static void test_sse_split_at_every_position() {
    const std::string stream = ": comment\r\ndata: {\"a\":1}\r\n\r\ndata:two\n\ndata: [DONE]\n\n";
    for (size_t cut = 0; cut <= stream.size(); ++cut) {
        SseParser parser;
        std::vector<std::string> got;
        auto keep = [&](std::string_view s) { got.emplace_back(s); };
        parser.feed(std::string_view(stream).substr(0, cut), keep);
        parser.feed(std::string_view(stream).substr(cut), keep);
        CHECK((got == std::vector<std::string>{"{\"a\":1}", "two", "[DONE]"}));
    }
}

// Waits 40 ms, sends "id=", waits 40 ms, sends the request's own id. `slots` answers run at once, like a real server.
struct FakeServer {
    httplib::Server server;
    std::atomic<int> active{0}, peak{0};
    int port = 0;
    std::thread thread;

    FakeServer() {
        server.new_task_queue = [] { return new httplib::ThreadPool(16); };
        server.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
            const Json body = Json::parse(req.body);
            const std::string id = body["messages"][0]["content"];
            const bool sorted = id == "order" && req.body.find("\"action\"") < req.body.find("\"fault\"");
            if (id == "bad" || sorted) {
                res.status = 500;
                res.set_content("broken", "text/plain");
                return;
            }
            res.set_chunked_content_provider("text/event-stream", [this, id](size_t, httplib::DataSink& sink) {
                const int now = ++active;
                for (int p = peak; now > p && !peak.compare_exchange_weak(p, now);) {}
                auto send = [&](const std::string& s) { sink.write(s.data(), s.size()); };
                auto piece = [](const std::string& s) {
                    return "data: " + Json{{"choices", {{{"delta", {{"content", s}}}}}}}.dump() + "\n\n";
                };
                std::this_thread::sleep_for(40ms);
                send(piece("id="));
                std::this_thread::sleep_for(40ms);
                send(piece(id));
                --active;
                if (id != "cut") {
                    send("data: {\"choices\":[],\"usage\":{\"completion_tokens\":7}}\n\n");
                    send("data: [DONE]\n\n");
                }
                sink.done();
                return true;
            });
        });
        port = server.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }
    ~FakeServer() {
        server.stop();
        thread.join();
    }
};

static Json request(const std::string& id) { return {{"messages", {{{"role", "user"}, {"content", id}}}}}; }

static std::vector<Json> numbered(int n) {
    std::vector<Json> out;
    for (int i = 0; i < n; ++i) out.push_back(request(std::to_string(i)));
    return out;
}

static void test_closed_loop() {
    FakeServer fake;
    const Options opt{"127.0.0.1", fake.port, 4, 0};
    const Run run = run_load(opt, numbered(20));
    CHECK(fake.peak == 4);  // never more in flight than asked, and all used
    double largest_gap = 0;
    for (int i = 0; i < 20; ++i) {
        const auto& r = run.results[static_cast<size_t>(i)];
        CHECK(r.ok && r.text == "id=" + std::to_string(i) && r.output_tokens == 7);  // answers are not mixed up
        CHECK(r.ttft_ms >= 39 && r.latency_ms >= 79 && r.latency_ms > r.ttft_ms);
        largest_gap = std::max(largest_gap, r.latency_ms - r.ttft_ms);
    }
    CHECK(largest_gap >= 39);  // checked on the best case: on a busy machine a first piece can be read late
    CHECK(run.wall_s >= 0.4);  // 20 requests of 80 ms, 4 at a time
    const Json s = summarize(opt, run);
    CHECK(s["errors"] == 0 && std::abs(s["output_tokens_per_s"].get<double>() - 140 / run.wall_s) < 1e-6);
}

static void test_open_loop_counts_the_queue() {
    FakeServer fake;
    // One thread, 80 ms per answer, but a request is due every 20 ms: request 9 waits about 9 * 60 ms before starting.
    const Run run = run_load({"127.0.0.1", fake.port, 1, 50}, numbered(10));
    CHECK(run.results[0].latency_ms < 300);
    CHECK(run.results[9].latency_ms >= 9 * 60 + 79);
}

static void test_errors_are_counted_not_timed() {
    FakeServer fake;
    const Options opt{"127.0.0.1", fake.port, 2, 0};
    const Run run = run_load(opt, {request("0"), request("bad"), request("cut")});
    CHECK(run.results[0].ok && !run.results[1].ok && !run.results[2].ok);
    CHECK(run.results[1].error.find("500") != std::string::npos);
    CHECK(run.results[2].error.find("DONE") != std::string::npos);
    CHECK(summarize(opt, run)["errors"] == 2);
    const Run nobody = run_load({"127.0.0.1", 1, 1, 0}, {request("0")});  // closed port
    CHECK(!nobody.results[0].ok && nobody.results[0].error.rfind("network", 0) == 0);
}

static void test_schema_keys_are_sent_in_order() {
    FakeServer fake;  // answers with an error if "fault" does not come before "action" in the bytes it receives
    Json body = request("order");
    body["schema"] = Json::parse(R"({"fault": 1, "action": 2})");
    CHECK(run_load({"127.0.0.1", fake.port, 1, 0}, {body}).results[0].ok);
}

int main() {
    test_schema_keys_are_sent_in_order();
    test_percentile();
    test_sse_split_at_every_position();
    test_closed_loop();
    test_open_loop_counts_the_queue();
    test_errors_are_counted_not_timed();
    std::cout << (failures ? "FAILED\n" : "all tests passed\n");
    return failures != 0;
}
