// Sends chat requests to an OpenAI-compatible server from many threads and times each answer.
#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Keeps the order of the keys. The default nlohmann::json sorts them, and a server that decodes with a JSON schema
// then forces the fields in alphabetical order, which is not the order the model learned.
using Json = nlohmann::ordered_json;

struct Options {
    std::string host = "127.0.0.1";
    int port = 8100;
    int concurrency = 1;
    double rate = 0;  // 0: closed loop. >0: open loop, this many requests start per second.
};

struct Result {
    bool ok = false;
    std::string text, error;
    double ttft_ms = 0;     // time to the first piece of text
    double latency_ms = 0;  // time to the last byte
    int output_tokens = 0;  // counted by the server
};

struct Run {
    std::vector<Result> results;  // same order as the requests
    double wall_s = 0;
};

// Closed loop: each of `concurrency` threads sends its next request when the previous one ends.
// Open loop: request i is due at i / rate seconds, and time is counted from when it was DUE, not from when a
// thread became free. Without this, a slow server would hide its own queue ("coordinated omission").
Run run_load(const Options& opt, const std::vector<Json>& requests);

Json summarize(const Options& opt, const Run& run);
