// loadgen --port 8100 --model m --requests requests.jsonl --concurrency 8 [--rate 5] [--warmup 8] --out run.json
#include <fstream>
#include <iostream>
#include <map>

#include "runner.hpp"


int main(int argc, char** argv) try {
    std::map<std::string, std::string> arg = {{"--host", "127.0.0.1"}, {"--port", "8100"}, {"--model", "m"},
                                              {"--requests", ""},      {"--out", ""},      {"--concurrency", "1"},
                                              {"--rate", "0"},         {"--warmup", "0"}};
    for (int i = 1; i < argc; i += 2) {
        if (!arg.count(argv[i]) || i + 1 == argc) throw std::invalid_argument(std::string("bad argument ") + argv[i]);
        arg[argv[i]] = argv[i + 1];
    }
    std::ifstream in(arg["--requests"]);
    if (!in) throw std::invalid_argument("cannot open --requests file");
    std::vector<Json> requests;
    for (std::string line; std::getline(in, line);) {  // one request body per line
        Json body = Json::parse(line);
        body["model"] = arg["--model"];
        body["stream"] = true;
        body["stream_options"] = {{"include_usage", true}};
        requests.push_back(std::move(body));
    }
    if (requests.empty()) throw std::invalid_argument("no request");

    Options opt{arg["--host"], std::stoi(arg["--port"]), std::stoi(arg["--concurrency"]), std::stod(arg["--rate"])};
    const auto warmup = std::min<size_t>(std::stoul(arg["--warmup"]), requests.size());
    if (warmup > 0) {  // not measured
        Options closed = opt;
        closed.rate = 0;
        run_load(closed, {requests.begin(), requests.begin() + static_cast<long>(warmup)});
    }
    const Run run = run_load(opt, requests);
    Json out = summarize(opt, run);
    std::cout << out.dump() << "\n";
    for (const auto& r : run.results)
        out["answers"].push_back({{"text", r.text}, {"error", r.error}, {"latency_ms", r.latency_ms},
                                  {"ttft_ms", r.ttft_ms}, {"output_tokens", r.output_tokens}});
    if (!arg["--out"].empty()) std::ofstream(arg["--out"]) << out.dump(1) << "\n";
    return out["errors"] == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "loadgen: " << e.what() << "\n";
    return 2;
}
