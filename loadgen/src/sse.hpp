// Incremental parser for server-sent events: the network can cut a line anywhere.
#pragma once
#include <string>
#include <string_view>

class SseParser {
public:
    // Calls on_data(payload) for every complete "data: ..." line.
    template <class F>
    void feed(std::string_view chunk, F&& on_data) {
        buffer_.append(chunk);
        size_t start = 0;
        for (size_t end; (end = buffer_.find('\n', start)) != std::string::npos; start = end + 1) {
            std::string_view line(buffer_.data() + start, end - start);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (line.substr(0, 5) != "data:") continue;
            line.remove_prefix(5);
            if (!line.empty() && line.front() == ' ') line.remove_prefix(1);
            on_data(line);
        }
        buffer_.erase(0, start);
    }

private:
    std::string buffer_;
};
