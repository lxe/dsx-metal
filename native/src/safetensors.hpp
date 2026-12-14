#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace dsx {

struct TensorInfo {
    std::string file;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;
    uint64_t nbytes = 0;
};

class SafetensorsRepo {
public:
    std::string model_dir;
    std::unordered_map<std::string, TensorInfo> tensors;

    bool load_index(const std::string& dir) {
        model_dir = dir;
        std::string idx_path = dir + "/model.safetensors.index.json";
        FILE* fp = std::fopen(idx_path.c_str(), "rb");
        if (!fp) {
            std::fprintf(stderr, "[safetensors] Cannot open %s\n", idx_path.c_str());
            return false;
        }
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::string content(size_t(sz), '\0');
        if (std::fread(content.data(), 1, size_t(sz), fp) != size_t(sz)) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        // Collect unique shard filenames from weight_map
        std::unordered_map<std::string, bool> shard_set;
        size_t pos = content.find("\"weight_map\"");
        if (pos == std::string::npos) return false;
        pos = content.find('{', pos);
        if (pos == std::string::npos) return false;
        size_t end = content.find('}', pos);
        if (end == std::string::npos) return false;

        size_t p = pos + 1;
        while (p < end) {
            size_t k1 = content.find('"', p);
            if (k1 == std::string::npos || k1 >= end) break;
            size_t k2 = content.find('"', k1 + 1);
            size_t v1 = content.find('"', k2 + 1);
            size_t v2 = content.find('"', v1 + 1);
            if (v2 == std::string::npos || v2 >= end) break;
            shard_set[content.substr(v1 + 1, v2 - v1 - 1)] = true;
            p = v2 + 1;
        }

        // Parse header of every safetensors shard
        for (const auto& kv : shard_set) {
            if (!parse_shard_header(kv.first)) return false;
        }
        std::fprintf(stderr, "[safetensors] Indexed %zu tensors across %zu shards\n",
                     tensors.size(), shard_set.size());
        return true;
    }

    bool read_tensor(const std::string& name, void* dst, size_t expected_bytes) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& ti = it->second;
        if (ti.nbytes != expected_bytes) {
            std::fprintf(stderr, "[safetensors] Size mismatch for %s: got %llu expected %zu\n",
                         name.c_str(), (unsigned long long)ti.nbytes, expected_bytes);
            return false;
        }
        std::string fp = model_dir + "/" + ti.file;
        int fd = ::open(fp.c_str(), O_RDONLY);
        if (fd < 0) return false;
#ifdef F_NOCACHE
        ::fcntl(fd, F_NOCACHE, 1);
#endif
        size_t done = 0;
        uint8_t* out = (uint8_t*)dst;
        while (done < expected_bytes) {
            ssize_t r = ::pread(fd, out + done, expected_bytes - done, off_t(ti.data_offset + done));
            if (r <= 0) { ::close(fd); return false; }
            done += size_t(r);
        }
        ::close(fd);
        return true;
    }

private:
    bool parse_shard_header(const std::string& fname) {
        std::string fp = model_dir + "/" + fname;
        int fd = ::open(fp.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "[safetensors] Cannot open shard %s\n", fp.c_str());
            return false;
        }
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8) { ::close(fd); return false; }
        std::string hdr(size_t(hdr_len), '\0');
        size_t got = 0;
        while (got < size_t(hdr_len)) {
            ssize_t r = ::pread(fd, hdr.data() + got, size_t(hdr_len) - got, off_t(8 + got));
            if (r <= 0) { ::close(fd); return false; }
            got += size_t(r);
        }
        ::close(fd);

        const uint64_t data_base = 8ULL + hdr_len;
        size_t p = 0;
        const size_t n = hdr.size();
        auto skip_ws = [&]() { while (p < n && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t' || hdr[p] == ',' || hdr[p] == ':')) ++p; };
        auto read_str = [&]() -> std::string {
            skip_ws();
            if (p >= n || hdr[p] != '"') return {};
            ++p;
            size_t s = p;
            while (p < n && hdr[p] != '"') { if (hdr[p] == '\\') ++p; ++p; }
            std::string out = hdr.substr(s, p - s);
            if (p < n) ++p;
            return out;
        };
        auto read_i64 = [&]() -> int64_t {
            skip_ws();
            int64_t v = 0;
            bool neg = false;
            if (p < n && hdr[p] == '-') { neg = true; ++p; }
            while (p < n && hdr[p] >= '0' && hdr[p] <= '9') { v = v * 10 + (hdr[p] - '0'); ++p; }
            return neg ? -v : v;
        };
        auto skip_val = [&]() {
            skip_ws();
            if (p >= n) return;
            if (hdr[p] == '{' || hdr[p] == '[') {
                char op = hdr[p], cl = (op == '{') ? '}' : ']';
                int d = 0; bool in_s = false;
                while (p < n) {
                    char c = hdr[p++];
                    if (c == '"' && (p < 2 || hdr[p - 2] != '\\')) in_s = !in_s;
                    else if (!in_s) {
                        if (c == op) ++d;
                        else if (c == cl && --d == 0) break;
                    }
                }
            } else if (hdr[p] == '"') {
                (void)read_str();
            } else {
                while (p < n && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']') ++p;
            }
        };

        skip_ws();
        if (p < n && hdr[p] == '{') ++p;
        while (p < n) {
            skip_ws();
            if (p >= n || hdr[p] == '}') break;
            std::string tname = read_str();
            skip_ws();
            if (tname == "__metadata__") { skip_val(); continue; }
            if (p >= n || hdr[p] != '{') { skip_val(); continue; }
            ++p;
            TensorInfo ti;
            ti.file = fname;
            uint64_t off0 = 0, off1 = 0;
            while (p < n) {
                skip_ws();
                if (p >= n || hdr[p] == '}') { if (p < n) ++p; break; }
                std::string field = read_str();
                skip_ws();
                if (field == "dtype") {
                    ti.dtype = read_str();
                } else if (field == "shape") {
                    if (p < n && hdr[p] == '[') ++p;
                    while (p < n) {
                        skip_ws();
                        if (p < n && hdr[p] == ']') { ++p; break; }
                        ti.shape.push_back(read_i64());
                    }
                } else if (field == "data_offsets") {
                    if (p < n && hdr[p] == '[') ++p;
                    off0 = uint64_t(read_i64());
                    off1 = uint64_t(read_i64());
                    skip_ws();
                    if (p < n && hdr[p] == ']') ++p;
                } else {
                    skip_val();
                }
            }
            ti.data_offset = data_base + off0;
            ti.nbytes = off1 - off0;
            tensors[std::move(tname)] = std::move(ti);
        }
        return true;
    }
};

} // namespace dsx
