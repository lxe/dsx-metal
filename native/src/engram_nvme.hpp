#pragma once
#include "arm64_hot.h"
#include "safetensors.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace dsx {

// Direct mmap + Radix-Sorted Deduplicated NVMe/Page-Cache Engram Reader.
// Zero conversion step! Reads directly from model-00047 & model-00048 safetensors:
//   - M <= 12 (decode/verify): direct mmap pointer reads (ZERO syscalls, instant unified RAM page cache!)
//   - M > 12 (prefill): 3-pass LSD radix sort + dedup + 64-way parallel pread on weights + mmap on scales!
class EngramNvme {
public:
    static constexpr uint32_t N_SLOTS = 2;
    static constexpr uint32_t N_HEADS = 24;
    static constexpr uint32_t ROW_DIM = 256;

    std::vector<int32_t> token_map;
    uint32_t vocab_size = 0;
    uint32_t comp_vocab = 0;
    int32_t  pad_id = 2;

    int64_t primes[N_SLOTS][N_HEADS]{};
    int64_t offsets[N_SLOTS][N_HEADS]{};
    int64_t mults[N_SLOTS][4]{};

    int            w_fd[N_SLOTS] = {-1, -1};
    int            s_fd[N_SLOTS] = {-1, -1};
    const uint8_t* w_map[N_SLOTS] = {nullptr, nullptr};
    size_t         w_map_len[N_SLOTS] = {0, 0};
    const uint8_t* s_map[N_SLOTS] = {nullptr, nullptr};
    size_t         s_map_len[N_SLOTS] = {0, 0};
    uint64_t       w_base[N_SLOTS] = {0, 0};
    uint64_t       s_base[N_SLOTS] = {0, 0};

    std::vector<int32_t> seq_cache;

    ~EngramNvme() {
        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            if (w_map[s] && w_map[s] != MAP_FAILED) ::munmap((void*)w_map[s], w_map_len[s]);
            if (s_map[s] && s_map[s] != MAP_FAILED && s_map[s] != w_map[s]) ::munmap((void*)s_map[s], s_map_len[s]);
            if (w_fd[s] >= 0) ::close(w_fd[s]);
            if (s_fd[s] >= 0 && s_fd[s] != w_fd[s]) ::close(s_fd[s]);
        }
    }

    bool init(const SafetensorsRepo& repo,
              uint32_t v_size, uint32_t c_vocab, int32_t p_id,
              const int32_t* tmap, const int64_t* prm, const int64_t* off, const int64_t* mlt) {
        vocab_size = v_size;
        comp_vocab = c_vocab;
        pad_id = p_id;
        token_map.assign(tmap, tmap + vocab_size);
        std::memcpy(primes,  prm, sizeof(primes));
        std::memcpy(offsets, off, sizeof(offsets));
        std::memcpy(mults,   mlt, sizeof(mults));

        static const char* layer_names[N_SLOTS] = {
            "layers.1.engram.embed",
            "layers.14.engram.embed"
        };
        auto open_mmap = [](const std::string& path, int& fd, const uint8_t*& ptr, size_t& len) -> bool {
            fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            struct stat st{};
            if (::fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
            len = size_t(st.st_size);
            void* p = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
            ::madvise(p, len, MADV_RANDOM);
            ptr = static_cast<const uint8_t*>(p);
            return true;
        };

        for (uint32_t s = 0; s < N_SLOTS; ++s) {
            std::string wn = std::string(layer_names[s]) + ".weight";
            std::string sn = std::string(layer_names[s]) + ".scale";
            auto itw = repo.tensors.find(wn);
            auto its = repo.tensors.find(sn);
            if (itw == repo.tensors.end() || its == repo.tensors.end()) {
                std::fprintf(stderr, "[engram] Missing tensor %s or %s\n", wn.c_str(), sn.c_str());
                return false;
            }
            std::string wpath = repo.model_dir + "/" + itw->second.file;
            std::string spath = repo.model_dir + "/" + its->second.file;
            if (!open_mmap(wpath, w_fd[s], w_map[s], w_map_len[s])) {
                std::fprintf(stderr, "[engram] Failed to mmap %s\n", wpath.c_str());
                return false;
            }
            if (spath == wpath) {
                s_fd[s] = w_fd[s];
                s_map[s] = w_map[s];
                s_map_len[s] = w_map_len[s];
            } else if (!open_mmap(spath, s_fd[s], s_map[s], s_map_len[s])) {
                return false;
            }
            w_base[s] = itw->second.data_offset;
            s_base[s] = its->second.data_offset;
        }
        std::fprintf(stderr, "[engram] Ready: zero-syscall mmap + 64-way radix NVMe shards (vocab=%u -> comp=%u)\n",
                     vocab_size, comp_vocab);
        return true;
    }

    void reset() { seq_cache.clear(); }

    inline int32_t compress_tok(int32_t t) const {
        if (t < 0 || t == 129264) return -1; // image span positions are DEAD in Engram n-grams
        if (uint32_t(t) < vocab_size) return token_map[uint32_t(t)];
        return pad_id;
    }

    void update_tokens(const int32_t* token_ids, uint32_t M, uint32_t start_pos) {
        if (seq_cache.size() < start_pos + M) seq_cache.resize(start_pos + M, pad_id);
        for (uint32_t i = 0; i < M; ++i) seq_cache[start_pos + i] = compress_tok(token_ids[i]);
        if (seq_cache.size() > start_pos + M) seq_cache.resize(start_pos + M);
    }

    inline int32_t seq_at(int64_t pos) const {
        if (pos < 0 || size_t(pos) >= seq_cache.size()) return -1;
        return seq_cache[size_t(pos)];
    }

    inline void compute_24_rows(uint32_t slot, int32_t t0, int32_t t1, int32_t t2, int32_t t3, uint32_t out_rows[24]) const {
        int32_t toks[4] = {t0, t1, t2, t3};
        bool blocked = false;
        for (int s = 0; s < 4; ++s) {
            if (toks[s] < 0) blocked = true;
            if (blocked) toks[s] = pad_id;
        }
        const int64_t* M = mults[slot];
        uint64_t h2 = (uint64_t(int64_t(toks[0])) * uint64_t(M[0])) ^ (uint64_t(int64_t(toks[1])) * uint64_t(M[1]));
        uint64_t h3 = h2 ^ (uint64_t(int64_t(toks[2])) * uint64_t(M[2]));
        uint64_t h4 = h3 ^ (uint64_t(int64_t(toks[3])) * uint64_t(M[3]));
        const int64_t mix[3] = { int64_t(h2), int64_t(h3), int64_t(h4) };

        for (uint32_t o = 0; o < 3; ++o) {
            int64_t mv = mix[o];
            for (uint32_t h = 0; h < 8; ++h) {
                uint32_t idx = o * 8u + h;
                int64_t pr = primes[slot][idx];
                int64_t r = mv % pr;
                if (r < 0) r += pr;
                out_rows[idx] = uint32_t(offsets[slot][idx] + r);
            }
        }
    }

    void fetch_rows_dedup(uint32_t slot, const std::vector<uint32_t>& rows_flat, uint32_t M, uint16_t* dst_bf16) const {
        const size_t total_reqs = size_t(M) * 24u;
        const uint8_t* bw = w_map[slot] + w_base[slot];
        const uint8_t* bs = s_map[slot] + s_base[slot];

        if (M <= 12u) {
            // Zero-syscall parallel mmap reads into unified RAM page cache!
            const uint32_t* rptr = rows_flat.data();
            dispatch_apply(total_reqs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t req) {
                uint64_t row = rptr[req];
                arm64_dequant_fp8_row256_to_bf16(bw + row * 256ULL, bs + row * 8ULL, dst_bf16 + req * 256u);
            });
            return;
        }

        // Prefill path (M > 12): 3-pass LSD radix sort + exact deduplication + 64-way sorted pread + mmap scales!
        std::vector<EngramKeyVal> kvs(total_reqs);
        for (size_t i = 0; i < total_reqs; ++i) kvs[i] = EngramKeyVal{rows_flat[i], uint32_t(i)};
        std::vector<EngramKeyVal> tmp;
        arm64_radix_sort_engram(kvs, tmp);

        struct Run { uint32_t row; uint32_t start; uint32_t len; };
        std::vector<Run> runs;
        runs.reserve(total_reqs);
        for (size_t i = 0; i < total_reqs; ) {
            uint32_t r = kvs[i].row;
            size_t j = i + 1;
            while (j < total_reqs && kvs[j].row == r) ++j;
            runs.push_back(Run{r, uint32_t(i), uint32_t(j - i)});
            i = j;
        }

        const size_t n_runs = runs.size();
        const Run* r_arr = runs.data();
        const EngramKeyVal* kv_arr = kvs.data();

        // Zero-syscall radix-sorted deduplicated parallel mmap reads (preserves sequential NVMe locality
        // on cold page cache AND eliminates 48K+ pread syscalls/chunk on warm unified RAM!)
        constexpr size_t CHUNKS = 64;
        const size_t per = (n_runs + CHUNKS - 1) / CHUNKS;
        dispatch_apply(CHUNKS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cid) {
            size_t b = cid * per;
            size_t e = std::min(b + per, n_runs);
            uint16_t bf[256];
            for (size_t ri = b; ri < e; ++ri) {
                uint64_t row = r_arr[ri].row;
                arm64_dequant_fp8_row256_to_bf16(bw + row * 256ULL, bs + row * 8ULL, bf);
                uint32_t s = r_arr[ri].start, len = r_arr[ri].len;
                for (uint32_t k = 0; k < len; ++k) {
                    std::memcpy(dst_bf16 + size_t(kv_arr[s + k].req) * 256u, bf, 512);
                }
            }
        });
    }

    void fetch_engram_bf16(uint32_t slot, uint32_t start_pos, uint32_t M, uint16_t* dst_bf16) const {
        std::vector<uint32_t> rows(size_t(M) * 24u);
        for (uint32_t m = 0; m < M; ++m) {
            int64_t p = int64_t(start_pos) + int64_t(m);
            compute_24_rows(slot, seq_at(p), seq_at(p - 1), seq_at(p - 2), seq_at(p - 3), rows.data() + size_t(m) * 24u);
        }
        fetch_rows_dedup(slot, rows, M, dst_bf16);
    }

    void fetch_engram_tree_bf16(uint32_t slot, uint32_t start_pos, uint32_t trunk_len,
                                const int32_t* leaf_toks, uint32_t n_alt, uint16_t* dst_bf16) const {
        const uint32_t M = trunk_len + n_alt;
        std::vector<uint32_t> rows(size_t(M) * 24u);
        for (uint32_t m = 0; m < trunk_len; ++m) {
            int64_t p = int64_t(start_pos) + int64_t(m);
            compute_24_rows(slot, seq_at(p), seq_at(p - 1), seq_at(p - 2), seq_at(p - 3), rows.data() + size_t(m) * 24u);
        }
        int64_t lp = int64_t(start_pos) + 1;
        int32_t prev1 = seq_at(lp - 1), prev2 = seq_at(lp - 2), prev3 = seq_at(lp - 3);
        for (uint32_t a = 0; a < n_alt; ++a) {
            int32_t lt = compress_tok(leaf_toks[a]);
            compute_24_rows(slot, lt, prev1, prev2, prev3, rows.data() + size_t(trunk_len + a) * 24u);
        }
        fetch_rows_dedup(slot, rows, M, dst_bf16);
    }
};

} // namespace dsx
