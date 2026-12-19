#include "llama-numa-split.h"

#include "llama-impl.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static constexpr size_t NS_PAGE = 4096;

#if defined(__linux__)
static std::vector<int> ns_node_cpus(int node) {
    std::vector<int> out;
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string list;
    if (!std::getline(f, list)) {
        return out;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return out;
    }
    std::stringstream ss(list);
    std::string part;
    while (std::getline(ss, part, ',')) {
        int a = 0, b = 0;
        if (sscanf(part.c_str(), "%d-%d", &a, &b) == 2) {
        } else if (sscanf(part.c_str(), "%d", &a) == 1) {
            b = a;
        } else {
            continue;
        }
        for (int c = a; c <= b; ++c) {
            if (c < CPU_SETSIZE && CPU_ISSET(c, &allowed)) {
                out.push_back(c);
            }
        }
    }
    return out;
}
#endif

const llama_numa_split_cfg & llama_numa_split_config() {
    static const llama_numa_split_cfg cfg = []() {
        llama_numa_split_cfg c;
        const char * e = getenv("LLAMA_NUMA_SPLIT");
        if (e == nullptr || *e == '\0' || strcmp(e, "0") == 0) {
            return c;
        }
#if defined(__linux__)
        int fast = -1;
        float frac = 0.0f;
        if (sscanf(e, "%d,%f", &fast, &frac) != 2 || fast < 0 || !(frac > 0.0f && frac < 1.0f)) {
            LLAMA_LOG_WARN("%s: LLAMA_NUMA_SPLIT=%s: expected <fast_node>,<fraction in (0,1)>, e.g. 1,0.76 - off\n", __func__, e);
            return c;
        }
        int slow = -1;
        for (int n = 0; n < 8 && slow < 0; ++n) {
            if (n != fast && !ns_node_cpus(n).empty()) {
                slow = n;
            }
        }
        if (ns_node_cpus(fast).empty() || slow < 0) {
            LLAMA_LOG_WARN("%s: LLAMA_NUMA_SPLIT: node %d or a second node has no CPU this process may run on - off\n", __func__, fast);
            return c;
        }
        c.enabled   = true;
        c.fast_node = fast;
        c.slow_node = slow;
        c.frac      = frac;
        LLAMA_LOG_INFO("%s: LLAMA_NUMA_SPLIT: expert rows %.0f %% on node %d, the rest on node %d\n", __func__,
                100.0f*frac, fast, slow);
#else
        LLAMA_LOG_WARN("%s: LLAMA_NUMA_SPLIT is Linux-only - off\n", __func__);
#endif
        return c;
    }();
    return cfg;
}

bool llama_numa_split_wants(const char * name, const ggml_tensor * t) {
    return name != nullptr && strstr(name, "_exps") != nullptr && t != nullptr && t->ne[2] > 1 && t->ne[3] == 1 &&
        !ggml_is_transposed(t);
}

int64_t llama_numa_split_rows(const ggml_tensor * t) {
    const auto & c = llama_numa_split_config();
    const int64_t n = t->ne[1];
    int64_t s = (int64_t) std::llround(n * (double) c.frac / 32.0) * 32;
    return std::max<int64_t>(std::min<int64_t>(s, n - 1), 1);
}

// ---- buffer type: lives in the CPU backend (it needs the backend's buffer internals)

static void * ns_proc(const char * name) {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return cpu ? ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), name) : nullptr;
}

ggml_backend_buffer_type_t llama_numa_split_buft() {
    static ggml_backend_buffer_type_t buft = []() -> ggml_backend_buffer_type_t {
        auto fn = (decltype(&ggml_backend_cpu_numa_split_buffer_type)) ns_proc("ggml_backend_cpu_numa_split_buffer_type");
        return fn ? fn() : nullptr;
    }();
    return buft;
}

// ---- placement

bool llama_numa_split_place(const ggml_tensor * const * tensors, size_t n) {
    const auto & c = llama_numa_split_config();
    if (!c.enabled || n == 0) {
        return false;
    }
#if defined(__linux__)
    // byte ranges per node
    std::vector<std::pair<char *, size_t>> ranges[2]; // 0 = fast, 1 = slow
    size_t bytes[2] = { 0, 0 };
    for (size_t i = 0; i < n; ++i) {
        const ggml_tensor * t = tensors[i];
        const int64_t s = llama_numa_split_rows(t);
        for (int64_t e = 0; e < t->ne[2]; ++e) {
            char * base = (char *) t->data + e*t->nb[2];
            ranges[0].emplace_back(base, (size_t) s*t->nb[1]);
            ranges[1].emplace_back(base + s*t->nb[1], (size_t) (t->ne[1] - s)*t->nb[1]);
            bytes[0] += (size_t) s*t->nb[1];
            bytes[1] += (size_t) (t->ne[1] - s)*t->nb[1];
        }
    }

    const int nodes[2] = { c.fast_node, c.slow_node };
    std::atomic<bool> ok{true};
    const int64_t t0 = ggml_time_us();
    std::vector<std::thread> threads;
    for (int k = 0; k < 2; ++k) {
        const std::vector<int> cpus = ns_node_cpus(nodes[k]);
        if (cpus.empty()) {
            ok = false;
            continue;
        }
        const size_t nt = std::min<size_t>(cpus.size(), 16);
        for (size_t w = 0; w < nt; ++w) {
            threads.emplace_back([&, k, w, nt, cpus]() {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int cpu : cpus) {
                    CPU_SET(cpu, &set);
                }
                if (sched_setaffinity(0, sizeof(set), &set) != 0) {
                    ok = false;
                    return;
                }
                for (size_t r = w; r < ranges[k].size(); r += nt) {
                    char * p   = ranges[k][r].first;
                    char * end = p + ranges[k][r].second;
                    // every page whose start lies in the range; the page holding a boundary goes to whoever writes first
                    char * pg = (char *) (((uintptr_t) p + NS_PAGE - 1) & ~(uintptr_t) (NS_PAGE - 1));
                    if (pg != p) {
                        *(volatile char *) p = 0;
                    }
                    for (; pg < end; pg += NS_PAGE) {
                        *(volatile char *) pg = 0;
                    }
                }
            });
        }
    }
    for (auto & th : threads) {
        th.join();
    }
    LLAMA_LOG_INFO("%s: LLAMA_NUMA_SPLIT: %.2f GiB placed on node %d, %.2f GiB on node %d in %.1f s%s\n", __func__,
            bytes[0]/1073741824.0, c.fast_node, bytes[1]/1073741824.0, c.slow_node, (ggml_time_us() - t0)/1e6,
            ok.load() ? "" : " (some threads could not be pinned: placement is partial)");
    return ok.load();
#else
    GGML_UNUSED(tensors);
    return false;
#endif
}

bool llama_numa_split_pin_thread(int node) {
#if defined(__linux__)
    const std::vector<int> cpus = ns_node_cpus(node);
    if (cpus.empty()) {
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) {
        CPU_SET(c, &set);
    }
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    GGML_UNUSED(node);
    return false;
#endif
}

void llama_numa_split_drop_cache(int fd, size_t off, size_t len) {
#if defined(__linux__)
    posix_fadvise(fd, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED);
#else
    GGML_UNUSED(fd); GGML_UNUSED(off); GGML_UNUSED(len);
#endif
}

bool llama_numa_split_read(int fd, size_t off, void * dst, size_t len) {
#if defined(__linux__)
    constexpr size_t CHUNK = 32u << 20;
    const size_t n_chunks = (len + CHUNK - 1) / CHUNK;
    const size_t nt = std::min<size_t>(8, std::max<size_t>(1, n_chunks));
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> th;
    for (size_t w = 0; w < nt; ++w) {
        th.emplace_back([&]() {
            for (size_t c; ok.load(std::memory_order_relaxed) && (c = next.fetch_add(1)) < n_chunks; ) {
                size_t done = 0;
                const size_t want = std::min(CHUNK, len - c*CHUNK);
                while (done < want) {
                    const ssize_t r = pread(fd, (char *) dst + c*CHUNK + done, want - done, (off_t) (off + c*CHUNK + done));
                    if (r < 0 && errno == EINTR) {
                        continue;
                    }
                    if (r <= 0) {
                        ok = false;
                        break;
                    }
                    done += (size_t) r;
                }
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
    posix_fadvise(fd, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED);
    return ok.load();
#else
    GGML_UNUSED(fd); GGML_UNUSED(off); GGML_UNUSED(dst); GGML_UNUSED(len);
    return false;
#endif
}

// pages per node of the mappings that hold [lo, hi), from /proc/self/numa_maps
static std::map<int, size_t> ns_pages_per_node(uintptr_t lo, uintptr_t hi) {
    std::map<int, size_t> out;
    std::ifstream f("/proc/self/numa_maps");
    std::string line;
    while (std::getline(f, line)) {
        uintptr_t start = (uintptr_t) strtoull(line.c_str(), nullptr, 16);
        if (start < lo || start >= hi) {
            continue;
        }
        std::stringstream ss(line);
        std::string tok;
        while (ss >> tok) {
            int node = 0;
            unsigned long long pages = 0;
            if (sscanf(tok.c_str(), "N%d=%llu", &node, &pages) == 2) {
                out[node] += pages;
            }
        }
    }
    return out;
}

void llama_numa_split_register(const ggml_tensor * const * tensors, size_t n) {
    const auto & c = llama_numa_split_config();
    if (!c.enabled || n == 0) {
        return;
    }
    auto fn = (decltype(&ggml_cpu_numa_split_register)) ns_proc("ggml_backend_cpu_numa_split_register");
    if (fn == nullptr) {
        LLAMA_LOG_WARN("%s: the CPU backend has no NUMA split support: expert rows are computed in the plain order\n", __func__);
        return;
    }
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (size_t i = 0; i < n; ++i) {
        const ggml_tensor * t = tensors[i];
        fn(t->data, ggml_nbytes(t), llama_numa_split_rows(t), c.fast_node);
        lo = std::min(lo, (uintptr_t) ggml_backend_buffer_get_base(t->buffer));
        hi = std::max(hi, (uintptr_t) ggml_backend_buffer_get_base(t->buffer) + ggml_backend_buffer_get_size(t->buffer));
    }
#if defined(__linux__)
    // where the pages really are (a node short of free memory makes the kernel place pages on the other one)
    const auto pages = ns_pages_per_node(lo, hi);
    std::string s;
    for (const auto & [node, np] : pages) {
        s += format(" node %d %.2f GiB", node, np*(double) NS_PAGE/1073741824.0);
    }
    LLAMA_LOG_INFO("%s: LLAMA_NUMA_SPLIT: %zu expert tensors registered; resident:%s\n", __func__, n, s.c_str());
#endif
}

