#include "llama-row-reader.h"

#include "llama-impl.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

bool llama_row_reader_enabled() {
    static const bool on = []() {
        const char * e = getenv("LLAMA_ENGRAM_DIRECT");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return on;
}

#if defined(__linux__)

static size_t env_size(const char * name, size_t def, size_t lo, size_t hi) {
    const char * e = getenv(name);
    if (e == nullptr || *e == '\0') {
        return def;
    }
    const long long v = atoll(e);
    return v < (long long) lo ? lo : (v > (long long) hi ? hi : (size_t) v);
}

namespace {

struct aligned_buf {
    uint8_t * p = nullptr;
    aligned_buf() = default;
    aligned_buf(size_t align, size_t size) {
        void * q = nullptr;
        if (posix_memalign(&q, align, size) != 0) {
            throw std::bad_alloc();
        }
        p = (uint8_t *) q;
    }
    aligned_buf(aligned_buf && o) noexcept : p(o.p) { o.p = nullptr; }
    aligned_buf & operator=(aligned_buf && o) noexcept { std::swap(p, o.p); return *this; }
    ~aligned_buf() { free(p); }
};

struct row_reader_impl : llama_row_reader {
    std::string name;
    int      fd    = -1;
    size_t   offs  = 0;
    size_t   rb    = 0;     // row bytes
    int64_t  nrows = 0;
    size_t   fsize = 0;
    size_t   al    = 4096;  // O_DIRECT offset/length alignment
    size_t   span  = 0;     // bytes read per row: whole aligned blocks covering it
    const uint8_t * mapped = nullptr;

    // row cache: CLOCK over cap slots
    size_t                          cap = 0;
    std::vector<uint8_t>            store;
    std::vector<int32_t>            slot_row;  // -1 = free
    std::vector<uint8_t>            slot_ref;
    std::vector<uint64_t>           slot_pin;  // call generation that uses the slot: not evictable in that call
    std::unordered_map<int32_t, uint32_t> map;
    size_t                          hand = 0;
    uint64_t                        call = 0;

    std::mutex mu; // one read() at a time

    // reader pool: workers 0..T-1, the calling thread is worker T
    std::vector<std::thread>  threads;
    std::vector<aligned_buf>  bufs;
    std::mutex                pm;
    std::condition_variable   cv_work, cv_done;
    uint64_t                  gen = 0;
    bool                      stop = false;
    size_t                    n_finished = 0;
    std::atomic<size_t>       next{0};
    const int32_t           * job_rows  = nullptr;
    const uint32_t          * job_slots = nullptr;
    size_t                    n_jobs    = 0;

    std::atomic<uint64_t> n_hit{0}, n_miss{0}, n_fail{0};

    ~row_reader_impl() override {
        {
            std::lock_guard<std::mutex> lk(pm);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        if (fd >= 0) {
            close(fd);
        }
        const uint64_t h = n_hit.load(), m = n_miss.load();
        LLAMA_LOG_INFO("%s: %s: %llu row reads, %llu from the cache (%.1f %%), %llu from the file, %llu fallbacks\n",
                __func__, name.c_str(), (unsigned long long) (h + m), (unsigned long long) h,
                h + m ? 100.0 * h / (h + m) : 0.0, (unsigned long long) m, (unsigned long long) n_fail.load());
    }

    size_t row_bytes() const override { return rb; }

    // the row's bytes from the file into dst; false on any error
    bool read_direct(int32_t row, uint8_t * bounce, uint8_t * dst) const {
        const size_t off   = offs + (size_t) row * rb;
        const size_t first = off & ~(al - 1);
        const size_t want  = off + rb - first;         // bytes needed from `first`
        size_t len = span;
        if (first + len > fsize) {
            len = ((fsize - first) + al - 1) & ~(al - 1); // the last block: the read comes back short at EOF
        }
        size_t got = 0;
        while (got < want) {
            const ssize_t r = pread(fd, bounce + got, len - got, (off_t) (first + got));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (r == 0) {
                return false;
            }
            got += (size_t) r;
            if (got % al != 0 && got < want) {
                return false; // a short read that is not block-aligned cannot be continued with O_DIRECT
            }
        }
        memcpy(dst, bounce + (off - first), rb);
        return true;
    }

    void fetch(size_t j, uint8_t * bounce) {
        const int32_t row = job_rows[j];
        uint8_t * dst = store.data() + (size_t) job_slots[j] * rb;
        if (!read_direct(row, bounce, dst)) {
            if (n_fail.fetch_add(1) == 0) {
                LLAMA_LOG_WARN("%s: %s: direct read of row %d failed (%s), copying it from the mapping\n",
                        __func__, name.c_str(), row, strerror(errno));
            }
            memcpy(dst, mapped + (size_t) row * rb, rb);
        }
    }

    void worker(size_t w) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pm);
                cv_work.wait(lk, [&] { return stop || gen != seen; });
                if (stop) {
                    return;
                }
                seen = gen;
            }
            for (size_t j; (j = next.fetch_add(1)) < n_jobs; ) {
                fetch(j, bufs[w].p);
            }
            {
                std::lock_guard<std::mutex> lk(pm);
                ++n_finished;
            }
            cv_done.notify_one();
        }
    }

    void run(const int32_t * rows, const uint32_t * slots, size_t n) {
        const size_t T = threads.size();
        if (n <= 2 || T == 0) {
            for (size_t j = 0; j < n; ++j) {
                job_rows = rows; job_slots = slots;
                fetch(j, bufs[T].p);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pm);
            job_rows = rows; job_slots = slots; n_jobs = n;
            next.store(0);
            n_finished = 0;
            ++gen;
        }
        cv_work.notify_all();
        for (size_t j; (j = next.fetch_add(1)) < n; ) {
            fetch(j, bufs[T].p);
        }
        // every worker leaves the job loop of this generation before the next one can start
        std::unique_lock<std::mutex> lk(pm);
        cv_done.wait(lk, [&] { return n_finished == T; });
    }

    uint32_t evict() {
        for (;;) {
            const size_t s = hand;
            hand = (hand + 1) % cap;
            if (slot_pin[s] == call) {
                continue;
            }
            if (slot_ref[s]) {
                slot_ref[s] = 0;
                continue;
            }
            if (slot_row[s] >= 0) {
                map.erase(slot_row[s]);
            }
            return (uint32_t) s;
        }
    }

    void read(const int32_t * rows, size_t n, uint8_t * dst) override {
        std::lock_guard<std::mutex> lk(mu);
        // chunks of at most half the cache, so a chunk's own slots are never evicted under it
        const size_t chunk = cap / 2;
        std::vector<uint32_t> slots;
        std::vector<int32_t>  miss_rows;
        std::vector<uint32_t> miss_slots;
        for (size_t c0 = 0; c0 < n; c0 += chunk) {
            const size_t cn = std::min(chunk, n - c0);
            ++call;
            slots.resize(cn);
            miss_rows.clear();
            miss_slots.clear();
            for (size_t i = 0; i < cn; ++i) {
                const int32_t r = rows[c0 + i];
                GGML_ASSERT(r >= 0 && r < nrows);
                auto it = map.find(r);
                uint32_t s;
                if (it != map.end()) {
                    s = it->second;
                    n_hit.fetch_add(1, std::memory_order_relaxed);
                } else {
                    s = evict();
                    map.emplace(r, s);
                    slot_row[s] = r;
                    miss_rows.push_back(r);
                    miss_slots.push_back(s);
                    n_miss.fetch_add(1, std::memory_order_relaxed);
                }
                slot_ref[s] = 1;
                slot_pin[s] = call;
                slots[i] = s;
            }
            run(miss_rows.data(), miss_slots.data(), miss_rows.size());
            for (size_t i = 0; i < cn; ++i) {
                memcpy(dst + (c0 + i) * rb, store.data() + (size_t) slots[i] * rb, rb);
            }
        }
    }
};

} // namespace

std::unique_ptr<llama_row_reader> llama_row_reader::open(const char * name, int fd_src, size_t offs, size_t row_bytes,
                                                         int64_t n_rows, const void * mapped) {
    if (fd_src < 0 || row_bytes == 0 || n_rows <= 0 || mapped == nullptr) {
        return nullptr;
    }
    const std::string path = "/proc/self/fd/" + std::to_string(fd_src);
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        LLAMA_LOG_WARN("%s: %s: cannot reopen the file with O_DIRECT (%s), rows go through the page cache\n",
                __func__, name, strerror(errno));
        return nullptr;
    }

    auto rd = std::make_unique<row_reader_impl>();
    rd->name   = name;
    rd->fd     = fd;
    rd->offs   = offs;
    rd->rb     = row_bytes;
    rd->nrows  = n_rows;
    rd->mapped = (const uint8_t *) mapped;

    struct stat st;
    if (fstat(fd, &st) != 0) {
        LLAMA_LOG_WARN("%s: %s: fstat failed (%s)\n", __func__, name, strerror(errno));
        return nullptr; // rd closes fd
    }
    rd->fsize = (size_t) st.st_size;
    size_t al = st.st_blksize > 0 ? (size_t) st.st_blksize : 4096;
#if defined(STATX_DIOALIGN)
    struct statx sx;
    if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN)) {
        if (sx.stx_dio_offset_align == 0) {
            LLAMA_LOG_WARN("%s: %s: the filesystem does not support O_DIRECT, rows go through the page cache\n", __func__, name);
            return nullptr;
        }
        al = std::max<size_t>(sx.stx_dio_offset_align, sx.stx_dio_mem_align);
    }
#endif
    if (al < 512 || (al & (al - 1)) != 0) {
        al = 4096;
    }
    rd->al   = al;
    rd->span = ((row_bytes + al - 1) / al + 1) * al; // a row can start anywhere in a block
    if (offs + (size_t) n_rows * row_bytes > rd->fsize) {
        LLAMA_LOG_WARN("%s: %s: the table runs past the end of the file\n", __func__, name);
        return nullptr;
    }

    rd->cap = env_size("LLAMA_ENGRAM_DIRECT_CACHE_ROWS", 262144, 1024, (size_t) 1 << 26);
    rd->store.resize(rd->cap * row_bytes);
    rd->slot_row.assign(rd->cap, -1);
    rd->slot_ref.assign(rd->cap, 0);
    rd->slot_pin.assign(rd->cap, 0);
    rd->map.reserve(rd->cap * 2);

    const size_t T = env_size("LLAMA_ENGRAM_DIRECT_THREADS", 16, 0, 256);
    const size_t buf_align = std::max<size_t>(al, 4096);
    for (size_t i = 0; i <= T; ++i) {
        rd->bufs.emplace_back(buf_align, rd->span);
    }

    // self-check before any thread exists: rows read directly must equal the mapping's bytes. first, last, rows
    // that cross a block edge, and spread ones
    {
        std::vector<int32_t> probe = { 0, (int32_t) (n_rows - 1) };
        for (int64_t r = 0, found = 0; r < n_rows && found < 8; ++r) {
            const size_t o = offs + (size_t) r * row_bytes;
            if ((o & (al - 1)) + row_bytes > al) {
                probe.push_back((int32_t) r);
                ++found;
            }
        }
        uint64_t x = 0x9E3779B97F4A7C15ull;
        while (probe.size() < 64) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            probe.push_back((int32_t) (x % (uint64_t) n_rows));
        }
        std::vector<uint8_t> row(row_bytes);
        for (int32_t r : probe) {
            if (!rd->read_direct(r, rd->bufs[0].p, row.data()) || memcmp(row.data(), rd->mapped + (size_t) r * row_bytes, row_bytes) != 0) {
                LLAMA_LOG_WARN("%s: %s: self-check failed at row %d, rows go through the page cache\n", __func__, name, r);
                return nullptr;
            }
        }
    }

    for (size_t i = 0; i < T; ++i) {
        rd->threads.emplace_back([p = rd.get(), i] { p->worker(i); });
    }

    LLAMA_LOG_INFO("%s: %s: rows read with O_DIRECT (align %zu, %zu-row cache = %.1f MiB, %zu reader threads); "
            "LLAMA_ENGRAM_DIRECT=0 restores the page-cache path\n", __func__, name, al, rd->cap,
            rd->cap * row_bytes / 1024.0 / 1024.0, T);
    return rd;
}

#else

std::unique_ptr<llama_row_reader> llama_row_reader::open(const char *, int, size_t, size_t, int64_t, const void *) {
    return nullptr;
}

#endif
