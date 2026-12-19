#pragma once

// #165 L5 (docs/deepseek41-1214-impl.md section 9c): rows of a big host-mapped gather table, read straight from the
// file with O_DIRECT into a private row cache, so the table never enters the page cache. Used for the DeepSeek-V4.1
// Engram table (209 GB, Q8_0 rows of 272 B): through the page cache every new row costs a node-local page, and on a
// box whose RAM is full of expert pages that page costs a reclaim pass on the compute cores.
//
// The bytes handed out are the file's bytes, so a gather from them is bit-identical to a gather from the mapping.

#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_row_reader {
    // fd: an open descriptor of the file (reopened here with O_DIRECT; the caller keeps its own). offs: the table's
    // byte offset in the file, row_bytes / n_rows its shape. mapped: the table in the live mapping, the fallback
    // source for a row whose direct read fails. returns nullptr (and logs why) where direct reads are not possible.
    static std::unique_ptr<llama_row_reader> open(const char * name, int fd, size_t offs, size_t row_bytes,
                                                  int64_t n_rows, const void * mapped);

    virtual ~llama_row_reader() = default;

    // copies rows[i] to dst + i*row_bytes for every i; safe to call from several threads (calls take turns)
    virtual void read(const int32_t * rows, size_t n, uint8_t * dst) = 0;

    virtual size_t row_bytes() const = 0;
};

// LLAMA_ENGRAM_DIRECT: default on; "0" keeps the page-cache path
bool llama_row_reader_enabled();
