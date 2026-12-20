#pragma once

// #165 L1 (docs/deepseek41-1214-impl.md section 9c): MoE expert weights held on the CPU in anonymous memory, each
// expert's rows split across two NUMA nodes in proportion to their memory bandwidth: rows [0, s) on the fast node,
// rows [s, n_rows) on the slow node. The CPU backend's mul_mat_id then lets each thread compute the rows of its own
// node (ggml_cpu_numa_split_register). Opt-in: LLAMA_NUMA_SPLIT=<fast_node>,<fraction on the fast node>, e.g. "1,0.76".

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct llama_numa_split_cfg {
    bool  enabled   = false;
    int   fast_node = -1;
    int   slow_node = -1;
    float frac      = 0.0f;
};

// parsed once from LLAMA_NUMA_SPLIT; disabled (with a log line) when the host has fewer than two nodes
const llama_numa_split_cfg & llama_numa_split_config();

// the buffer type the split expert tensors are allocated in (host, CPU device, never mapped from the file)
ggml_backend_buffer_type_t llama_numa_split_buft();

// true for a tensor that should be split: a 3-D MoE expert weight (name contains "_exps")
bool llama_numa_split_wants(const char * name, const struct ggml_tensor * t);

// rows of each expert placed on the fast node
int64_t llama_numa_split_rows(const struct ggml_tensor * t);

// place the pages of an allocated, untouched split tensor: pinned threads on each node write one byte per page of
// that node's rows. returns false if the threads could not be pinned to a node (the pages then land wherever)
bool llama_numa_split_place(const struct ggml_tensor * const * tensors, size_t n);

// pin the calling thread to the CPUs of a node this process may use; false if there are none
bool llama_numa_split_pin_thread(int node);

// file plumbing for the split tensors' data, which never goes through the mapping:
// drop the page cache of a file range (POSIX_FADV_DONTNEED; the range must not be mapped by this process)
void llama_numa_split_drop_cache(int fd, size_t off, size_t len);
// read a file range into dst with parallel preads (kernel readahead on), then drop its page cache. false on error
bool llama_numa_split_read(int fd, size_t off, void * dst, size_t len);

// after the data is loaded: register with the CPU backend, and log where the buffer's pages really are
void llama_numa_split_register(const struct ggml_tensor * const * tensors, size_t n);
