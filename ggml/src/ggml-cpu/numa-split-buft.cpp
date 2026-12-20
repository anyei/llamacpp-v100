// #165 L1: the buffer type of MoE expert weights row-split across NUMA nodes (llama-numa-split.cpp places the pages,
// mul_mat_id in ggml-cpu.c schedules the rows). Anonymous memory, 4 KiB pages, untouched until placed: the first
// write decides each page's node. No THP: a 2 MiB page would put up to 2 MiB of one node's rows on the other node.

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace {

constexpr size_t NS_PAGE = 4096;

struct ns_buffer_ctx {
    void * base;
    size_t size;
};

void ns_free(ggml_backend_buffer_t buf) {
    auto * ctx = (ns_buffer_ctx *) buf->context;
    ggml_cpu_numa_split_unregister(ctx->base, ctx->size);
#if defined(__linux__)
    munmap(ctx->base, ctx->size);
#elif defined(_WIN32)
    _aligned_free(ctx->base);
#else
    free(ctx->base);
#endif
    delete ctx;
}

void * ns_get_base(ggml_backend_buffer_t buf) {
    return ((ns_buffer_ctx *) buf->context)->base;
}

void ns_memset_tensor(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t off, size_t size) {
    memset((char *) t->data + off, v, size);
}

void ns_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t off, size_t size) {
    memcpy((char *) t->data + off, data, size);
}

void ns_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t size) {
    memcpy(data, (const char *) t->data + off, size);
}

void ns_clear(ggml_backend_buffer_t buf, uint8_t v) {
    // weights only, and anonymous memory is already zero: a zero clear would only fault every page in on this thread's
    // node and undo the placement
    if (v != 0) {
        auto * ctx = (ns_buffer_ctx *) buf->context;
        memset(ctx->base, v, ctx->size);
    }
}

const ggml_backend_buffer_i ns_buffer_iface = {
    /* .free_buffer   = */ ns_free,
    /* .get_base      = */ ns_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ ns_memset_tensor,
    /* .set_tensor    = */ ns_set_tensor,
    /* .get_tensor    = */ ns_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ ns_clear,
    /* .reset         = */ nullptr,
    /* .set_usage     = */ nullptr,
};

const char * ns_buft_name(ggml_backend_buffer_type_t) {
    return "CPU_NUMA";
}

ggml_backend_buffer_t ns_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    size = std::max<size_t>((size + NS_PAGE - 1) & ~(NS_PAGE - 1), NS_PAGE);
    void * base = nullptr;
#if defined(__linux__)
    base = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) {
        GGML_LOG_ERROR("%s: mmap of %zu bytes failed: %s\n", __func__, size, strerror(errno));
        return nullptr;
    }
    madvise(base, size, MADV_NOHUGEPAGE);
#elif defined(_WIN32)
    base = _aligned_malloc(size, NS_PAGE);
    if (base == nullptr) {
        return nullptr;
    }
#else
    base = aligned_alloc(NS_PAGE, size);
    if (base == nullptr) {
        return nullptr;
    }
#endif
    return ggml_backend_buffer_init(buft, ns_buffer_iface, new ns_buffer_ctx{ base, size }, size);
}

size_t ns_get_alignment(ggml_backend_buffer_type_t) {
    return NS_PAGE;
}

bool ns_is_host(ggml_backend_buffer_type_t) {
    return true;
}

} // namespace

ggml_backend_buffer_type_t ggml_backend_cpu_numa_split_buffer_type(void) {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name       = */ ns_buft_name,
            /* .alloc_buffer   = */ ns_alloc,
            /* .get_alignment  = */ ns_get_alignment,
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .is_host        = */ ns_is_host,
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ nullptr,
    };
    return &buft;
}
