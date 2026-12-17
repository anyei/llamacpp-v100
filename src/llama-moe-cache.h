#pragma once

// MoE expert cache (TASKS #151, docs/moe-cache-plan.md section 5).
//
// Routed experts that -ncmoe / -ot keep in host memory get a per-layer pool of
// VRAM slots on the device that holds the layer's router. The graph runs two
// chains over the same input: a GPU chain over the slot tensors and the stock
// CPU chain over the host tensors. Both chains take their ids through an I32
// table that maps every expert to either a slot (GPU chain) or its own id (CPU
// chain), with the other side set to the negative skip sentinel, so each lane is
// computed on exactly one chain and the two down outputs simply add.
//
// Residency changes only in step(), called between decodes with no graph in
// flight: completed uploads are published (tables written), victims are evicted
// (table entry cleared before any graph can read the slot again) and their
// replacement copies are handed to a worker thread that uploads on its own
// backend. A miss is never fetched for the current token.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

struct llama_model;

struct llama_moe_cache_params {
    int32_t budget_mib   = 0;   // total VRAM for slots, split across cached layers; 0 = off, -1 = auto
    int32_t reserve_mib  = 3072; // VRAM kept free on the pools' device; a fixed budget is clamped to free - reserve
    int32_t max_batch    = 8;   // nodes wider than this stay on the stock path
    int32_t min_slots    = 8;   // a layer that cannot hold this many experts is not cached
    int32_t inserts      = 4;   // max uploads scheduled per layer per step
    int32_t step_mib     = 384; // max upload bytes scheduled per step, all layers (round-robin over layers)
    int32_t hot_uses     = 4;   // a slot with more resident hits than this is evicted last
    int32_t stats_every  = 0;   // log counters every N steps (0 = never)
    int32_t static_fill  = 0;   // fill experts [0, N) of every layer at create (gate instrument)
    bool    force_cpu    = false; // allocate the pools on the host buffer type (wiring gate)
    bool    debug        = false;
    // TASKS #164 S7.2 (impl doc 6.7)
    int32_t policy       = 0;    // 0 = LRU (repeat-miss admission), 1 = LFRU: evict the coldest slot by aged heat then
                                 //     recency, and admit a miss only when its recent demand exceeds the victim's heat
    float   fill_share_db    = 0.35f; // PCIe share of a step the fills may use with the doorbell (handoffs bypass PCIe)
    float   fill_share_stock = 0.10f; // ... and on the stock split path (its per-layer handoffs share the link)
    float   pcie_gbps        = 11.0f; // the link's pinned copy rate used to turn the share into bytes
    std::string profile_path;        // routing profile: read at create (shares + warm start), written at teardown
    int32_t fill_chunk_kib   = 512;  // uploads are issued in chunks of this size (0 = whole expert): a small chunk keeps
                                     // the copy engine's head-of-line blocking of the compute stream's own transfers short
    int32_t fill_depth       = 1;    // experts in flight on the copy engine at once (0 = the whole batch): the compute
                                     // stream's own host->device copies queue behind what the worker has enqueued
};

struct llama_moe_cache_layer {
    int32_t il       = -1;
    int64_t n_expert = 0;
    int32_t n_slots  = 0;

    // host-resident sources (the authoritative experts)
    ggml_tensor * up_src   = nullptr;
    ggml_tensor * gate_src = nullptr;
    ggml_tensor * down_src = nullptr;

    // device slot pools [ne0, ne1, n_slots + 1]; the last slab is zero padding
    ggml_tensor * up_c   = nullptr;
    ggml_tensor * gate_c = nullptr;
    ggml_tensor * down_c = nullptr;

    // I32 [n_expert]: gpu_table = slot or SKIP; cpu_table = expert id or SKIP (cached); views into the device's table block
    ggml_tensor * gpu_table = nullptr;
    ggml_tensor * cpu_table = nullptr;
    size_t        tb_block  = 0;  // index into llama_moe_cache::tables
    size_t        tb_index  = 0;  // the layer's position inside the block

    std::vector<int32_t>  slot_expert;    // slot -> expert, -1 = free
    std::vector<int32_t>  expert_slot;    // expert -> slot, -1 = not resident
    std::vector<uint64_t> slot_last_use;  // step clock of the last hit
    std::vector<uint16_t> slot_hits;      // resident hits (aged)
    std::vector<uint8_t>  slot_in_flight; // an upload targets this slot
    std::vector<uint16_t> miss_count;     // per expert, reset on admission (aged with the heat under LFRU)
    std::vector<uint8_t>  expert_pending; // an upload for this expert is queued
    std::vector<uint32_t> expert_uses;    // per expert, every routed use seen (the profile; seeded from the file)

    // routing observations copied out after each graph (flat expert ids)
    std::vector<int32_t> obs;
    size_t               obs_len = 0;

    ggml_backend_t          fill_backend = nullptr; // owned by the cache (backends[])
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
};

class llama_moe_cache {
public:
    // nullptr when the cache is off or no layer qualifies (reason logged)
    static std::unique_ptr<llama_moe_cache> create(const llama_model & model, const llama_moe_cache_params & params);

    ~llama_moe_cache();

    // the cached layer whose up_exps is this tensor, or nullptr
    const llama_moe_cache_layer * lookup(const ggml_tensor * up_exps) const;

    int32_t max_batch() const { return params.max_batch; }
    size_t  n_layers()  const { return layers.size(); }
    const llama_moe_cache_layer * layer_at(size_t i) const { return layers[i].get(); } // TASKS #154 item 3 (doorbell)

    // enqueue the async copy of this graph's routed ids (call right after the graph was computed)
    void observe(ggml_backend_sched_t sched, const std::vector<std::pair<int, ggml_tensor *>> & ids);

    // apply pending residency changes; call only between graph executions, after a synchronize
    void step();

    // TASKS #164 S7.2: the doorbell serves the misses (handoffs bypass PCIe), so the fills may use a larger PCIe share
    void set_doorbell_active(bool on) { doorbell_active = on; }

private:
    struct job {
        size_t  layer;
        int32_t expert;
        int32_t slot;
    };

    llama_moe_cache() = default;

    // TASKS #164 S7.2 (impl doc 6.8): all layers' id tables of one device live in ONE device tensor (per-layer views),
    // mirrored by a host shadow; step() uploads each dirty block once instead of two synchronous copies per changed
    // layer (96 per step on GLM, each waiting behind the fill DMAs in flight).
    struct table_block {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
        ggml_tensor *              all = nullptr;   // I32 [2 * n_expert * n_layers]: gpu_table, cpu_table per layer
        std::vector<ggml_tensor *> views;           // 2 per layer, in layer order
        std::vector<int32_t>       shadow;
        bool                       dirty = false;
    };
    std::vector<table_block> tables;

    bool alloc_layer(llama_moe_cache_layer & l, ggml_backend_buffer_type_t buft, int32_t n_slots, table_block & tb, size_t tb_index);
    void fill_slot(llama_moe_cache_layer & l, int32_t expert, int32_t slot);
    void copy_slot(ggml_backend_t backend, llama_moe_cache_layer & l, int32_t expert, int32_t slot);
    void flush_tables(llama_moe_cache_layer & l);  // host shadow only
    void flush_all();                               // dirty blocks to the device, one copy each
    void worker_loop();
    void log_stats();
    void save_profile() const;

    // TASKS #164 S7.2 fill budget: the step clock (EMA of the interval between step() calls, idle gaps excluded)
    bool    doorbell_active = false;
    int64_t t_last_step_us  = 0;
    double  step_us_ema     = 0.0;

    llama_moe_cache_params params;
    std::vector<std::unique_ptr<llama_moe_cache_layer>> layers;
    std::unordered_map<const ggml_tensor *, const llama_moe_cache_layer *> by_up;
    std::unordered_map<int, llama_moe_cache_layer *> by_il;

    // upload backends, one per device (the pools' devices), owned here
    std::vector<ggml_backend_ptr> backends;

    // worker
    std::thread             worker;
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<job>         todo;
    std::vector<job>        done;
    bool                    stop = false;

    // counters
    uint64_t n_steps = 0, n_hits = 0, n_misses = 0, n_fills = 0, n_evict = 0, n_obs_dropped = 0;
    uint64_t n_stalled = 0; // layer-rounds skipped because the layer's uploads in flight reached the cap (L2 valve)
    uint64_t n_admit_skipped = 0; // LFRU: misses not admitted because the victim was hotter
    size_t   dyn_cap_last = 0;    // the fill budget (bytes) applied on the last step
};
