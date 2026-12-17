#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-expert-placement.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

static bool moe_cache_is_host_weight(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
}

// TASKS #164 S7.2 (impl doc 6.7): routing profile file. Text: "moe-cache-profile 1 <n_layers> <n_expert>" then one line
// per layer "<il> <use count of expert 0> ... <expert n_expert-1>". Returns il -> counts; empty on any mismatch.
static std::unordered_map<int, std::vector<uint32_t>> moe_cache_profile_load(const std::string & path, int64_t n_expert) {
    std::unordered_map<int, std::vector<uint32_t>> out;
    if (path.empty()) {
        return out;
    }
    std::ifstream f(path);
    if (!f) {
        return out;
    }
    std::string magic; int version = 0; size_t n_layers = 0; int64_t ne = 0;
    f >> magic >> version >> n_layers >> ne;
    if (magic != "moe-cache-profile" || version != 1 || ne != n_expert) {
        LLAMA_LOG_WARN("%s: profile %s ignored (header '%s %d %zu %lld', expected n_expert %lld)\n", __func__,
                path.c_str(), magic.c_str(), version, n_layers, (long long) ne, (long long) n_expert);
        return out;
    }
    for (size_t i = 0; i < n_layers; ++i) {
        int il = -1;
        f >> il;
        std::vector<uint32_t> counts(n_expert, 0);
        for (int64_t e = 0; e < n_expert; ++e) {
            f >> counts[e];
        }
        if (!f || il < 0) {
            LLAMA_LOG_WARN("%s: profile %s truncated at layer %zu - ignored\n", __func__, path.c_str(), i);
            out.clear();
            return out;
        }
        out[il] = std::move(counts);
    }
    return out;
}

std::unique_ptr<llama_moe_cache> llama_moe_cache::create(const llama_model & model, const llama_moe_cache_params & params) {
    if (params.budget_mib == 0) {
        return nullptr;
    }
    const auto & hparams = model.hparams;
    const int64_t n_expert = hparams.n_expert;
    if (n_expert == 0) {
        LLAMA_LOG_INFO("%s: MoE cache off (not a MoE model)\n", __func__);
        return nullptr;
    }

    struct cand {
        int il;
        ggml_tensor * up;
        ggml_tensor * gate;
        ggml_tensor * down;
        ggml_backend_buffer_type_t buft;
    };
    std::vector<cand> cands;
    auto skip = [&](int il, const char * why) {
        if (params.debug) {
            LLAMA_LOG_INFO("%s: layer %d not cacheable: %s\n", __func__, il, why);
        }
    };
    for (int il = 0; il < (int) hparams.n_layer(); ++il) {
        const auto & layer = model.layers[il];
        ggml_tensor * up   = layer.ffn_up_exps;
        ggml_tensor * gate = layer.ffn_gate_exps;
        ggml_tensor * down = layer.ffn_down_exps;
        if (up == nullptr || gate == nullptr || down == nullptr || layer.ffn_gate_up_exps != nullptr) {
            skip(il, "no separate gate/up/down expert tensors");
            continue;
        }
        if (!moe_cache_is_host_weight(up) || !moe_cache_is_host_weight(gate) || !moe_cache_is_host_weight(down)) {
            skip(il, up->buffer ? ggml_backend_buffer_name(up->buffer) : "experts not on a host buffer");
            continue;
        }
        if (up->data == nullptr || gate->data == nullptr || down->data == nullptr) {
            // measure-only model (the fit probe loads without data): nothing to cache yet
            return nullptr;
        }
        if (!ggml_is_quantized(up->type) || !ggml_is_quantized(gate->type) || !ggml_is_quantized(down->type)) {
            skip(il, "expert type not quantized");
            continue;
        }
        if (up->ne[2] != n_expert || gate->ne[2] != n_expert || down->ne[2] != n_expert) {
            skip(il, "expert count mismatch");
            continue;
        }
        ggml_tensor * router = layer.ffn_gate_inp;
        if (router == nullptr || router->buffer == nullptr) {
            skip(il, "no router tensor");
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(router->buffer);
        if (ggml_backend_buft_is_host(buft)) {
            if (!params.force_cpu) {
                skip(il, "router on the host: no device to cache on");
                continue;
            }
            buft = ggml_backend_cpu_buffer_type();
        } else if (strstr(ggml_backend_buft_name(buft), "Split") != nullptr) {
            skip(il, "router in a split buffer");
            continue;
        }
        cands.push_back({ il, up, gate, down, buft });
    }
    if (cands.empty()) {
        LLAMA_LOG_INFO("%s: MoE cache off (no host-resident quantized expert layer with a device router)\n", __func__);
        return nullptr;
    }

    // budget: a fixed total is clamped to the device's free VRAM minus the reserve (the KV and
    // compute buffers are already allocated at this point; the reserve covers pool growth and
    // whatever loads after the cache, e.g. a draft model); auto = free VRAM minus the reserve
    size_t budget_bytes = params.budget_mib > 0 ? (size_t) params.budget_mib * 1024 * 1024 : 0;
    {
        const size_t reserve = (size_t) params.reserve_mib * 1024 * 1024;
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(cands[0].buft);
        size_t free_mem = 0, total_mem = 0;
        if (dev != nullptr && !params.force_cpu) {
            ggml_backend_dev_memory(dev, &free_mem, &total_mem);
        }
        if (dev != nullptr && !params.force_cpu) {
            const size_t avail = free_mem > reserve ? free_mem - reserve : 0;
            if (params.budget_mib < 0) {
                budget_bytes = avail;
                LLAMA_LOG_INFO("%s: MoE cache auto budget: free %zu MiB - reserve %zu MiB = %zu MiB\n", __func__,
                        free_mem / (1024*1024), reserve / (1024*1024), budget_bytes / (1024*1024));
            } else if (budget_bytes > avail) {
                LLAMA_LOG_WARN("%s: MoE cache budget %d MiB exceeds free %zu MiB - reserve %zu MiB: clamped to %zu MiB\n", __func__,
                        params.budget_mib, free_mem / (1024*1024), reserve / (1024*1024), avail / (1024*1024));
                budget_bytes = avail;
            }
        } else if (params.budget_mib < 0) {
            LLAMA_LOG_INFO("%s: MoE cache off (auto budget needs a device)\n", __func__);
            return nullptr;
        }
        if (budget_bytes == 0) {
            LLAMA_LOG_WARN("%s: MoE cache off: no VRAM left after the %zu MiB reserve\n", __func__, reserve / (1024*1024));
            return nullptr;
        }
    }
    const size_t per_layer = budget_bytes / cands.size();

    std::unique_ptr<llama_moe_cache> mc(new llama_moe_cache());
    mc->params = params;

    // TASKS #164 S7.2: with a routing profile the slots go to the globally most-used experts (greedy by use count,
    // every layer keeps at least min_slots), and each layer's slots start filled with its top experts; without one,
    // the even split. All cached layers share one slab size, so the budget is a slot count.
    auto profile = moe_cache_profile_load(params.profile_path, n_expert);
    std::unordered_map<int, int64_t> profile_slots;
    if (!profile.empty()) {
        for (const cand & c : cands) {
            if (profile.count(c.il) == 0) {
                LLAMA_LOG_WARN("%s: profile has no layer %d - even split used\n", __func__, c.il);
                profile.clear();
                break;
            }
        }
    }
    if (!profile.empty()) {
        // the budget is bytes, not a slot count: a GSQ file quantizes some layers' experts wider than others, so each
        // layer's slab (up + gate + down of one expert) is its own; the greedy walk takes experts by use count while
        // the layer's slab still fits
        std::unordered_map<int, size_t> slab_of;
        int64_t budget_left = (int64_t) budget_bytes;
        std::vector<std::pair<uint32_t, int>> ranked; // (uses, il) over every layer's experts
        for (const cand & c : cands) {
            slab_of[c.il] = (size_t) c.up->nb[2] + (size_t) c.gate->nb[2] + (size_t) c.down->nb[2];
            profile_slots[c.il] = std::min<int64_t>(params.min_slots, n_expert);
            budget_left -= profile_slots[c.il] * (int64_t) slab_of[c.il];
            const auto & cnt = profile.at(c.il);
            std::vector<uint32_t> sorted(cnt.begin(), cnt.end());
            std::sort(sorted.begin(), sorted.end(), std::greater<uint32_t>());
            for (int64_t e = params.min_slots; e < n_expert; ++e) {
                ranked.push_back({ sorted[e], c.il });
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        for (size_t i = 0; i < ranked.size() && budget_left > 0; ++i) {
            const int64_t slab = (int64_t) slab_of[ranked[i].second];
            if (slab <= budget_left) {
                profile_slots[ranked[i].second]++;
                budget_left -= slab;
            }
        }
        int64_t lo = n_expert, hi = 0, sum = 0;
        for (const auto & [il, n] : profile_slots) { lo = std::min(lo, n); hi = std::max(hi, n); sum += n; }
        LLAMA_LOG_INFO("%s: MoE cache profile %s: %zu layers, %lld slots, %lld-%lld per layer (even split: %zu MiB per layer)\n", __func__,
                params.profile_path.c_str(), profile.size(), (long long) sum, (long long) lo, (long long) hi, per_layer / (1024*1024));
    }

    // phase 1: which layers get how many slots
    struct planned { const cand * c; int64_t n_slots; size_t tb_block; size_t tb_index; };
    std::vector<planned> plan;
    for (const cand & c : cands) {
        const size_t slab = (size_t) c.up->nb[2] + (size_t) c.gate->nb[2] + (size_t) c.down->nb[2];
        int64_t n_slots = slab ? (int64_t) (per_layer / slab) : 0;
        if (!profile.empty()) {
            n_slots = profile_slots[c.il];
        }
        n_slots = std::min<int64_t>(n_slots, n_expert);
        if (n_slots < params.min_slots) {
            if (params.debug) {
                LLAMA_LOG_INFO("%s: layer %d skipped: %lld slots < %d\n", __func__, c.il, (long long) n_slots, params.min_slots);
            }
            continue;
        }
        size_t bi = 0;
        for (; bi < mc->tables.size(); ++bi) {
            if (mc->tables[bi].buft == c.buft) break;
        }
        if (bi == mc->tables.size()) {
            mc->tables.emplace_back();
            mc->tables.back().buft = c.buft;
        }
        plan.push_back({ &c, n_slots, bi, mc->tables[bi].views.size() / 2 });
        mc->tables[bi].views.resize(mc->tables[bi].views.size() + 2, nullptr); // count only; created in phase 2
    }
    // phase 2: one table tensor per device, with two views per layer
    for (auto & tb : mc->tables) {
        const size_t n_l = tb.views.size() / 2;
        ggml_init_params ip = { /*.mem_size =*/ (2 * n_l + 2) * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        tb.ctx.reset(ggml_init(ip));
        if (!tb.ctx) {
            LLAMA_LOG_WARN("%s: MoE cache off: cannot create the table context\n", __func__);
            return nullptr;
        }
        tb.all = ggml_new_tensor_1d(tb.ctx.get(), GGML_TYPE_I32, (int64_t) (2 * n_l) * n_expert);
        ggml_set_name(tb.all, "moe_cache_tables");
        for (size_t i = 0; i < 2 * n_l; ++i) {
            tb.views[i] = ggml_view_1d(tb.ctx.get(), tb.all, n_expert, i * (size_t) n_expert * sizeof(int32_t));
            ggml_format_name(tb.views[i], "moe_cache_%s_t%zu", (i % 2) ? "cpu" : "gpu", i / 2);
        }
        tb.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(tb.ctx.get(), tb.buft));
        if (!tb.buf) {
            LLAMA_LOG_WARN("%s: MoE cache off: cannot allocate the table block on %s\n", __func__, ggml_backend_buft_name(tb.buft));
            return nullptr;
        }
        ggml_backend_buffer_set_usage(tb.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        tb.shadow.assign((size_t) 2 * n_l * n_expert, LLAMA_EXPERT_SLOT_SKIP);
        tb.dirty = true;
    }
    // phase 3: the pools
    size_t total_alloc = 0;
    size_t n_prefilled = 0;
    for (const planned & pl : plan) {
        const cand & c = *pl.c;
        const int64_t n_slots = pl.n_slots;
        const size_t  slab    = (size_t) c.up->nb[2] + (size_t) c.gate->nb[2] + (size_t) c.down->nb[2];
        auto l = std::make_unique<llama_moe_cache_layer>();
        l->il       = c.il;
        l->n_expert = n_expert;
        l->up_src   = c.up;
        l->gate_src = c.gate;
        l->down_src = c.down;
        if (!mc->alloc_layer(*l, c.buft, (int32_t) n_slots, mc->tables[pl.tb_block], pl.tb_index)) {
            LLAMA_LOG_WARN("%s: layer %d: pool allocation failed (%lld slots), layer stays on the CPU\n", __func__,
                    c.il, (long long) n_slots);
            continue;
        }
        // one upload backend per device
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(c.buft);
        for (const auto & b : mc->backends) {
            if (ggml_backend_get_device(b.get()) == dev) {
                l->fill_backend = b.get();
                break;
            }
        }
        if (l->fill_backend == nullptr) {
            ggml_backend_t b = dev ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init();
            if (b == nullptr) {
                LLAMA_LOG_WARN("%s: layer %d: no upload backend for %s, layer stays on the CPU\n", __func__,
                        c.il, ggml_backend_buft_name(c.buft));
                continue;
            }
            mc->backends.emplace_back(b);
            l->fill_backend = b;
        }
        total_alloc += ggml_backend_buffer_get_size(l->buf.get());
        int32_t n_fill = std::min<int32_t>(params.static_fill, l->n_slots);
        if (!profile.empty()) {
            // warm start: the layer's most-used experts, seeded hot so the first steps cannot evict them at once
            const auto & cnt = profile.at(c.il);
            l->expert_uses = cnt;
            std::vector<int32_t> order(n_expert);
            for (int64_t e = 0; e < n_expert; ++e) { order[e] = (int32_t) e; }
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return cnt[a] > cnt[b]; });
            n_fill = l->n_slots;
            for (int32_t sidx = 0; sidx < n_fill; ++sidx) {
                mc->fill_slot(*l, order[sidx], sidx);
                l->slot_hits[sidx] = (uint16_t) std::min<int32_t>(params.hot_uses + 1, UINT16_MAX);
            }
            n_prefilled += n_fill;
        } else {
            for (int32_t e = 0; e < n_fill; ++e) {
                mc->fill_slot(*l, e, e);
            }
        }
        mc->flush_tables(*l);
        if (params.debug) {
            LLAMA_LOG_INFO("%s: layer %d: %d slots x %zu KiB on %s, %d pre-filled\n", __func__, c.il, l->n_slots,
                    slab / 1024, ggml_backend_buft_name(c.buft), n_fill);
        }
        mc->by_up[l->up_src] = l.get();
        mc->by_il[l->il]     = l.get();
        mc->layers.push_back(std::move(l));
    }
    if (mc->layers.empty()) {
        LLAMA_LOG_INFO("%s: MoE cache off (budget too small for %d slots in any layer)\n", __func__, params.min_slots);
        return nullptr;
    }
    mc->flush_all();
    LLAMA_LOG_INFO("%s: MoE cache on: %zu layers, %zu MiB of slots, max batch %d, %d inserts/layer/step, %d MiB/step cap, "
            "fill share %.2f (doorbell) / %.2f (stock) at %.1f GB/s, policy %s%s\n",
            __func__, mc->layers.size(), total_alloc / (1024*1024), params.max_batch, params.inserts, params.step_mib,
            params.fill_share_db, params.fill_share_stock, params.pcie_gbps, params.policy == 1 ? "LFRU" : "LRU",
            n_prefilled ? (", " + std::to_string(n_prefilled) + " experts pre-filled from the profile").c_str() : "");

    mc->worker = std::thread(&llama_moe_cache::worker_loop, mc.get());
    return mc;
}

llama_moe_cache::~llama_moe_cache() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stop = true;
    }
    cv.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
    if (params.stats_every > 0 || params.debug) {
        log_stats();
    }
    if (!params.profile_path.empty()) {
        save_profile();
    }
    // layers (pools) are freed before the upload backends (member order)
    layers.clear();
}

void llama_moe_cache::save_profile() const {
    const std::string tmp = params.profile_path + ".tmp";
    std::ofstream f(tmp);
    if (!f) {
        LLAMA_LOG_WARN("%s: cannot write the MoE cache profile %s\n", __func__, tmp.c_str());
        return;
    }
    f << "moe-cache-profile 1 " << layers.size() << " " << (layers.empty() ? 0 : layers[0]->n_expert) << "\n";
    for (const auto & l : layers) {
        f << l->il;
        for (int64_t e = 0; e < l->n_expert; ++e) {
            f << " " << (e < (int64_t) l->expert_uses.size() ? l->expert_uses[e] : 0u);
        }
        f << "\n";
    }
    f.close();
    if (std::rename(tmp.c_str(), params.profile_path.c_str()) != 0) {
        LLAMA_LOG_WARN("%s: cannot move %s into place\n", __func__, tmp.c_str());
        return;
    }
    LLAMA_LOG_INFO("%s: MoE cache profile written to %s (%zu layers, %llu steps)\n", __func__, params.profile_path.c_str(),
            layers.size(), (unsigned long long) n_steps);
}

bool llama_moe_cache::alloc_layer(llama_moe_cache_layer & l, ggml_backend_buffer_type_t buft, int32_t n_slots, table_block & tb, size_t tb_index) {
    ggml_init_params ip = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    l.ctx.reset(ggml_init(ip));
    if (!l.ctx) {
        return false;
    }
    ggml_context * ctx = l.ctx.get();
    // one padding slab past the last slot: the MMQ path may read a few bytes past the last expert
    l.up_c   = ggml_new_tensor_3d(ctx, l.up_src->type,   l.up_src->ne[0],   l.up_src->ne[1],   n_slots + 1);
    l.gate_c = ggml_new_tensor_3d(ctx, l.gate_src->type, l.gate_src->ne[0], l.gate_src->ne[1], n_slots + 1);
    l.down_c = ggml_new_tensor_3d(ctx, l.down_src->type, l.down_src->ne[0], l.down_src->ne[1], n_slots + 1);
    l.gpu_table = tb.views[2 * tb_index];
    l.cpu_table = tb.views[2 * tb_index + 1];
    l.tb_block  = (size_t) (&tb - tables.data());
    l.tb_index  = tb_index;
    ggml_format_name(l.up_c,      "blk.%d.moe_cache_up",    l.il);
    ggml_format_name(l.gate_c,    "blk.%d.moe_cache_gate",  l.il);
    ggml_format_name(l.down_c,    "blk.%d.moe_cache_down",  l.il);
    ggml_format_name(l.gpu_table, "blk.%d.moe_cache_gpu_t", l.il);
    ggml_format_name(l.cpu_table, "blk.%d.moe_cache_cpu_t", l.il);

    l.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    if (!l.buf) {
        return false;
    }
    // weights usage: the scheduler runs the slot mul_mat_id and the table get_rows on this device
    ggml_backend_buffer_set_usage(l.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    l.n_slots = n_slots;
    l.slot_expert.assign(n_slots, -1);
    l.slot_last_use.assign(n_slots, 0);
    l.slot_hits.assign(n_slots, 0);
    l.slot_in_flight.assign(n_slots, 0);
    l.expert_slot.assign(l.n_expert, -1);
    l.miss_count.assign(l.n_expert, 0);
    l.expert_pending.assign(l.n_expert, 0);
    l.expert_uses.assign(l.n_expert, 0);
    l.obs.assign((size_t) params.max_batch * 64 * 8, 0); // room for 8 ubatches of max_batch x 64 routed rows
    l.obs_len = 0;

    // zero the padding slabs
    ggml_backend_tensor_memset(l.up_c,   0, (size_t) n_slots * l.up_c->nb[2],   l.up_c->nb[2]);
    ggml_backend_tensor_memset(l.gate_c, 0, (size_t) n_slots * l.gate_c->nb[2], l.gate_c->nb[2]);
    ggml_backend_tensor_memset(l.down_c, 0, (size_t) n_slots * l.down_c->nb[2], l.down_c->nb[2]);
    return true;
}

// synchronous create-time fill (the static gate instrument); residency bookkeeping included
void llama_moe_cache::fill_slot(llama_moe_cache_layer & l, int32_t expert, int32_t slot) {
    GGML_ASSERT(expert >= 0 && expert < l.n_expert && slot >= 0 && slot < l.n_slots);
    const ggml_tensor * srcs[3] = { l.up_src, l.gate_src, l.down_src };
    ggml_tensor *       dsts[3] = { l.up_c,   l.gate_c,   l.down_c   };
    for (int i = 0; i < 3; ++i) {
        const size_t nb = srcs[i]->nb[2];
        GGML_ASSERT(nb == dsts[i]->nb[2]);
        ggml_backend_tensor_set(dsts[i], (const char *) srcs[i]->data + (size_t) expert * nb, (size_t) slot * nb, nb);
    }
    if (l.slot_expert[slot] >= 0) {
        l.expert_slot[l.slot_expert[slot]] = -1;
    }
    l.slot_expert[slot]   = expert;
    l.expert_slot[expert] = slot;
}

// worker-side copy: async on the upload backend, no bookkeeping (step() publishes)
void llama_moe_cache::copy_slot(ggml_backend_t backend, llama_moe_cache_layer & l, int32_t expert, int32_t slot) {
    const ggml_tensor * srcs[3] = { l.up_src, l.gate_src, l.down_src };
    ggml_tensor *       dsts[3] = { l.up_c,   l.gate_c,   l.down_c   };
    // TASKS #164 S7.2: with page-locked sources these copies are DMA transfers on the copy engine, and every other
    // host->device transfer of the step (batch inputs, masks, the draft head's exchange) queues behind the one in
    // flight; a 10 MB expert holds the engine ~1 ms, a 512 KiB chunk ~50 us
    const size_t chunk = params.fill_chunk_kib > 0 ? (size_t) params.fill_chunk_kib * 1024 : 0;
    for (int i = 0; i < 3; ++i) {
        const size_t nb = srcs[i]->nb[2];
        const char * src = (const char *) srcs[i]->data + (size_t) expert * nb;
        const size_t dst_off = (size_t) slot * nb;
        if (chunk == 0 || nb <= chunk) {
            ggml_backend_tensor_set_async(backend, dsts[i], src, dst_off, nb);
            continue;
        }
        for (size_t off = 0; off < nb; off += chunk) {
            const size_t n = std::min(chunk, nb - off);
            ggml_backend_tensor_set_async(backend, dsts[i], src + off, dst_off + off, n);
        }
    }
}

void llama_moe_cache::flush_tables(llama_moe_cache_layer & l) {
    table_block & tb = tables[l.tb_block];
    int32_t * gpu = tb.shadow.data() + (2 * l.tb_index)     * (size_t) l.n_expert;
    int32_t * cpu = tb.shadow.data() + (2 * l.tb_index + 1) * (size_t) l.n_expert;
    for (int64_t e = 0; e < l.n_expert; ++e) {
        const int32_t s = l.expert_slot[e];
        gpu[e] = s >= 0 ? s : LLAMA_EXPERT_SLOT_SKIP;
        cpu[e] = s >= 0 ? LLAMA_EXPERT_SLOT_SKIP : (int32_t) e;
    }
    tb.dirty = true;
}

void llama_moe_cache::flush_all() {
    for (auto & tb : tables) {
        if (!tb.dirty || tb.all == nullptr) {
            continue;
        }
        ggml_backend_tensor_set(tb.all, tb.shadow.data(), 0, tb.shadow.size() * sizeof(int32_t));
        tb.dirty = false;
    }
}

const llama_moe_cache_layer * llama_moe_cache::lookup(const ggml_tensor * up_exps) const {
    auto it = by_up.find(up_exps);
    return it == by_up.end() ? nullptr : it->second;
}

void llama_moe_cache::observe(ggml_backend_sched_t sched, const std::vector<std::pair<int, ggml_tensor *>> & ids) {
    for (const auto & [il, t] : ids) {
        auto it = by_il.find(il);
        if (it == by_il.end() || t == nullptr) {
            continue;
        }
        llama_moe_cache_layer & l = *it->second;
        const size_t n = (size_t) ggml_nelements(t);
        if (l.obs_len + n > l.obs.size()) {
            n_obs_dropped++;
            continue;
        }
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, t);
        if (backend == nullptr) {
            n_obs_dropped++;
            continue;
        }
        ggml_backend_tensor_get_async(backend, t, l.obs.data() + l.obs_len, 0, n*sizeof(int32_t));
        l.obs_len += n;
    }
}

void llama_moe_cache::step() {
    n_steps++;

    // TASKS #164 S7.2: the step clock for the fill budget. Gaps over 2 s (idle server) and the first call are not steps.
    {
        const int64_t now = ggml_time_us();
        if (t_last_step_us > 0) {
            const double d = (double) (now - t_last_step_us);
            if (d < 2e6) {
                step_us_ema = step_us_ema > 0 ? 0.8 * step_us_ema + 0.2 * d : d;
            }
        }
        t_last_step_us = now;
    }

    // 1) publish the uploads the worker completed (their slots were unreferenced since eviction)
    std::vector<job> finished;
    {
        std::lock_guard<std::mutex> lock(mtx);
        finished.swap(done);
    }
    std::vector<bool> dirty(layers.size(), false);
    for (const job & j : finished) {
        llama_moe_cache_layer & l = *layers[j.layer];
        if (l.slot_expert[j.slot] >= 0) {
            l.expert_slot[l.slot_expert[j.slot]] = -1;
        }
        l.slot_expert[j.slot]      = j.expert;
        l.expert_slot[j.expert]    = j.slot;
        l.slot_in_flight[j.slot]   = 0;
        l.expert_pending[j.expert] = 0;
        l.slot_last_use[j.slot]    = n_steps;
        l.slot_hits[j.slot]        = 0;
        l.miss_count[j.expert]     = 0;
        dirty[j.layer] = true;
        n_fills++;
    }

    // 2) consume the observations: hits refresh recency, misses accumulate demand
    std::vector<std::vector<int32_t>> cands(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        llama_moe_cache_layer & l = *layers[li];
        auto & cand = cands[li];
        for (size_t i = 0; i < l.obs_len; ++i) {
            const int32_t e = l.obs[i];
            if (e < 0 || e >= l.n_expert) {
                continue;
            }
            const int32_t s = l.expert_slot[e];
            if (l.expert_uses[e] < UINT32_MAX) l.expert_uses[e]++;
            if (s >= 0) {
                l.slot_last_use[s] = n_steps;
                if (l.slot_hits[s] < UINT16_MAX) l.slot_hits[s]++;
                n_hits++;
            } else {
                if (l.miss_count[e] < UINT16_MAX) l.miss_count[e]++;
                n_misses++;
                if (!l.expert_pending[e] && std::find(cand.begin(), cand.end(), e) == cand.end()) {
                    cand.push_back(e);
                }
            }
        }
        l.obs_len = 0;
        if ((n_steps % 64) == 0) {
            for (auto & h : l.slot_hits) h >>= 1; // age the heat so a formerly hot expert can leave
            if (params.policy == 1) {
                for (auto & m : l.miss_count) m >>= 1; // and the demand, so the admission test compares like with like
            }
        }
        // most-demanded first
        std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) { return l.miss_count[a] > l.miss_count[b]; });
    }

    // schedule uploads round-robin over the layers so the per-step byte cap is shared fairly
    size_t step_bytes = 0;
    size_t step_cap = (size_t) params.step_mib * 1024 * 1024;
    // TASKS #164 S7.2 (L3): the fills may use only a share of the step's PCIe time - larger with the doorbell (its
    // handoffs bypass the link), small on the stock split path (its per-layer handoffs queue behind every 10 MB copy)
    if (step_us_ema > 0) {
        const double share = doorbell_active ? params.fill_share_db : params.fill_share_stock;
        const double dyn   = share * step_us_ema * (double) params.pcie_gbps * 1e3; // GB/s = KB/us
        step_cap = std::min(step_cap, (size_t) std::max(dyn, 1.0));
    }
    dyn_cap_last = step_cap;
    std::vector<job> scheduled;
    std::vector<size_t> next(layers.size(), 0);
    // TASKS #164 S7.1 (impl doc section 6, L2): slots whose upload has not landed are dead capacity (no hits, no
    // eviction). When the worker falls behind - pageable copies under the doorbell's executor load piled up 757 of 975
    // slots on GLM - stop scheduling for that layer until its backlog drains, instead of killing more slots.
    std::vector<int32_t> in_flight(layers.size(), 0);
    for (size_t li = 0; li < layers.size(); ++li) {
        const llama_moe_cache_layer & l = *layers[li];
        for (int32_t s = 0; s < l.n_slots; ++s) {
            in_flight[li] += l.slot_in_flight[s];
        }
    }
    const int32_t in_flight_cap = 2 * std::max(1, params.inserts);
    for (int round = 0; round < params.inserts && step_bytes < step_cap; ++round) {
        for (size_t li = 0; li < layers.size() && step_bytes < step_cap; ++li) {
            llama_moe_cache_layer & l = *layers[li];
            auto & cand = cands[li];
            if (in_flight[li] >= in_flight_cap) {
                n_stalled++;
                continue;
            }
            const size_t slab = (size_t) l.up_src->nb[2] + (size_t) l.gate_src->nb[2] + (size_t) l.down_src->nb[2];
            if (step_bytes + slab > step_cap) {
                break;
            }
            while (next[li] < cand.size()) {
                const int32_t e = cand[next[li]++];
                // a free slot admits on the first miss; a full pool needs a repeat miss
                int32_t victim = -1;
                for (int32_t s = 0; s < l.n_slots; ++s) {
                    if (l.slot_expert[s] < 0 && !l.slot_in_flight[s]) { victim = s; break; }
                }
                if (victim < 0) {
                    if (l.miss_count[e] < 2) {
                        continue;
                    }
                    int32_t cold = -1, any = -1;
                    uint64_t cold_t = UINT64_MAX, any_t = UINT64_MAX;
                    if (params.policy == 1) {
                        // LFRU: the coldest slot by aged heat, oldest use among equals
                        uint32_t best_h = UINT32_MAX;
                        for (int32_t s = 0; s < l.n_slots; ++s) {
                            if (l.slot_in_flight[s] || l.slot_last_use[s] == n_steps) {
                                continue;
                            }
                            if (l.slot_hits[s] < best_h || (l.slot_hits[s] == best_h && l.slot_last_use[s] < any_t)) {
                                best_h = l.slot_hits[s]; any_t = l.slot_last_use[s]; any = s;
                            }
                        }
                        victim = any;
                        // admission: a miss replaces a resident expert only when its recent demand beats that expert's heat
                        if (victim >= 0 && l.miss_count[e] <= l.slot_hits[victim]) {
                            n_admit_skipped++;
                            continue;
                        }
                    } else {
                        // LRU among resident, not in flight, not hit this step; cold slots first
                        for (int32_t s = 0; s < l.n_slots; ++s) {
                            if (l.slot_in_flight[s] || l.slot_last_use[s] == n_steps) {
                                continue;
                            }
                            if (l.slot_last_use[s] < any_t) { any_t = l.slot_last_use[s]; any = s; }
                            if (l.slot_hits[s] <= params.hot_uses && l.slot_last_use[s] < cold_t) { cold_t = l.slot_last_use[s]; cold = s; }
                        }
                        victim = cold >= 0 ? cold : any;
                    }
                    if (victim < 0) {
                        next[li] = cand.size(); // nothing evictable this step
                        break;
                    }
                    // evict now: the table entry is cleared before the next graph can run
                    l.expert_slot[l.slot_expert[victim]] = -1;
                    l.slot_expert[victim] = -1;
                    dirty[li] = true;
                    n_evict++;
                }
                l.slot_in_flight[victim] = 1;
                l.expert_pending[e]      = 1;
                in_flight[li]++;
                scheduled.push_back({ li, e, victim });
                step_bytes += slab;
                break; // one upload per layer per round
            }
        }
    }

    // 3) the changed layers' tables into the host shadow, ONE device copy per table block, then the copies to the worker
    for (size_t li = 0; li < layers.size(); ++li) {
        if (dirty[li]) {
            flush_tables(*layers[li]);
        }
    }
    flush_all();
    if (!scheduled.empty()) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            for (const job & j : scheduled) {
                todo.push_back(j);
            }
        }
        cv.notify_one();
    }

    if (params.stats_every > 0 && (n_steps % params.stats_every) == 0) {
        log_stats();
    }
}

void llama_moe_cache::worker_loop() {
    std::vector<job> batch;
    std::vector<ggml_backend_t> touched;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&] { return stop || !todo.empty(); });
            if (stop) {
                return;
            }
            batch.assign(todo.begin(), todo.end());
            todo.clear();
        }
        touched.clear();
        // TASKS #164 S7.2: with page-locked sources these are DMA commands; a whole batch enqueued at once makes the
        // compute stream's own small host->device copies (the step's inputs) wait behind all of it when the two streams
        // share a hardware channel (+9-16 ms per verify step on Flash-Next). Bound the depth: synchronize after every
        // `fill_depth` experts so at most that many are queued on the engine.
        int32_t in_queue = 0;
        for (const job & j : batch) {
            llama_moe_cache_layer & l = *layers[j.layer];
            copy_slot(l.fill_backend, l, j.expert, j.slot);
            if (std::find(touched.begin(), touched.end(), l.fill_backend) == touched.end()) {
                touched.push_back(l.fill_backend);
            }
            if (params.fill_depth > 0 && ++in_queue >= params.fill_depth) {
                ggml_backend_synchronize(l.fill_backend);
                in_queue = 0;
            }
        }
        for (ggml_backend_t b : touched) {
            ggml_backend_synchronize(b);
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            done.insert(done.end(), batch.begin(), batch.end());
        }
    }
}

void llama_moe_cache::log_stats() {
    const uint64_t probes = n_hits + n_misses;
    size_t resident = 0, pending = 0;
    for (const auto & l : layers) {
        for (int32_t s = 0; s < l->n_slots; ++s) {
            resident += l->slot_expert[s] >= 0;
            pending  += l->slot_in_flight[s];
        }
    }
    LLAMA_LOG_INFO("moe-cache: step %llu hit %llu / %llu (%.1f%%) fills %llu evict %llu resident %zu in-flight %zu stalled %llu admit-skipped %llu cap %zu MiB step %.1f ms obs-dropped %llu\n",
            (unsigned long long) n_steps, (unsigned long long) n_hits, (unsigned long long) probes,
            probes ? 100.0 * (double) n_hits / (double) probes : 0.0,
            (unsigned long long) n_fills, (unsigned long long) n_evict, resident, pending, (unsigned long long) n_stalled,
            (unsigned long long) n_admit_skipped, dyn_cap_last / (1024*1024), step_us_ema / 1000.0,
            (unsigned long long) n_obs_dropped);
}
