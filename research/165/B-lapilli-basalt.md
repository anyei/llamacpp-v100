# B — Lapilli (V100 port) and Basalt: how they run DeepSeek-V4.1-Flash, and what to port

Source: host 10.5.6.2, read-only.
- `L:` = `~/server/services/lapilli-v100` at HEAD `c9618b44` (v0.12).
- `B:` = `~/server/services/basalt` at HEAD `0c1d5db48`.
- Logs: `L:data/.cache/basalt/{0ecd8516ef87e886,6e7b1fa004312eaf}/engine.log` (the user's runs, Dec 11-16).
- Compose: `L:docker-compose.yml`. The served pack is **ISTA-DASLab GSQ-RCO IQ2_XXS**, `--kv fp16`, `--max-context 132000`, DSpark on (`L:docker-compose.yml:1,41,95-115`).

Anything not checked in code or logs is marked **UNVERIFIED**.

---

## 0. Numbers that frame everything

| Fact | Value | Where |
|---|---|---|
| Expert size in the user's Lapilli pack | **≈8.6 MB** (123.0 GiB RAM tier / (40×384)) | engine.log `RAM expert tier 123.0 GiB (384 of 384 experts per layer)` |
| Expert size in our UD-Q4_K_XL 1214 file | ≈18.8 MB (MXFP4) | task brief |
| VRAM slots, 1 V100, drafter on | 66 per layer (17%), 21.14 GiB | log `VRAM expert tier 21.14 GiB, 66 of 384 experts per layer` |
| VRAM slots, 1 V100, drafter off | 73 per layer, 23.38 GiB | log 12-16 04:30:53 |
| Dense weights on GPU | 5.46 GiB (921 tensors) | log |
| CPU pool | 47 workers (48 physical cores minus the host thread, both sockets) | log `CPU pool 47 workers` |
| 1 GPU, steady decode | 79.8% VRAM hits, 5.1% bus copies, 15.1% CPU; **promoted 90,766 of 1,553,336 lookups (5.8%)**; bus share pinned at the 15% floor | log 12-16 05:02:44 `TIER final` |
| 2 GPUs (peer) | 54.3% main card, 39.9% second card, 1.3% bus, 4.4% CPU; promoted 1.7% | log 12-16 13:28:32 |
| Drafter block on V100 | 3.31–3.34 ms (stages 2.47, head 0.85) | log `drafter: 3364 blocks, 3.31 ms each` |

So Lapilli moves **2.2× fewer bytes per expert** than our file must. It also gets 2.5× more VRAM slots per layer (66 vs about 26 for us: ~20 GB free / 18.8 MB / 40 layers; **UNVERIFIED**, depends on our dense size). Any "beat Lapilli" plan has to make up for that gap with better scheduling, not just copy it.

---

## 1. The decode hot path, per token

### 1.1 Layer loop and GPU/CPU split

Driver: `Session::step_impl` (`L:src/models/deepseek41/session.cpp:2009`). Layer loop at `:2071-2161`.

**Before layer 0**
- Embeddings are built on the host. Each row is copied into the 4 hyper-connection streams, then one H2D copy (`session.cpp:2037-2046`).
- Engram row reads for the first Engram layer are issued before layer 0 (`:2052-2059`). The other Engram layer's reads go out right after layer 0's head is launched (`:2119/:2124 engram_ask(false)`).

**Per layer: the "head" (GPU)** — `enqueue_head`, `session.cpp:1613-1698`
1. Previous layer's tail, then the hyper-connection collapse and RMS norm on the main stream. The mHC "mixes" run on a low-priority side stream `mix_st_` (`:1648-1660`, streams made at `:242-251`).
2. Attention: `ops_->attention` → `attn_rows`, `L:src/models/deepseek41/ops_kernels.cpp:656-778`.
   - Steps: window-latent MMVQ, kv ring write, compressor (kv-source layers only), indexer (index-source layers only), query path, `sparse_mqa` over 128 window rows + top-512 compressed rows, grouped output.
   - The compressor and indexer run on a branch stream `br_[1]` beside the query path (`:685-746`).
3. The FFN collapse and norm. The expert input rows are then written as fp32 **and** q8_1 into **mapped host memory**, on a side stream (`stage_rows`, `ops_kernels.cpp:865-868`).
4. Router. Then `stage_ids` writes the top-k ids into mapped host memory with a kernel (`:870-872`; `session.cpp:1680-1696`).
5. With graphs on, the **shared expert** goes into the same graph. It needs no routing, so it runs while the host looks up placements (`session.cpp:1694-1697`).

**Per layer: routed experts (host thread)** — `routed_run`, `ops_kernels.cpp:1062-1197` (T=1); `routed_shared_window`, `:894-1036` (verify windows)
1. `tier_->pump(tl,0)` retires finished promotions (`:1078`).
2. `await_ids`: the host **busy-spins on the mapped id words**. There is no stream sync (`:1040-1058`; a `cudaStreamQuery` submits the work first, and it falls back to a sync after 4M spins).
3. `tier_->lookup` classifies each id (`L:src/core/expert_tier.cpp:874-918`):
   - VRAM hit (`res_[idx]>=0`);
   - second-card hit;
   - RAM/file miss. A miss sets `again` = repeat miss within 64 tokens (`tier_policy.hpp:12,49-52`).
4. `tier_->fetch` sends part of the RAM misses over PCIe (§1.3).
5. If any misses remain for the CPU, `start_cpu` quantizes the activation once and starts the CPU pool batch without blocking (`expert_tier.cpp:996-1014`).
6. GPU share: one grouped kernel `native_expert_grouped_clamped` over the hit experts (`ops_kernels.cpp:1121-1151`).
   - It is captured once into a graph **per (layer, number of hits)** (`sc_->share_g[il*(kMaxK+1)+nhits]`, `:1130-1149`).
   - The plan (expert pointers, rows) lives in mapped host memory and is read at replay (`:1122`, comment `:785-787`).
   - Experts fetched over the bus run in a second plan after `await_fetch` (`:1153-1160`).
7. **Flag-word join** (`:1172-1180`, §1.4). It enqueues `wait_word(d_join_, seq)` and then `weighted_sum_row_ptrs`. CPU rows are read **zero-copy** from mapped host memory: `d_rows_` = device pointer of `h_rows_` (`:819-829, 1173-1174`).
8. Host `join.now()` → `finish_cpu` waits for the pool and updates the adaptive bus share (`expert_tier.cpp:1059-1074`). Then come `promote`, `jw.raise()`, `mark_gap`, `pump(-1,3)` (`ops_kernels.cpp:1181-1194`).

**Per layer: the "tail"** (GPU): `hc_post` expansion. It is captured into the **next** layer's head graph (`run_head(..., with_prev_tail)`, `session.cpp:1702-1712, 1738-1745`).

**After layer 39**: head norm, Q6_K output matrix, argmax/sampler, D2H of the token, then `cudaStreamSynchronize` — once per token (`session.cpp:2163-2193`). At the end of the window `end_window()` issues **all** queued promotion pieces (`ops_kernels.cpp:398-400`).

**What is on the GPU vs the CPU**
- GPU: everything except two things — the CPU's share of routed experts (§1.5), and the Engram row fetch + host dequant (§4).
- The host thread does, per layer: one spin-wait on ids, the tier bookkeeping, then launches the hit-expert graph, the wait kernel and the sum.
- So there is **one GPU→host→GPU round trip per layer**, 40 per token, but no blocking `cudaStreamSynchronize` inside the layer loop.

### 1.2 How experts are chosen for VRAM

**At start**
- An offline per-layer routing-frequency profile `L:data/profiles/deepseek41-40x384.prof` ranks experts (`ExpertTier::load_rank`, `expert_tier.cpp:721-735`).
- `plan_homes` decides homes versus copies (`L:include/basalt/core/tier_policy.hpp:70-81`).
  - If RAM holds every expert, the main card keeps **copies** of the RAM tier's head (log: `main card 0, ... RAM 384, ... copies 66`).
  - Otherwise it keeps **homes** (experts that live only in VRAM).
- `seed_copies` fills each layer's slots with the top-ranked experts (`expert_tier.cpp:746-766`).
- The slot count is uniform per layer. `layer_weights` exists (`expert_tier.cpp:737-743`, `tier_policy.hpp:197-228`) but deepseek41 does not set it.

**Slot count**: `--expert-cache auto` fills free VRAM above `--vram-reserve-mib`. The user uses 700 MiB. That gives 66/layer with the drafter, 73 without.

**Promotion (dynamic, per token)**
- Admission: a CPU-computed miss is promoted if it is a **repeat miss within 64 tokens** (`lk.again`, `expert_tier.cpp:908-910`, `tier_policy.hpp:12`) **and** its lookup count beats the victim's by `kAdmitMargin=2` (`expert_tier.cpp:1414-1430`; `L:src/models/deepseek41/model.cpp:34-46,282-284`).
- Victim: `oldest_slot` (`expert_tier.cpp:1076-1107`).
  - With `victim_half_life=256`, victims are chosen by a 4-bit look counter (cap 15, `tier_policy.hpp:36-47`), halved every 256 tokens (`begin_token`, `:861-870`), with LRU as the tie-break.
  - Slots used by the current lookup are never evicted.
  - `forget_use()` clears the counters at the first chunk of every prompt (`session.cpp:505`, `:1321`).
- Claim budget: `kClaimsPerRow=128` per token row (`model.cpp:35`).
- **Copies**:
  - Queued (`claim(...later=true)`, `expert_tier.cpp:1137-1177`) and issued on `copy_stream_` in 1 MiB pieces (`kPieceBytes`).
  - `mark_gap` records an event behind the layer's sum, so copies start behind it and overlap the next layer's attention (`:1179-1183, 1205-1267`).
  - `pump(-1,3)` lets 3 pieces out per layer (`ops_kernels.cpp:1194`); `end_window` flushes the rest.
  - **But** `land(layer)` runs at that layer's next lookup and calls `cudaEventSynchronize` on every pending copy into that layer (`expert_tier.cpp:805-818`). It first drains that layer's queued copies whole (`issue`, `:1258-1260`). **A promotion that has not landed blocks the host at that layer's next lookup.**

**Measured churn**: 1 GPU, 5.8% of lookups promoted. That is about 14 promotions/token × 8.6 MB ≈ 120 MB/token ≈ **18 ms of PCIe per token at 6.7 GB/s**, about half of a 35-40 ms token. The figure is from the TIER line; the per-token split is **UNVERIFIED** (the line covers the whole run).

### 1.3 Miss split, CPU vs PCIe (adaptive share)

`fetch_impl`, `expert_tier.cpp:1293-1404`:
- Only RAM-pinned misses are eligible. File-backed misses always go to the CPU.
- How many go over the bus: `adaptive_bus_count(pinned, file, share)` (`tier_policy.hpp:277-285`).
  - `share` is per regime: windows ≤2 rows, and wider windows (`:262-271`).
  - It starts at 0.50, steps ±0.005, and is clamped to [0.15, 0.75]. Basalt raised the max to 0.85 (`B:include/basalt/core/tier_policy.hpp:264`).
  - **It always fetches at least 1 "probe" expert when ≥2 misses and ≥1 pinned** (`:280-281`).
- Order: in verify windows, experts shared by more rows go first, then repeat misses (`:1323-1338`).
- A bus-fetched expert **claims a permanent slot** (`claim(..., whole=true)` on `fetch_stream_`, `:1368-1372`). The fetch doubles as a promotion.
- Basalt (after Lapilli's base) added non-evicting `fetch_scratch` (6-12 scratch slots) for cold misses (`B:src/models/deepseek41/model.cpp:302-307`, commit `5e3506f9e`). Lapilli v0.12 does not have it.
- Update rule (`finish_cpu`, `expert_tier.cpp:1059-1074`): when the CPU share joins, if the fetch event is still not done, the bus was too slow → share −0.005; else +0.005 (`tier_policy.hpp:289-292`).
- On the user's V100 it stays at the **floor** (`bus 15%/15%` in both logs).

**Implication (inference, UNVERIFIED by timing):**
- At the floor, any layer with ≥2 misses still puts **one whole-expert H2D copy on the critical path**: 8.6 MB / 6.7 GB/s ≈ 1.3 ms. The weighted sum waits for the fetched expert's GPU compute (`await_fetch`, `ops_kernels.cpp:1153-1160`).
- The CPU would take about 0.1-0.3 ms for that same expert.
- On PCIe Gen3 x8 the probe fetch is a net loss per layer. It is only paid back because it also promotes.
- For our 18.8 MB experts it would cost ~2.8 ms per layer.

### 1.4 Flag-word joins / GPU-CPU sync

- **Host waits on the GPU**:
  - Spins on mapped `h_ids_` (sentinel `kIdPending`) written by a copy kernel — `await_ids`, `ops_kernels.cpp:1040-1058`.
  - Experts' input rows: `stage_rows` writes fp32 to `d_x_host_` (mapped) and q8_1 to the device (`:865-868`).
  - The routing-plan words go out through mapped memory, not the copy engine, "so no copy-engine job queues behind the promotion copies" (comment at `:864`, `:785-787`).
- **GPU waits on the host**:
  - `kernels::wait_word(d_join_, value)` is a 1-thread kernel spinning on a mapped host word (`L:src/kernels/cuda/elementwise.cu:223-231`).
  - It is enqueued before the weighted sum (`ops_kernels.cpp:1175-1180`).
  - The host raises it with a release fence (`JoinWord::raise`, `L:include/basalt/core/expert_tier.hpp:143-154`) after the CPU and second-card rows land.
  - So the sum and the next layer's launches are queued **before** the CPU finishes ("off the path from the last rows to the sum", `:1170-1171`).
- Per layer the critical path is `max(GPU hit experts, CPU share, bus fetch)` → sum. The GPU sits idle while the CPU share or a bus fetch is longer than the hits.

### 1.5 CPU expert pool and thread layout

`L:src/kernels/cpu/pool.cpp`, `L:include/basalt/kernels/cpu/pool.hpp`:
- Workers: one per **physical** core, minus the host thread. The default is all physical cores (`pool.cpp:31-54`; the header explains SMT avoidance at `pool.hpp:56-60`). On this host that is 47 workers across **both sockets**.
- **No NUMA binding** for deepseek41:
  - L3/CCX grouping (`split_by_groups`) is only called by hy4flash (`L:src/models/hy4flash/session.cpp:3292`).
  - No `mbind`/`set_mempolicy` anywhere in `src/` or `include/` (grep empty).
  - The RAM tier is an anonymous region plus `cudaHostRegister` (`L:src/core/pinned.cu:53-78`, `L:src/core/ram_load.cpp:165-241`).
  - **On this host node0 is 37 GB/s, so roughly half the CPU expert bytes come from the slow node (UNVERIFIED placement; first-touch by the loader decides).**
- Protocol:
  - Flat batch per layer; a CAS-claimed `epoch|n|index` head word, no ring (`pool.hpp:1-20`).
  - The host thread joins the drain (`pool.hpp:79`).
  - Gate/up then down are **fused with no barrier**: an expert's down tasks start once its own gate/up parts are done (`split_multi_batch`, `pool.cpp:630-652`).
  - Tasks per thread: 8 on AVX2 (`pool.hpp:143-144`).
  - Parked workers spin with `_mm_pause`, yield every 50 µs, and sleep after 20 ms idle (`pool.hpp:161-175`, `pool.cpp:159-191`).
- Kernels: native AVX2 per format, bitwise equal per token to ggml's vec_dot. Example: MXFP4 `mxfp4_256_gu_rows`/`down_rows` (`L:src/kernels/cpu/native_expert.cpp:491-493,544-545`, `L:src/kernels/cpu/mxfp4_avx2_rows.inc`). Activations go to Q8_K (i-quants) or Q8_0 (MXFP4) (`docs/precision/deepseek41.md:20-21`).
- A verify window gives each expert job up to `MAXT=8` rows, so the weights are read once for all rows (`expert_tier.cpp:1030-1057`; `expert.hpp:74`).

### 1.6 CUDA graphs

- Per (lossy, T, layer, with-prev-tail) head graph and per (T, layer) tail graph (`session.cpp:1716-1745`, arrays at `:258-259`). The prev layer's tail is captured into the next head.
- Hit-expert graph per (layer, nhits) (`ops_kernels.cpp:1130-1149`).
- Graph priority uses node priority (`cudaGraphInstantiateFlagUseNodePriority`, `session.cpp:1728`).
- docs: graphs off = −5.7%; cutting the graph in 2-3 = +0.1% (`L:docs/v100.md:136`).

### 1.7 Next-layer prefetch?

- **No routed-expert prefetch for the next layer.** Routing is not known ahead, and upstream's "early copy of the router's choices" is off on V100 (`L:docs/v100.md:117-120`).
- What does run ahead:
  - Promotions behind the sum (`mark_gap`).
  - The **next Engram layer's projection** on a side stream one layer early (`session.cpp:1514-1516, 2141-2152`).
  - Row 0's embedding and Engram reads made while the drafter runs (`prepare_row0`, `:1577-1594`).

---

## 2. Why decode drops after long prompts

Main cause (from code and logs): **the VRAM expert tier is emptied by the prompt and comes back cold.**

1. A prompt of ≥4,096 tokens (`kLendTierTokens`, `session.cpp:46`) calls `lend_tiers()` → `ExpertTier::lend_all()` (`session.cpp:518-536,1260-1266`; `expert_tier.cpp:1508-1523`). It clears `res_`/`owner_` and closes the slot arena so the prompt workspaces can use the VRAM. docs: "a main card without homes gives back all its slots. Afterwards the same number of slots reopens, **empty**, and refills from routing order" (`L:docs/models/deepseek41.md:88-91`).
2. `reclaim()` is called with the default `restore=false` (`expert_tier.hpp:226`; calls at `session.cpp:914,997,1287,1348`). The recall/restore logic exists (`expert_tier.cpp:1432-1491`) but is not used here. The tier does **not** re-seed the profile-ranked experts.
3. `forget_tier_use()` also wipes the look counters at the prompt's first chunk (`session.cpp:505`).
4. The refill is promotion-driven (§1.2).
   - A cold tier means ~100% misses, then many claims per token (cap 128/row).
   - Each layer's lookup **synchronously waits** for its previous promotions to land (`land()` → `cudaEventSynchronize`, `expert_tier.cpp:805-818`).
   - So for the first tens to hundreds of tokens the PCIe link (6.7 GB/s) sets the speed: refilling 66×40 slots × 8.6 MB ≈ 22.7 GB ≈ 3.4 s of pure bus time. Meanwhile the CPU computes most experts.
5. Also, the compressed caches grow into tier memory. Logs: `the compressed caches took the VRAM tier's slots at 53248 positions` → `takes back 70 of its 73 slots per layer`. That is −4% slots at ~50k with `--kv fp16` (3,200 B/position, `docs/models/deepseek41.md:62-63`). This is minor.

The attention/indexer cost grows too, but is a small part (code-backed, magnitude **UNVERIFIED**):
- **KV layout**: only layers **2, 8, 14, 20** own compressed caches (`kSplitCuts`, `L:src/models/deepseek41/context_policy.hpp:33-41`). Every later layer reads its source's rows (`kv_source`, `ops_kernels.cpp:88-93`).
- Index sources are 2, 8, 14, 20, 24, 28, 32, 36. Layers 2/8/14 score **all** visible rows (Full). Layer 20 is Level1 (full + top 2048 blocks of 8). 24-36 are Level2 (only candidate blocks are scored, but the kernel still walks all visible rows writing −inf) (`ops_kernels.cpp:94-100`; `L:src/models/deepseek41/kernels/attn_index.cu:394-415,1874-1898`).
- Top-k is a 4-pass radix select over the row buffer (`attn_index.cu:1833-1846`).
- The window is a fixed 128-row ring. Sparse MQA reads 128 + 512 rows per head, so it is constant with context.
- So per-token indexer work is O(visible compressed rows) on ~8 layers. Estimate: ≈0.5-2 ms/token at 50k on a V100 (**UNVERIFIED**). That is not enough to explain 23-30 → 10.6-22 t/s. The tier going cold is.

---

## 3. Prefill

- **Chunking**:
  - Max chunk 16,384, halved down to 256 until workspaces fit (`L:src/models/deepseek41/prefill_plan.hpp:13-16, 95-108`).
  - The user's logs show 8,192-token chunks.
  - Prompts ≤12 tokens use the decode path (`kStepPrompt`).
  - ≤2,048 tokens: short path, chunks of 1,024 beside the tier's copies (`:29-31`).
  - ≥4,096 tokens: the whole VRAM tier is lent (§2).
- **Routed experts per layer** (`L:src/models/deepseek41/prefill_ffn.cpp:1-9`):
  - The chunk's (token, slot) pairs are grouped by expert. Each expert's blob is staged once, from VRAM in place (zero-copy pointer tables), pinned RAM (H2D), or the file (via a pinned ring). It then runs over all its rows with **MMQ** (q8_1, int8 mma/dp4a, fp32 accumulation): gate/up → clamped SwiGLU → down.
  - Launches of 32 experts each (`kStageExperts`); staging of one launch overlaps the products of the previous one (`prefill_plan.hpp:21-22`).
- **Long chunks** (T×K ≥ 50,000 pairs, i.e. ≥ ~8,334 tokens at K=6; `kAheadPairs`, `prefill_plan.hpp:33`):
  - "Ahead" mode stages **every** expert of every layer in groups of 32, routing-independent. Up to **6 groups in flight across layer boundaries**, so bus copies overlap attention and earlier layers' products (`issue_next`, `prefill_ffn.cpp:790-857`; `routed_ahead`, `:859+`; `kAheadSlots=6`, `prefill_plan.hpp:27`).
  - File-only experts are read **5 layers ahead** into a pinned ring of ≤240 pieces (`kRing`, `kRingPieces`, `prefill_plan.hpp:23-24`; `prefill_ffn.cpp:692-760`).
- **Short chunks**:
  - The CPU takes experts with 1-2 rows, capped at 2,048 rows (`kShareRows`) and so the bus keeps at least as many experts as rows (`plan_share`, `prefill_ffn.cpp:559-650`).
  - A second card takes its own homes plus RAM experts priced by link rate and SM clock (`peer_count`, `:542-547`).
- **Prompt skip** (`prefill_plan.hpp:35-39`; `docs/models/deepseek41.md:95-96`; `docs/precision/deepseek41.md:87-95`):
  - Past layer 20 a row only needs its own 127-row window and **layer 20's** compressed rows.
  - So rows more than `(40-20)×127+128 = 2,668` positions before the end stop at layer 20.
  - It is exact math; only rounding moves (KL 2.4e-6 to 1.2e-3 on the last prompt row). `--no-prompt-skip` disables it.
  - This is why long prompts read faster (240-280 t/s at 17-47k vs 90-120 at 2-5k): for most rows, layers 21-39 are never run, so their experts are never streamed for those chunks.
- **Measured breakdown** (logs, 8,192-token chunks):
  - FFN dominates. `attention 3290-4530 ms, ffn 21548-30279 ms, engram 1-1734 ms` per 8k chunk ≈ 260-330 t/s per chunk.
  - Chunks with every row stopping at layer 20 are the fast ones.
  - Short reads: 333 tokens → 6.4 s, 1,501 → 14.5 s (FFN 85-95%).
  - FFN streaming is PCIe-bound: a 384×40×8.6 MB pass ≈ 132 GB ≈ 20 s at 6.7 GB/s.
  - For our file: 269 GiB ≈ **43 s per full pass**, so prompt skip and big chunks matter even more.

---

## 4. Engram table

- Format: rows of 256 values. The reader handles IQ4_NL / Q5_K / Q6_K / MXFP4 / MXFP8 (`L:src/models/deepseek41/engram_rows.hpp:13-33`).
- **Q8_0 is refused** at pack load (`L:src/models/deepseek41/pack.cpp:244-253`) and by the converter (`L:tools/convert/arch/deepseek41.py:17-22,106-110`).
  - The reason is only that the format table has no entry. A Q8_0 row = 8×34 = 272 bytes, still one 4 KiB page per row. The dequant is trivial to add (**UNVERIFIED** that nothing else in the pipeline is type-specific).
- **Reader** (`L:include/basalt/ngram/ple_reader.hpp:1-17,47-60`, `L:src/ngram/ple_reader.cpp`):
  - Default `--ple-io direct`: each row is a 4 KiB **O_DIRECT** page read (`platform::DirectFile`) on a worker thread. Pages are deduplicated per ticket.
  - deepseek41 opens it with **256 in flight** and a **row cache of 2^20 rows** (clock eviction) (`L:src/models/deepseek41/model.cpp:173-187`). An SSD keep-alive is optional.
  - `--ple-io ram` stages the table in 2 MiB-aligned anonymous memory instead.
- **Timeline per token** (`session.cpp:1526-1567, 2052-2066, 2096-2152`):
  - The hash is computed on the host from the last n-1 tokens.
  - Reads for the first Engram layer are issued before layer 0; the others after layer 0's head.
  - With drafting, row 0's reads are issued while the drafter runs (`prepare_row0`).
  - `engram_rows_of` collects, then **dequantizes to fp32 on the host** into mapped pinned memory.
  - The GPU projection (`dense_f32` = q8_1 + MMVQ with `engram_kv.weight`) reads that memory directly. For the later Engram layer it runs one layer early on `eng_st_`.
- **Measured cost** (logs):
  - Long session: `14.8M rows, 44.4% row-cache hits, 6.64M SSD reads (27.2 GB), p50 639 µs, p99 6.9 ms, blocked 85.5 s`. This includes long prompts.
  - Decode-heavy run: `1.03M rows, 32% hits, p50 569 µs, p99 2.2 ms, blocked 3.44 s`. Against ≈14k token rows in that run (3,355,953 lookups / 240) that is **≈0.25 ms/token blocked** (**UNVERIFIED** split between prompt and decode rows).
  - Prefill: `engram 437-1734 ms` per 8k chunk (io-bound) when the rows are not cached.
- For our Q8_0 table (195 GiB): RAM mode cannot fit beside 269 GiB of experts on this box. Direct reads cost the same pages (one 4 KiB read per uncached row), so ≈0.2-0.5 ms/token if overlapped like this.

---

## 5. DSpark drafter, and why it gave little on 1 GPU

- **Drafter**:
  - 3 stages, 128 MXFP4 experts top-3 + shared, block-parallel, up to 5 drafts (`L:src/models/deepseek41/dspark.cpp:31-38`).
  - Stage structure follows llama.cpp's DSpark graph (`:5`).
  - Each stage keeps only its **32 most-routed experts** (`--draft-experts`, ranked by `data/profiles/deepseek41-40x384-dspark.prof`, `session.cpp:355-385`).
  - It reuses the target's hidden features via `dspark_hc_mean` taps (`session.cpp:1627-1630`).
- **Window choice**: the policy picks the window (1-6 rows) with the most expected tokens per ms from calibrated chances × **measured round time per window size** (`docs/models/deepseek41.md:100-113`; `include/basalt/spec/draft_policy.hpp`).
- **Exactness**: with placement frozen, verify rows equal plain decode bit for bit (`docs/precision/deepseek41.md:97-101`). Every decode kernel is row-count invariant (`docs/v100.md:29-49`).
- **Why little gain on 1 V100** (code + logs; the acceptance rate on V100 is **UNVERIFIED**):
  1. VRAM cost: 2.44 GiB → **73 → 66 slots/layer** (logs), so the base hit rate is lower.
  2. A block costs **3.3 ms** on a V100 (logs) vs 1.4 ms on a 5090 (`docs/models/deepseek41.md:118`). That is ~10% of a 35-40 ms step before any draft is accepted.
  3. A verify window of W rows touches up to 6W distinct experts per layer. With ~20% misses, each extra row adds CPU/bus bytes ("a wide window's cost is its missed experts' bytes", `docs/models/deepseek41.md:139-140`; route-prior note `docs/precision/deepseek41.md:170`).
     - On 1 GPU the measured round time grows almost linearly with W, so the policy picks short windows.
     - On the 5090+5060 (92% GPU hits) it paid on code only. On prose at temperature 1 it is "about even" (`docs/models/deepseek41.md:120-130`).
  4. Promotions from wider windows add more bus traffic (§1.2).

---

## 6. Exactness vs llama.cpp

**Same math, own kernels.** Lapilli's own comparison (`L:docs/precision/deepseek41.md:108-113`):
- Router logits rel-RMS 1e-7 (decode).
- HC chain 1e-7 (decode) to 5e-5 (prompt).
- `attn_out` 4e-3 to 1.1e-2 — "llama.cpp's own prompt noise is the same size".
- Top-512 overlap 0.998 over 6,250 tokens.
- Greedy matches llama.cpp's first 16 tokens on only 2 of 3 fixtures.

**Where it rounds differently or approximates** (`docs/precision/deepseek41.md:16-41, 43-62`):
- **Routed experts, GPU**: q8_1 activations + dp4a. The same idea as llama.cpp MMVQ (`vec_dot_mxfp4_q8_1` is a port of llama.cpp's, `L:src/kernels/cuda/iq_kernels.cu:324-340`), but the reduction order is its own.
- **Routed experts, CPU**: Q8_K (i-quants) or Q8_0 (MXFP4), the same vec_dot_type as ggml CPU. Kernels are documented bitwise equal to ggml's vec_dot per token (`native_expert.cpp:491`).
- **GPU vs CPU** differ by ~1% of a layer's routed output. Because placement moves with history, **the output depends on the tier state** (`docs/precision/deepseek41.md:11-12,45-48`).
- **Attention projections**: Q6_K/Q5_K/Q8_0 with q8_1 at decode; fp16 block-scaled int8 mma at prompt (≈2e-3 rel RMS per layer).
- **Compressor/indexer**: BF16 weights, fp32 activations and accumulation (`gemv_bf16`). On V100 the tensor-core scorers are off (`attn_index.cu:1969,2002`, "(Lapilli) not on a V100").
- **KV caches**:
  - Default `--kv fp8` rounds as the reference does (E4M3 window rows, E2M1+E4M3 compressed rows, E2M1 index keys). The doc says it costs nothing measurable.
  - The user runs `--kv fp16` (unrounded) because V100 has no FP8.
  - Whether stock llama.cpp V4 rounds caches like the reference is **UNVERIFIED**.
- **Prompt path**: MMQ int8 with fp32 accumulation. Sparse attention on fp16 tensor cores (2.1e-4 rel RMS vs fp32). MMQ stream-k makes rounding depend on how many experts share a launch.
- **Prompt skip**: exact math, rounding only (§3).
- **Lossy flags** `--route-prior`, `--route-tail-skip`: off by default (`docs/precision/deepseek41.md:136-171`). Not to port if "stock quality" is the bar.

**Quality vs BF16** (`docs/precision/deepseek41.md:116-124`):

| Pack | KLD | Top-1 |
|---|---:|---:|
| UD-IQ1_M | 0.2779 | 83.88% |
| UD-IQ2_XXS | 0.2408 | 85.15% |
| **GSQ-RCO IQ2_XXS** (the user's served pack) | **0.4311** | **79.97%** |
| UD-Q2_K_XL | 0.1501 | — |

- GSQ-RCO is a different *weight quantization* (ISTA-DASLab), not a kernel approximation. It is Lapilli's least accurate tested pack. Lapilli's speed numbers come from a pack well below stock Q4_K_XL quality.
- Our Q4_K_XL KLD is **UNVERIFIED**, but it should be several times lower.

---

## 7. MXFP4 gate/up: refused?

- At HEAD `c9618b44` the code **accepts** MXFP4 gate/up. Commit `07b81392` (2026-11-26, "add AVX2/VNNI MXFP4 CPU rows…") added type 39 to `GU_FMTS` (`L:src/kernels/cuda/iq_kernels.cu:781`).
  - `native_expert_supported(39, d, 5120, 2304)` should pass: qk 32 divides 5120, `is_iq(39)` is true (`:3349-3351, 3993-4004`).
  - The CPU has `mxfp4_256_gu_rows` (limit n ≤ 16384, `L:src/kernels/cpu/mxfp4_avx2.cpp:22-24`).
  - Prefill MMQ has MXFP4 tiles (`L:src/prefill/mmq/mmq_config.cuh:316-330`).
- The test header comment "MXFP4 is refused as gate/up" is **stale**. The test only asserts MXFP4 gate/up at 2048×2048 *is* supported (`L:src/models/deepseek41/expert_support_test.cpp:3,30`).
- The kernel-level reason it used to be refused: before `07b81392`, `GU_FMTS` had no 39, so the grouped gate/up kernels had no MXFP4 instance (`native_expert_supported` → `gu_qk(39)==0`). On V100 the MXFP4 gate/up path is the **generic** `launch_gu<39>` (dp4a over q8_1). The unrolled fast path is only for n_embd 2048 (`iq_kernels.cu:3619-3624`), and the tuned V100 kernel `native_experts_v70` is NVFP4-only at 2304×1152 / 2816×704 (`:2880-2885`).
- **The definite blocker for our file is the Q8_0 Engram table** (§4). Whether the user's refusal message was about MXFP4 gate/up on an older build or about the Engram is **UNVERIFIED**.
- What it would take:
  1. Add Q8_0 to `engram_block`/`ENGRAM_BLOCKS` and a dequant.
  2. Convert with the current converter.
  3. A tuned 5120-wide MXFP4 gate/up decode kernel would be needed for speed (generic path today, perf **UNVERIFIED**).

---

## 8. Ranked techniques to port to our llama.cpp fork (UD-Q4_K_XL 1214, 1-2 V100)

Gains are estimates for our file (18.8 MB experts, ~26 VRAM slots/layer on one card) unless measured. "Exact" means the same numbers as stock llama.cpp up to float reduction order.

### 1. Dynamic VRAM expert cache with per-layer hit/miss split, GPU and CPU in parallel
- What: per (layer, expert) residency table. GPU runs hits with one grouped launch; CPU pool runs misses at the same time; their rows join before the weighted sum.
- Admission: repeat-miss (64 tokens) plus a look-count margin; victims picked by halving use counts.
- Ref: §1.1-1.2.
- **Biggest lever.** Lapilli gets ~80% hits from 17% slots by following routing. Our hit rate at ~7% slots is **UNVERIFIED** (measure with the profile).
- Exactness: the GPU (q8_1) vs CPU (Q8_0) rounding split makes output depend on history. For MXFP4 both activation formats are int8 with amax/127 per 32 values, so int dots are equal and only scale/accumulation order differs. Can be made near-identical (tie rounding **UNVERIFIED**: CUDA `roundf` vs AVX2 round-to-even).
- Mitigation for "stock quality": promote only at token boundaries; offer a frozen mode.

### 2. Throttle promotion bus traffic; never put bus fetches on the critical path on Gen3 x8
- Lapilli spends ≈18 ms/token on promotions at 8.6 MB. With 18.8 MB that would be ≈40 ms.
- Change: the CPU computes all misses. Promotions only in background gaps, with a byte budget per token (e.g. ≤20-30% of link time). Do **not** `cudaEventSynchronize` unlanded copies at lookup; treat them as misses instead. Drop the forced "probe" fetch.
- Gain: likely 10-30% of decode time vs a Lapilli-style copy (**UNVERIFIED**). Exact.

### 3. NUMA-aware CPU expert pool (not in Lapilli)
- Put the RAM expert copy on node1 (122 GB/s) and pin workers there. Node0 is 37 GB/s; 48 cores across both sockets is what Lapilli does.
- Use spinning workers with a flat epoch-CAS batch, gate/up→down fused with no barrier, and the host joining the drain (§1.5).
- Gain: CPU miss time ÷ up to ~2 if today's bytes are split across nodes (**UNVERIFIED**). Exact.

### 4. Keep the cache warm across prompts
- Lapilli's post-prompt drop comes from `lend_all` + `restore=false` + `forget_use`.
- Change: after prefill, re-seed the top-ranked/most-recent experts in bulk (26×40×18.8 MB ≈ 19.5 GB ≈ 2.9 s H2D), or never empty the cache. Size the prefill ubatch beside a kept core.
- Gain: removes the 2-3× slowdown for the first hundreds of decode tokens after long prompts. Exact.

### 5. Prompt skip for layers 21-39 on far rows
- Exact math, rounding only; Lapilli's main long-prompt speedup.
- In llama.cpp: prune the ubatch rows at layer 20 (like `inp_out_ids`) to the last `(L-20)×127+128` positions of the prompt, given layers >20 read only their window ring + layer 20's compressed cache.
- **UNVERIFIED for 1214**: confirm the kv-source layers {2,8,14,20}, index sources {…,24,28,32,36} and window 128 in our GGUF.
- Gain: ~1.5-2× prefill on long prompts.

### 6. Prefill expert streaming with deep read-ahead and big ubatches
- Stage each layer's experts in groups (32) with ≥6 groups in flight across layer boundaries. Use VRAM-resident experts in place. CPU takes 1-2-row experts in short chunks.
- Use 8-16k ubatches: our full pass is ~43 s of PCIe, so throughput ≈ ubatch / 43 s.
- Exact (MMQ, same as llama.cpp).
- Gain vs stock op-offload: overlap of copy and compute, **UNVERIFIED** magnitude.

### 7. One sync per layer via mapped memory, and CUDA graphs
- Ids and rows go into mapped host memory, written by kernels, not by copy engines. Host spin-waits. A GPU `wait_word` kernel before the sum, so the sum and the next layer are queued before the CPU finishes.
- Per-layer head/tail graphs with the shared expert inside. Lapilli measured −5.7% with graphs off.
- Gain: a few ms/token. Exact.

### 8. Engram as O_DIRECT row reads issued at token-known time
- 256 in flight, a 1M-row cache, overlap with embedding + layer 0, host dequant into mapped memory, later layer's projection one layer ahead.
- Add Q8_0 rows (272 B). Cost ≈0.25 ms/token blocked in Lapilli logs. Exact (dequant is exact).
- Needed because 195 GiB + 269 GiB will not both fit in RAM.

### 9. Two V100s in "peer" mode, not layer split
- The second card holds extra expert homes (95/layer in the user's log) and computes them. Lapilli 2-GPU: 94% GPU hits, 4.4% CPU.
- Lapilli keeps P2P off on Volta ("wrong data on the test machine", `docs/v100.md:141`). The peer card gets inputs via mapped host memory.
- Gain: large for us, because VRAM is our scarcest resource (roughly doubles slots). Exact up to the CPU/GPU split.

### 10. `ld.global.cs` streaming loads on expert/weight reads
- Keeps kernel code and small tensors in the 6 MB L2 (`docs/v100.md:75-85`; Inkling +10%). Exact. A few % gain.

### 11. DSpark
- Low priority on 1 GPU (§5). Reconsider on 2 GPUs once the hit rate is >90%.
- It needs width-invariant decode kernels to stay exact (llama.cpp MMVQ multi-column bit invariance **UNVERIFIED**).

### Do not port (they break "stock quality")
- `--route-prior`, `--route-tail-skip`: +0.005 to +0.1 KLD.
- The drafter's 32-expert pruning is fine because it only affects drafts.
- GSQ-RCO-style 2-bit repacks.
