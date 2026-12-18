# C — Other engines on 10.5.6.2: what helps DeepSeek-V4.1-Flash-1214 on V100 + EPYC

Read-only survey, 2026-12-18. Nothing was built or run, except one Python script that reads Strata's shipped routing profile.
Paths are on 10.5.6.2 under `~/server/services/` unless marked LOCAL.
LOCAL = `/tmp/claude-1000/s/306094497271/scratchpad/v41/strata-dsv41/`. That folder holds Strata's deleted DeepSeek engine,
taken with `git archive e5806740a^` (Strata deleted the engine on 2026-11-11 in commit e5806740a "DeepSeek out (6/7)").

Our numbers, used below: an MXFP4 expert is 269 GiB / (40 × 384) ≈ **18.8 MB**. Strata's code uses the same figure
("18.8 alone", ds4_model.cu:3674). Each token routes 6 × 40 = 240 experts, so it reads about **4.5 GB** of routed weights.
Stock llama.cpp gets 13 t/s, which means about 59 GB/s of expert reads. The CPU peak is 122 + 37 GB/s, so the CPU lane is
probably limited by compute or by thread syncs, not by memory bandwidth (UNVERIFIED; Strata says the same for its own lane:
"the CPU lane's rows are compute-bound, ~46 GB/s from either on 2 Xeon sockets", ds4_model.cu:5869-5871).
Sending one expert over PCIe Gen3 x8 (6.7 GB/s) takes **≈2.8 ms**. The CPU computes one in **≈0.32 ms** at today's rate.

---

## 1. Per engine

### 1.1 Strata (Niko1221/Strata, HEAD 3c18849d1) — the most relevant engine

- **DeepSeek V4.1 support:** Yes, from v0.2.4 to v0.2.13, as a separate engine (`src/dsv41`, ~49 k lines, much of it ported from
  "Project Maya", mw00/project-maya, MIT). It is **removed at HEAD** (`docs/DEEPSEEK41.md`: "Strata no longer runs DeepSeek
  V4.1-Flash"). The config parser covers all of V4.1: hc_mult/sinkhorn, index_*, candidate_*, kv_source/index_source layer ids,
  engram_layer_ids, and the DSpark drafter fields (LOCAL src/dsv41/ds4_model.cu:555-587).
  HEAD still has the related **Hy4-Flash** engine (`engine/src/hy4flash_gguf/`: engram.cpp, indexer.cu, ihc.cu, cpu_experts.cpp)
  and a sm_70 table.
- **How it runs experts that do not fit in VRAM.** There are three lanes plus a cache:
  - *Placement:* the hottest experts go in VRAM, using a hit-count profile (`expert-profile.bin`, 43 × 384 u32). Strata ships
    profiles for V4.1 (LOCAL data/dsv41/profile-2.00.bin). The rest go to the CPU lane, kept in RAM or read in place via mmap.
  - *Dynamic expert cache:* every expert has a heat score. A CPU-lane expert moves into VRAM when its heat passes the coldest
    VRAM expert's heat × 1.25 + 1. Heat decays × 0.9 every 256 tokens. At most 8 swaps run at once, on their own thread, and
    swaps happen between windows. One spare slot is kept so a swap never blocks
    (ds4_model.cu:1342-1356, env DS4_CACHE_MARGIN/BONUS/DECAY/INFLIGHT).
    Note: a RAM tier between VRAM and the page cache was *slower* on a V100 with 64 GB (1.4 vs 2.2-2.4 t/s, ds4_model.cu:1357-1362).
  - *GPU and CPU in the same layer at the same time:* the GPU computes its resident picks while the CPU computes the rest.
    Then one GPU kernel waits on a host-mapped flag (`mx_wait_kernel`, spin with `__nanosleep(200)`, ds4_gguf.cu:727-735)
    and `combine()` adds the CPU partial sums and the shared expert in a fixed order (ds4_gguf.cu:173, 700-724).
    The host never makes a CUDA call while the device waits.
  - *PCIe stream lane:* some CPU-lane picks can be streamed into GPU staging slots. The **GPU pulls them itself** with a fetch
    kernel that polls host flags (ds4_pcie.cuh:1-80, `struct Pull` :25). The split per request comes from measured costs.
    `split_time()` takes the slower of the two lanes plus the GPU time for streamed picks (ds4_pcie.hpp:29-47).
    `split()` tries every subset of ≤ 8 picks (ds4_pcie.hpp:48-60). Results are re-measured during decode and saved to
    `lane-times.txt`. A zero-copy variant pins the RAM copy so it is not read three times (ds4_model.cu:6048-6060).
  - *Lookahead:* while layer L runs, the GPU applies **layer L+1's router to L's FFN input**. The guessed experts are
    prefetched into the page cache. Hit rate by rank: 97 / 91 / 81 / 70 / 57 / 41 %, and 29 / 20 % past the top 6
    (ds4_model.cu:1324-1331). This changes only I/O, so output is bit-identical.
  - *Profile-guided early reads in prefill:* these stop when more than 20 % are wasted. On a V100: 376 of 921 guesses unused,
    7 GB of 84 GB read for nothing (ds4_model.cu:4662-4676).
  - *Warm-after-prompt:* after a prompt, the experts its last 32 rows picked are pre-read. One V100 case: 2.8 t/s for the
    first 64 tokens without it, 8.0 after (ds4_model.cu:12779-12790).
- **CPU kernels (AVX2):**
  - `ds4_mx_kern.inc` (LOCAL src/dsv41/, from Maya) computes int8 MXFP4 rows. Codes come from a shuffle table as **w+12
    (unsigned 0..24)**, so `vpmaddubsw` works directly as u8×s8 (no `vpsignb` pair). The block total gets −12·Σx back exactly,
    from a precomputed per-block int32 (header :12-25).
  - The activation is pre-laid-out: int8 in quads, then F32 scales in lane order, then the −12Σx terms.
  - `rows_n<N>` decodes each weight once for up to **8 tokens** (verify windows; :16-66, :187-201). It has a software
    prefetch distance `pf`.
  - Every SIMD tier uses one fixed summation order, so the tier never changes an answer.
  - For i-quants Strata also has "ggml's order" exact rows (HEAD engine/include/strata/kernels/cpu/iq_avx2.hpp:26).
- **Threading / NUMA:**
  - One worker pool per NUMA node, threads pinned. Every expert held in RAM is split into **NH column parts, part X stored on
    node X** (mbind + MADV_HUGEPAGE, ds4_os.hpp:498-513; ds4_model.cu:885-887, 3592, 5891-5897).
  - Pool sync is a CAS ticket that spins 200 µs and then sleeps (ds4_pool.hpp:1-70).
  - Measured: one pool spinning across both sockets cost **531 µs per expert on 88 threads, against 216 µs on one socket's 44**
    (2-socket Xeon, ds4_model.cu:6761-6762).
  - The lane config (all cores / one node / P-cores) is timed at load and the fastest is kept. SMT siblings are left to the
    I/O readers.
- **Engram:**
  - Engram rows depend only on token ids. They are requested as soon as the window's tokens are known and collected just
    before the layer that adds them: layer 1's read hides behind the embedding, layer 14's behind layers 0-13.
  - Reads run on their own threads, with a clock-evicted row cache. The output is byte-identical
    (LOCAL src/dsv41/ds4_engram_io.hpp:3-10).
  - Hy4 at HEAD hashes on the host and then reads the selected rows (engine/src/hy4flash_gguf/engram.cpp:1).
- **Speculative decoding:** DSpark block drafter (V4.1's mtp.* blocks, a markov-rank head; acceptance rule is exact).
  **It is turned off automatically when routed experts are more than 1.5 × VRAM:** "its verify rounds read 3.3x a token's bytes
  and gain nothing" (ds4_model.cu:2838-2847).
- **Approximations to avoid:** "Faster mode" uses **top-5 instead of top-6** experts, renormalized. It is the default at
  ≤ 16 GiB VRAM. Gain +16 % on one R9700; KL against the 6-expert run 0.030 (ds4_experts_rule.hpp:31-49). Not stock quality.
- **V100 kernels:**
  - Expert GEMV: dp4a, using llama.cpp's `get_int_from_table_16` (ds4_gguf.cu:345-372). There is a WMMA-F16 tensor-core path
    at sm_70+ for prompt experts (ds4_iq.cu:817, `tc_ok` ds4_gguf.cu:1072).
  - HEAD `docs/NVIDIA_V100.md` lists 21 bit-exact sm_70 switches, enabled by default, for Strata's Qwen/Hy4 paths. The ones
    relevant to V4.1 are the hyper-connection Q8_0 read kernels (`STRATA_GR_Q8_DOWN_MODE=2`, `_UP_COLS=16`, `_UP_MODE=2`,
    "bit-exact to the unfused") and the multi-block greedy argmax. Each is worth about 0.5-0.8 %.
  - `STRATA_PF_WMMA=1` FP16 prompt experts: +10 % prompt, **not** exact.
- **V100 numbers for DeepSeek V4.1 (from source comments, not formal benchmarks):**
  - One 32 GB V100 holds **745 experts** (644 with a 16K prefill chunk) (ds4_model.cu:1088-1089).
  - Decode **12.7 → 14.0 t/s** on one V100 with "Maya-S" read from NVMe (ds4_model.cu:12066-12069). That is the same range as
    our stock llama.cpp.
  - A 16K prompt took 461.8 s → 321.3 s with 16K chunks: 736 → 506 GB read (ds4_model.cu:1087-1089).
  - A 32K prompt took 200 / 183 / 157 s with 8K / 16K / 32K chunks (ds4_model.cu:3986-3989).
  - EXL3 3.05 bpw: 4.9 t/s (vendor/exl3.cu:19-20).

### 1.2 llama.cpp-expert-cache (leloch/llama.cpp, HEAD 465e49b9c)

- Upstream llama.cpp with a **CUDA MoE expert cache inside the CPU `MUL_MAT_ID`** (ggml/src/ggml-cpu/ggml-cpu.c:1580-1700;
  ggml/src/ggml-cuda/moe-cache.cu, 2521 lines; API in ggml/src/ggml-backend-moe-cache.h; doc docs/backend/CUDA-MOE-CACHE.md).
  - Cached rows run on CUDA while the CPU computes the missed rows in the same node.
  - Misses are never fetched synchronously. A miss is admitted after its 2nd occurrence, with ≤ 8 fills per node, one
    low-priority fill stream, LRU eviction, and 8 fresh misses needed before a replacement.
  - When every row is cached, one row stays on the CPU so both sides keep working (doc :45; +0.7 % on V4-Flash).
- DeepSeek **V4** (not V4.1) MXFP4 is supported. No engram, and no DEEPSEEK41 arch in this tree.
  - Measured on RTX 3090s, V4-Flash Q8_K_XL with experts in RAM: **19.05 → 22.54 t/s (+18 %) on 1 GPU**, 26.2 on 2,
    27.5 on 4 GPUs. PPL 2.7996 vs 2.7987.
  - The doc says plainly that the output is **not bit-identical**: the cache path uses CUDA activation quantization.
- Accepts sm_70 in `on` / `N` modes. `auto` requires cc ≥ 8.0 and ≥ 2 devices (doc table).
- The user's own V100 note (docker-compose.ncmoe.yml): V4-Flash on 2 × V100, page cache from NVMe, 3.09-3.54 t/s.
  Not comparable (RAM was too small).

### 1.3 FreeToken (FlashML, HEAD 8a00a1e, sm_70 via torch 2.10 cu128)

- Supports DeepSeek-**V4**-Flash (hc, sinkhorn, compressor), but **not V4.1 / engram**. Its own Triton kernels use fp8
  activation quant, which is unlikely to be fast on sm_70 (UNVERIFIED).
- **GPU↔CPU flag handshake inside one CUDA graph** (python/freetoken/moe/cpu_executor.py:30-51):
  - At submit the GPU writes a mapped-pinned "ready" flag with `cuStreamWriteValue64`. A persistent CPU coordinator polls it,
    runs the layer's experts, and sets "done". The GPU waits on it with `cuStreamWaitValue64`.
  - These are stream memory operations, so no SM is busy spinning.
  - This replaces `cudaLaunchHostFunc` submit+sync, which costs "~30-50us ... 2 calls per MoE layer per decode step
    (~6 ms/step on a 75-layer model)".
- Hybrid backend: misses are split between PCIe fetch and CPU compute by the benched pcie_bw / cpu_bw ratio
  (engine/config.py:51-56). Plus a global LRU expert cache (moe/offload_cache.py) and double-buffered full-layer prefill
  streaming.
- AVX2 CPU kernels are fp32 decode+FMA (cpu_moe_ext.cpp:310-396). They are weaker than llama.cpp's int8 path, so nothing to
  take from them. No NUMA handling.
- Only V100 number: Qwen3.6-35B-A3B FP8 on a 16 GB V100, about 20 t/s decode (docs/install.md:55-65).

### 1.4 1Cat-vLLM (image 1cat/vllm-v100:1.6.1)

- Has DeepSeek-V4 model code (vllm/models/deepseek_v4/nvidia, FlashMLA sparse). I found no sm_70 path for it (grep for
  sm70 / capability is empty); it is presumably not usable on V100 (UNVERIFIED). No V4.1 / engram. No CPU expert lane
  (only the UVA weight offloader, model_executor/offloader/uva.py).
- V100 kernels worth knowing:
  - **sm_70 Marlin MXFP4 MoE GEMM** on CUTLASS Volta m8n8k4 (csrc/moe/marlin_moe_wna16/sm70_marlin_mxfp4_gemm.cu, 445 lines;
    dense version csrc/quantization/marlin/sm70_marlin_mxfp4_gemm.cu).
  - Caveat: `e8m0x2_to_half2_fast` **clamps the E8M0 exponent to [112, 143]** (:30-42). Scales below 2^-15 flush to 0 and
    large ones go to inf. That is not exact against ggml's fp32 E8M0.
- XQA decode attention for sm_70 (+15-49 % at 64-262K on Qwen). It is not applicable to V4's compressed/sparse MLA as is.
- V100 numbers are only for Qwen AWQ/FP8 (docs/design/sm70_v100_migration_control.md).

### 1.5 ninfer-v100 (HEAD b37d0dd3)

- Qwen only (dense 27B, 35B-A3B). No DeepSeek and no offload. Its claim: 219 t/s for Qwen3.8-27B NVFP4 on one V100.
- Useful only for **FP4 on sm_70**: src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh:1-40 and nvfp4_volta_mma_gemm.cuh:1-40.
  - e2m1 → half2 by "TurboMind's shift+rebias decode". The sign and 3 EM bits are shifted into fp16 lanes, which gives the
    value × 2^-14. The 2^14 is folded into the group scale.
  - Codes decode as (k, k+4) pairs. Instead of repacking weights, they apply the same `__byte_perm` permutation to the
    activations.
  - mma.m8n8k4 tiles with T on the A axis for prefill, so the weight is decoded once and not 64 times.
  - This is the right recipe for a sm_70 MXFP4 tensor-core *prefill* kernel. MXFP4 differs from NVFP4 only in its E8M0
    per-32 scale.

### 1.6 Skipped after a short look

- **llama-cpp-turboquant** (TheTom): TurboQuant KV-cache (WHT) and fusion work. It has only upstream `deepseek4`; no V4.1,
  engram or expert offload. Nothing for experts.
- **JEV-CPU**: a Python/torch CPU web app cloned from HF (cpu.Dockerfile). Not relevant.
- **llamacpp-prism**: a docker build of PrismML's llama.cpp for ternary Bonsai models. Not relevant.
- Note: the stock `~/server/services/llama.cpp` already has `LLM_ARCH_DEEPSEEK41` and `llama-kv-cache-dsv4.cpp`
  (src/llama-arch.h:98).

### 1.7 Expert routing skew for V4.1 (from Strata's shipped profile, about 1.78 M tokens)

I computed this from LOCAL data/dsv41/profile-2.00.bin (40 trunk rows × 384). The table shows how much of all routed picks
the hottest N experts (ranked globally) cover:

| hot experts kept | share of 15 360 | GB at 18.8 MB | picks covered |
|---:|---:|---:|---:|
| 745 (1 V100, Strata's figure) | 4.9 % | 14.0 | 21.3 % |
| 1 500 | 9.8 % | 28.2 | 31.7 % |
| 2 000 (≈ 2 × V100 after dense/KV) | 13.0 % | 37.6 | 37.3 % |
| 3 000 | 19.5 % | 56.4 | 46.9 % |
| 4 000 | 26.0 % | 75.2 | 55.2 % |

- Per layer, the top 10 % of experts cover 23-37 % of that layer's picks (median 32 %).
- Every expert is used at least once.
- A dynamic per-conversation cache should beat this static curve (UNVERIFIED by how much).

---

## 2. Ranked ideas that are not already obvious from stock llama.cpp

I did not read Lapilli in depth (another report covers it). Ideas Lapilli may already have are marked "maybe in Lapilli".

1. **Split one layer's experts between GPU and CPU, with a static hot set from the profile plus a dynamic heat cache.**
   - Sources: Strata ds4_model.cu:1342-1356 (swap rule) and ds4_gguf.cu:173 / 700-735 (combine + wait);
     expert-cache ggml-cpu.c:1580-1700.
   - Seed VRAM with the profile's hottest experts (≈2000 on 2 × V100 covers about 37 % of picks). Then move experts by heat,
     using spare slots and a background fill stream. Never fetch a miss synchronously.
   - Expected gain: the CPU lane does about 37-45 % fewer experts. That is about **+35-60 % decode** if the CPU lane is the
     bottleneck (estimate). The fork measured +18 % on 1 × 3090 with a much smaller cache share.
   - Exactness risk: **medium-low.** Picks computed on the GPU differ by rounding (q8_1 MMVQ against CPU q8_0). PPL was
     equal in the fork. To get closer, run the GPU picks with q8_0-style activation rounding and add the parts in a fixed
     order, as Strata's combine() does.
   - Maybe in Lapilli.
2. **Flag handshake instead of graph splits and host syncs.**
   - Sources: FreeToken cpu_executor.py:30-51; Strata mx_wait_kernel ds4_gguf.cu:727.
   - Keep the whole decode step in **one CUDA graph**. The GPU writes "ready" with `cuStreamWriteValue`, a pinned CPU
     coordinator runs the experts, and the GPU waits with `cuStreamWaitValue` (a stream memop, not a spin kernel). Stock
     ggml-sched breaks the graph at every CPU/GPU change, which is about 80+ syncs per token for 40 layers.
   - Expected gain: about 3-6 ms per token, so **+5-10 %** at 15-20 t/s (estimate from FreeToken's "30-50 µs × 2 per layer"
     plus graph launch costs).
   - Exactness risk: **none** (same math).
3. **NUMA-aware CPU lane with a bandwidth-weighted row split.**
   - Sources: Strata ds4_model.cu:885-887, 3592, 5891-5897, 6761-6762; ds4_os.hpp:498-513; ds4_pool.hpp.
   - One pinned pool per node. Store each expert's gate/up rows (n_ff) and down rows (dim) as two parts, one on each node,
     with mbind + huge pages.
   - Our nodes are **not alike (122 vs 37 GB/s)**, so split ≈ 77/23 by measured bandwidth, not 50/50 as Strata does.
   - Never let one spinning barrier span both sockets (531 vs 216 µs per expert in Strata's data).
   - Expected gain: large if stock currently interleaves or mixes nodes. Stock llama.cpp `--numa distribute` does not place
     weight pages. My guess is **+20-50 % on the CPU lane** (UNVERIFIED for EPYC 7402; measure stock's node traffic first).
   - Exactness risk: **none.** Splitting by rows does not change any per-row sum.
4. **AVX2 MXFP4 dot rework.**
   - Source: Strata ds4_mx_kern.inc:12-66, 187-201.
   - Use the w+12 unsigned trick: one `vpmaddubsw` with no `vpsignb` pair. Compute activation scales and corrections once per
     token, not per row. Block several rows (and up to 8 tokens) to reuse activation registers, and add software prefetch.
   - To stay **bit-exact with ggml**, do the correction **per int32 lane**: subtract a precomputed 8-lane vector of −12·Σx
     before `cvtepi32_ps`. Then keep ggml's own order: even blocks into accum1, odd blocks into accum2, `hsum_float_8` at the
     end (ggml-cpu/arch/x86/quants.c:972-1020). Strata's own order (block totals through an hadd tree) is *not* ggml's.
   - Expected gain: **+10-25 % CPU-lane throughput** if compute-bound (UNVERIFIED; benchmark against `ggml_vec_dot_mxfp4_q8_0`).
     The multi-token rows matter only if MTP/DSpark is used.
   - Exactness risk: none if done per lane as above.
5. **Engram rows read off the critical path.**
   - Source: Strata ds4_engram_io.hpp:3-10, row cache class :38+.
   - Hash and gather a token's engram rows as soon as the token id is known: right after sampling, before layer 0, on their
     own thread. Add a small row cache for repeated n-grams.
   - Expected gain: large only if the 195 GiB table is not fully in RAM, or sits on the slow node (then it hides page-fault
     latency). Otherwise small (a few 2.5-10 KB rows per token).
   - Exactness risk: **none** (same bytes).
   - Maybe in Lapilli. Its README says "its n-gram table stays on the disk and is read at every token".
6. **Router lookahead to prefetch the next layer's experts.**
   - Source: Strata ds4_model.cu:1324-1331.
   - Apply W_gate(L+1) to L's FFN input. Use the guess to start fills into the GPU cache early, and to order the CPU lane so
     likely experts' rows are touched (or prefetched into L2/L3) first. Guess accuracy: top-1 97 %, top-6 41 %.
   - Expected gain: small for RAM-resident experts (≤ 3-5 %, estimate). Useful mainly for cache fills.
   - Exactness risk: none, as long as only placement or prefetch uses the guess.
7. **PCIe streaming of misses: do not do it for decode. Use it for prefill only.**
   - Source: Strata ds4_pcie.hpp:29-60 cost model.
   - On Gen3 x8 one expert takes ≈2.8 ms over PCIe, against ≈0.32 ms on the CPU, so `split()` would choose zero streamed picks.
   - For prefill, stream each layer's experts once per large chunk (Strata ds4_ring_link.hpp: a V100 on Gen3 x16 was best with
     a 400 MB ring; ds4_model.cu:1087-1089 and 3986-3989: bigger chunks mean fewer passes). With two cards on two links, the
     bandwidth doubles.
   - Expected gain: prefill only.
   - Exactness risk: GPU against CPU rounding, as in idea 1.
8. **Speculative decoding (MTP/DSpark): low priority.**
   - Source: Strata ds4_model.cu:2838-2847.
   - Strata turned DSpark off when experts are more than 1.5 × VRAM ("verify rounds read 3.3x a token's bytes and gain
     nothing").
   - It might pay back only after ideas 1-4, together with multi-token CPU rows (idea 4). Measure before building.
   - Exactness: the greedy/rejection rule keeps the output exact.
9. **sm_70 MXFP4 tensor-core prefill kernel.**
   - Sources: ninfer nvfp4_volta_mma_gemm.cuh:1-40 and nvfp4_volta_qpn_gemm.cuh:1-40 (shift+rebias decode, activation
     byte_perm); 1Cat sm70_marlin_mxfp4_gemm.cu.
   - Apply the E8M0 scale in fp32, **not** through 1Cat's clamped fp16 conversion.
   - Expected gain: prefill only (Strata: about +10 % from WMMA prompt experts).
   - Exactness risk: medium. FP16 activations instead of q8_1 change the rounding; keep this opt-in.
10. **Small bit-exact sm_70 kernels for hyper-connections (hc_mult 4) and greedy argmax.**
    - Source: Strata HEAD docs/NVIDIA_V100.md (sm_70 table), engine/src/hy4flash_gguf/ihc.cu.
    - Expected gain: about 0.5-1 % each.
    - Exactness risk: none (they are checked bitwise).

**Rejected:**
- Top-5 experts (Strata "faster mode", ds4_experts_rule.hpp:31-49): it changes the model (KL 0.03).
- Strata's RAM tier: slower on a V100 (ds4_model.cu:1357-1362).
- `STRATA_PF_WMMA`-style FP16 prompt experts as a default: not exact.

## 3. Open points

- RAM size on the target box: UNVERIFIED that all 464 GiB (269 experts + 195 engram) fit in RAM. If they do not, ideas 5 and 6
  and Strata's SSD machinery (ds4_store.hpp, warm_after) matter much more.
- Whether stock's 13 t/s is limited by compute, by syncs, or by NUMA. Measure per-layer CPU-lane time and per-node DRAM
  traffic before ranking ideas 2-4 against each other.
- Project Maya (mw00/project-maya) is the origin of Strata's PCIe lane, MXFP4 kernel, pool and engram reader. It is not on the
  host and I did not check it.
