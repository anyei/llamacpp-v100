# D — Where the ~90 ms per decoded token goes (stock llama.cpp, DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL, 1x V100)

Date: 2026-12-18. Host 10.5.6.2 (2x EPYC 7402, 24 cores per socket, SMT on; 3x V100-SXM2-32GB, all GPUs on NUMA node 0).
Image `llamacpp:v100-server` (stock, `build: 6ffc54b77 (11149)`). Model: 9 shards, 472 GiB.
Config under test (unless stated): `-ngl 99 -cmoe -t 48 -fa on -c 72000 -np 1 --jinja`, docker `--cpuset-cpus 24-47,72-95` (node 1), GPU 0, no DSpark.
All raw files are on the host in `~/bench165/prof/` (scripts `an1.py`..`an7.py`, `bw/bw.c`, `meta.py`; traces in `out/`).

Marks: **MEASURED** = read from a trace or counter in this session. **DERIVED** = arithmetic on measured numbers. **UNVERIFIED** = a guess or a projection that I did not test.

---

## 0. Short answer

A typical decoded token takes about **92 ms**. It runs one step after another. The GPU and the CPU almost never work at the same time:

| part of one token (typical token, light trace) | ms | share |
|---|---:|---:|
| CPU routed experts, layers 0-35 (pages on node 1, local) | ~41.7 | 45% |
| CPU routed experts, layers 36-39 (**pages on node 0, remote**) | ~23.0 | 25% |
| GPU work (attention, indexer, hyper-connections, shared expert, router, head), including ~3.6 ms launch/sync gaps | ~25.3 | 28% |
| Token head: sampling, graph setup, CPU split 0 (token-embd + Engram rows), first uploads | ~1.0 | 1% |
| **total** | **~92** | |

The three biggest facts:

1. **25% of the token is 3.x layers whose expert pages live on the wrong NUMA node.** Node 1 has 258 GB in total. The routed experts are 269 GiB (289 GB). They cannot all fit on node 1. `numa_maps` of the server shows 21.1 GiB of shard 7 on node 0. Shard 7 holds layers 33-39, and the node-0 part is the tail: layer 36 (part), 37, 38, 39. Those layers take **6.8-7.3 ms** each. Local layers take **1.10 ms**. The probe in section 4 explains this: node-1 cores read node-0 page-cache pages at only **~15 GB/s**.
2. **The local CPU expert phase already runs at the node's practical read bandwidth.** It moves 112.8 MB per layer in 1.10 ms, which is about 102 GB/s. A plain AVX2 read of the same kind of pages (page cache, 4 KiB pages, node 1) measures 82-99 GB/s. So faster kernels will not help much here. The only ways to gain are to read fewer bytes, to use more memory bandwidth (the other socket, the GPU), or to overlap with GPU work.
3. **The GPU half (~25 ms) and the CPU half (~65 ms) are strictly one after the other.** Each layer goes: GPU segment (0.59 ms) → D2H 20 KB → CPU experts → H2D 120 KB → next GPU segment. The GPU sits idle for about 72% of the token.

Engram (lazy) row reads cost almost nothing: under 0.1 ms of CPU per token, with no t/s difference between new and repeated text. But they do put about 200 KB per token of new page cache onto node 1 (section 5).

---

## 1. Commands

```bash
# stock server (unprofiled baseline)
docker run -d --name ds41-prof --gpus '"device=0"' -e CUDA_DEVICE_ORDER=PCI_BUS_ID --ulimit memlock=-1 \
  --cpuset-cpus 24-47,72-95 -v ~/server/models:/models:ro -p 8392:8080 llamacpp:v100-server \
  -m /models/DeepSeekV4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
  --host 0.0.0.0 --port 8080 --jinja -np 1 -fa on -c 72000 -ngl 99 -cmoe -t 48

# nsys: binary copied out of llamacpp-prof:164p10-nsys (2025.1.3) to ~/bench165/prof/nsight-systems, mounted at /opt/nsys
#  heavy: --entrypoint /opt/nsys/bin/nsys ... launch --session=s1 --trace=cuda,osrt --cuda-graph-trace=node /app/llama-server <same args>
#         (+ --cap-add SYS_ADMIN --cap-add PERFMON --security-opt seccomp=unconfined)
#         nsys start --session=s1 --sample=process-tree --sampling-period=209350 --backtrace=none --cpuctxsw=process-tree
#         -> 100-token warm request, then a 128-token request is captured
#  light: launch --trace=cuda --cuda-graph-trace=graph ; start --sample=none --cpuctxsw=none ; 390-token request
# export: nsys export --type sqlite ; analysis with python3/sqlite3 (an1..an7.py)

# llama-bench decode
llama bench -m ... -ngl 99 -ncmoe 40 -t 48 -fa on -p 0 -n 128 -d 0,400 -r 3
# llama-bench prefill
llama bench -m ... -ngl 99 -ncmoe 40 -t 48 -fa on -p 4096 -n 0 -b 4096 -ub 4096,2048,512 -r 1
llama bench -m ... -ngl 99 -ncmoe 40 -t 48 -fa on -p 16384 -n 0 -b 4096 -ub 4096,2048,512 -r 1 --no-warmup
# split layout
GGML_SCHED_DEBUG=2 llama bench -v ... -p 0 -n 1 -r 1 --no-warmup
# read-bandwidth probe (host, reads ONLY pages that are already resident; refuses otherwise; move_pages() reports the node)
taskset -c 24-47,72-95 ~/bench165/prof/bw/bw <shard> <offset> <len> <threads> <reps>
```

Requests: chat, `temperature 0`, `enable_thinking false`. The prompt is "Explain how a B-tree differs from an LSM tree. About 300 words." (the same as `probe.sh`), plus 3 new-topic prompts for the Engram test.

---

## 2. Throughput numbers and noise

| run | t/s | ms/token | note |
|---|---:|---:|---|
| server, unprofiled, repeated prompt, 3x390 tok | 11.10 / 10.95 / 11.20 | ~90.5 | MEASURED this session |
| server, unprofiled, 3 new prompts x400 tok | 10.99 / 11.01 / 11.00 | ~91 | MEASURED |
| probes.log `numa1-t48` (earlier session) | 10.11 / 10.72 / 10.84 | 92-99 | earlier, same config |
| server under light nsys (390 tok) | 9.81 | mean 101.9, **median 91.5** | the mean is pulled up by stalls (section 7) |
| server under heavy nsys (128 tok) | 9.31 | mean 107.4, median 97.4 | per-kernel trace + CPU sampling adds ~6 ms/token |
| llama-bench tg128 @ d0 (r=3) | 10.19 ± 0.35 | 98 | MEASURED |
| llama-bench tg128 @ d400 (r=3) | 9.63 ± 0.12 | 104 | MEASURED |

**(e) llama-bench and the server: mostly in line.** llama-bench is 5-10% lower than the unprofiled server (10.19 vs ~11.0). That fits the run-to-run spread seen in probes.log (10.1-11.2) together with the stall tokens in section 7. The cause of the gap is UNVERIFIED: llama-bench uses `--poll 50` and its own threadpool setup, while the server uses its own. Use the server numbers as the reference, and use llama-bench only for A/B with the same tool.

Coherence check: I read the outputs (`out/base3.json`, `out/fresh1..3.json`, `out/prof.json`). All of them are fluent and on topic (B-tree vs LSM, the Hanseatic League, the monarch life cycle, cricket for baseball fans). The repeated prompt keeps the same text across runs.

---

## 3. (a) Per-token split: GPU busy vs CPU experts vs waiting

Method: inside one token (from one logits D2H, 517,120 B, to the next) each MoE layer shows as
`D2H 20,480 B (ffn_norm act) + D2H 24 B (topk ids)` → CPU split → `H2D 122,880 B (6 x 5120 f32 expert outputs)`.
"CPU window" = from the end of the act D2H to the start of the result H2D.
The CUDA runtime calls inside a window are only the sync and the memcpy issue (median 4-7 µs). The issue-to-execute time of the H2D is 18 µs. So the window is **pure CPU split time** (MEASURED, `an1.py`, runtime-call breakdown).

GGML_SCHED_DEBUG=2 shows 81 splits per decode graph (MEASURED, `out/schedmulti.txt`):
`SPLIT 0 CPU` (token_embd get_rows + 2 Engram get_rows) → for each layer `CUDA` → `CPU` (MUL_MAT_ID gate, MUL_MAT_ID up, SWIGLU_CLAMP, MUL_MAT_ID down) → … → final CUDA split (weighted sum, hc head, output).
The weighted sum of the 6 experts runs on the GPU (`moe_weighted_reduction`).

| quantity per token | heavy trace (128 tok) | light trace (390 tok, typical tokens <=110 ms) |
|---|---:|---:|
| wall | 97.4 median / 107.4 mean | **92.1** |
| CPU expert windows, sum of 40 | 77.8 mean | **65.7** |
| GPU segments wall (incl. launch gaps) | 27.0 | ~25.3 (DERIVED: rest − head) |
| of which GPU kernel busy | 21.7 (1705 kernels/token) | n/a (graph-level trace) |
| memcpy busy | 1.4 | 1.25 |
| head (prev logits end → first GPU op of next token) | 1.44 median | 0.96 |
| GPU fully idle | ~84 ms (78%) | ~67 ms (72%) |

CPU-side waiting: in the heavy trace, `cudaStreamSynchronize` totals 18.5 ms per token. That is the main thread waiting on GPU segments. `cudaGraphLaunch` is about 40 calls per token, 223 µs each, about 9 ms per token. These numbers are inflated by CUPTI node tracing (UNVERIFIED how much). In the light trace the GPU segment wall exceeds kernel time by ~0.09 ms per segment, about 3.6 ms per token in total.

CPU thread samples (heavy trace, leaf symbol, 48 OMP threads, ~70 µs period), MEASURED, `an2.py`:

| window class | `ggml_vec_dot_mxfp4_q8_0` | libgomp barrier spin (`…8a2`) | libgomp idle spin (`…6c2`) | other |
|---|---:|---:|---:|---:|
| local layers (1-35) | 63% | 24% (+2.7% nearby) | 6% | ~4% |
| layers 37-39 (remote) | 86% | 9% | 1.5% | ~3% |
| outside windows (GPU running) | — | — | 98% | sampler etc. |

So while the GPU runs, all 48 threads spin in libgomp. In local layers about a quarter of thread time is barrier wait (load imbalance across 6 experts × 3 matmuls, or the end-of-op barrier). `quantize_row_q8_0` and `ggml_compute_forward_glu` are each under 0.3%.

---

## 4. (b) CPU expert MUL_MAT_ID time per layer and RAM bandwidth

Bytes touched per layer per token: 6 experts × (gate + up + down) × 2304×5120 MXFP4 (17 B per 32 weights) = 6 × 3 × 6,266,880 B = **112.8 MB**. Per token, 40 layers: **4.51 GB** (DERIVED from the GGUF headers, `meta.py`).

Per-layer CPU window, median µs (MEASURED; the light trace is closer to unprofiled):

| layer | heavy | light | effective GB/s (light) | where the pages are (`numa_maps`, shard map) |
|---|---:|---:|---:|---|
| 0 | 3035 | 2880 | 39 | node 1 (shard 2) — **unexplained**, see below |
| 1 | 1334 | 1293 | 87 | node 1 (Engram layer, +0.2 ms unexplained) |
| 2-35 (each) | 1134-1151 | 1095-1112 | **~102** | node 1 |
| 36 | 1796 | 1804 | 63 | node 1 + node 0 (split) |
| 37 | 6855 | 6818 | 16.5 | node 0 |
| 38 | 7208 | 7118 | 15.8 | node 0 |
| 39 | 7438 | 7291 | 15.5 | node 0 |
| **sum** | 77.8 ms | **64.7 ms** | 4.51 GB / 64.7 ms = **70 GB/s average** | |

Placement evidence (MEASURED from `/proc/<server pid>/numa_maps`, `out/numa_maps.txt`). Shards 2-6 (layers 0-33) are 100% on node 1. Shard 7 (layers 33-39) is 23.7 GiB on node 1 and **21.1 GiB on node 0**. Node 1 page cache is full (MemFree ~1.1-2.7 GB, FilePages ~254 GB).

Bandwidth probe (MEASURED, `bw/bw.c`; it reads 2-8 GB of already-resident model pages with N threads; `move_pages` confirms the node; there are 3 reps and the spread is shown):

| reader CPUs | pages on | GB/s |
|---|---|---|
| node 1 (48 thr) | node 1 (shard 4) | 82-99 (8 GB), 64-88 (4 GB) |
| node 1 (24 thr) | node 1 | 83-99 |
| node 1 (48 thr) | **node 0** (shard 7 tail) | **14.6-15.2** |
| node 0 (48 thr) | node 0 | 35-39 |
| node 0 (48 thr) | node 1 | 36-42 |

Reading:
- Local expert reads reach ~102 GB/s, which is at or above the simple probe. The CPU MoE phase for local layers is **memory-bandwidth bound already**. A theoretical 8-channel DDR4-3200 node gives 204.8 GB/s. 4 KiB page-cache pages and page-table walks are likely part of the gap (UNVERIFIED; anon THP memory via `--load-mode none` would need 269 GB of anon RAM and would push out the page cache, so I did not test it).
- Layers 37-39 match the 15 GB/s remote probe almost exactly. They cost **(7.1 − 1.1) × 3 + 0.7 ≈ 18.7 ms per token** above local speed (DERIVED).
- Node 0 is slow even for its own cores (35-39 GB/s). The reason is UNVERIFIED: maybe fewer DIMMs or channels on socket 0. I cannot see the DIMM layout without root (`dmidecode` and edac are not readable). The earlier `t24-node0` probe (5.7 t/s vs 7.8 on node 1) agrees with this.
- **Layer 0 runs 2.6× slower than other local layers.** This holds every token, and for cached and new Engram n-grams alike (an6.py). It is not Engram: the Engram rows are gathered in split 0, before the GPU starts. It is not CUDA waits: the window is pure CPU. It is not page placement: the probe on layer-0 pages reads at the normal speed. The samples show more `vec_dot` time, not more barrier time. Cause UNVERIFIED. One idea: after the ~2.5 ms GPU-only gap (output head + head + segment 0) the threads or caches are cold, or the CPU clock drops. Worth ~1.8 ms per token.

Projection (UNVERIFIED): if all 40 layers ran at the local 1.10 ms, the CPU part would be ~44 ms. The token would be ~70 ms, about 14.3 t/s without DSpark, on the same single GPU. This is consistent with the earlier probe `numa1-t48-ncmoe38` (moving layers 38-39 to the GPU took decode from ~10.5 to ~12.3 t/s).

---

## 5. (c) Engram (lazy-mode) row-read cost

Shape (from the GGUF headers): `ple.layers = [1, 14]`, 3 n-gram orders × 8 heads = 24 heads per Engram layer, 256-dim Q8_0 rows (272 B). The table is `per_layer_token_embd` [256, 768,022,850] Q8_0, **194.6 GiB**, lazy-mapped (mmap + `madvise(WILLNEED)` prefetch through `llama_prefetch_rows`). Per token: 2 × 24 = **48 random rows, ~13 KB of payload, ~48 distinct 4 KiB pages**.

| measure | value | status |
|---|---|---|
| minor faults per token, new text | ~48 (19,100-19,200 per 400 tokens) | MEASURED (`/proc/1/stat`) |
| major faults | 0 (counter stayed at 3 after load) | MEASURED |
| disk read per token, new text | ~205 KB (`read_bytes` +80 MB per 400-token request) | MEASURED (`/proc/1/io`) |
| t/s, new text vs repeated text | 11.00 vs 10.95-11.20 | MEASURED, no visible difference |
| CPU samples in `dequantize_row_q8_0` (Engram rows + token_embd row) | ~0.05 ms/token | MEASURED (sampling), small |
| head gap (all of: sampling 0.38 ms, graph prep, split 0, uploads) | 0.96-1.44 ms | MEASURED |
| GPU side: `engram_kv` matvec (2 × 25600×1280 Q8_0, 167 MB each) | 0.41 ms/token | MEASURED |
| GPU side: engram gate/dot/hc mixing | ~0.05 ms (part of "elementwise") | MEASURED (approx) |

Verdict: the Engram CPU read cost is under 0.1 ms per token, and the readahead hides the disk latency. The GPU cost, ~0.45 ms per token, is mostly the `engram_kv` matvec.
**A side effect that matters for serving:** each new token brings ~200 KB of new page cache. The faults come from node-1 threads, so the pages land on node 1. Node 1 MemFree fell 2.5 → 1.1 GB over ~1,200 tokens (MEASURED). Over a long session this can push the kernel to reclaim on node 1, which can mean expert pages (UNVERIFIED that experts actually get evicted). In this session node-1 FilePages moved by up to −0.8 GB around the nsys runs, and the bandwidth probe found a few 0.01-0.03% non-resident holes in shard 7. For our build: read Engram rows with `pread` into a small buffer, or with `O_DIRECT` (no page cache), or keep that table's page cache on node 0.

---

## 6. (d) GPU-side time per layer (heavy trace, kernel time per token, ~127 tokens, KV depth ~20-150)

Per-layer GPU segment (from the expert result H2D of layer l−1 to the act D2H of layer l; it holds the weighted sum + hc_post of l−1 and the hc_pre + attention + router of l):

| segment | wall ms | kernel ms | kernels |
|---|---:|---:|---:|
| plain layer (3-7, 9-13, 15-19, 21-23, 25-27, 29-31, 33-35, 37-39) | 0.59 | 0.48 | 36 |
| indexer layers 24, 28, 32, 36 | 0.73 | 0.585 | 54 |
| KV-source + indexer layers 2, 8, 20 | 0.80-0.85 | 0.65 | 72-73 |
| layer 1 (Engram) | 0.85 | 0.72 | 54 |
| layer 14 (Engram + KV source + indexer) | 1.07 | 0.90 | 90 |
| layer 0 | 0.52 | 0.39 | 29 |
| tail (last weighted sum + hc head + output norm + head) | 1.12 | 0.95 | 18 |
| **sum** | **27.0** | **21.7** | ~1705 |

By category (kernel time per token):

| category | ms/token | calls/token | share |
|---|---:|---:|---:|
| attn proj q_b (1280→32768, 44.6 MB, ~510 GB/s) | 3.49 | 40 | 15.9% |
| attn out_b (8192→5120) + shared-expert down (2304→5120) | 3.30 | 80 | 15.1% |
| attn out_a grouped (8 groups, 35.7 MB, ~695 GB/s) | 2.05 | 40 | 9.4% |
| flash attention (tile + combine) | 2.01 | 81 | 9.2% |
| shared expert gate/up | 1.65 | 40 | 7.5% |
| rms_norm | 1.59 | **255** | 7.2% |
| hyper-connections kernels (hc_pre/post/comb/weights) | 1.43 | 325 | 6.5% |
| hc_fn matvec (F32 20480×24) | 0.66 | 80 | 3.0% |
| output head (129280×5120 Q8_0, ~840 GB/s) | 0.84 | 1 | 3.9% |
| MoE topk + weighted reduction | 0.68 | 81 | 3.1% |
| KV / compressor gather, copy, concat, set_rows | 0.66 | 158 | 3.0% |
| attn q_a | 0.57 | 40 | 2.6% |
| router gate_inp (F32 5120×384) | 0.55 | 40 | 2.5% |
| rope | 0.42 | 137 | 1.9% |
| quantize act → q8_1 | 0.41 | 164 | 1.9% |
| engram_kv matvec | 0.41 | 2 | 1.9% |
| indexer: lightning score + argsort top-k (+ q_b 0.12) | 0.50 | 33 | 2.3% |
| attn kv (+compressor kv) | 0.38 | 47 | 1.7% |
| other elementwise | 0.18 | 64 | 0.8% |
| **total** | **21.9** | ~1720 | |

Rolled up: **attention ≈ 12.9 ms** (projections 9.9 + FA 2.0 + rope, KV and compressor 1.1). **Hyper-connections ≈ 2.1 ms.** **Indexer ≈ 0.5 ms** at this short depth (this grows with context). **Shared expert + router + topk ≈ 3.6 ms.** **Norms and quantize ≈ 2.0 ms.** **Output head ≈ 0.85 ms.** **Engram ≈ 0.45 ms.**
The GPU reads about 8.4 GB of dense Q8_0/F32 weights per token (DERIVED). The big mat-vecs reach 500-840 GB/s on the 900 GB/s HBM2. The ~900 kernels shorter than 5 µs (norm, rope, hc, quantize, copy) add up to ~5 ms of launch-bound time. That is a fusion target.

---

## 7. Tail stalls (noise source)

Light trace, 389 tokens: p10 90.6, p50 91.5, p90 94.4, **p99 181, max 1337 ms**. Three tokens took more than 1 s, and 10 tokens took more than 110 ms. In every one of them the extra time is inside the **CPU expert windows**: single windows of 21-36 ms, in any layer, not only the remote ones. The GPU part stays at ~26 ms. Heavy trace: 13 of 127 tokens took more than 110 ms, the same pattern. The probe logs show the same as `tg_3s` dips to ~8.6 t/s. Cause UNVERIFIED. Candidates: node-1 memory pressure (MemFree ~1-2.5 GB, kswapd reclaim or compaction), re-faulting expert pages that were pushed out (the probe found small non-resident holes in shard 7), or OS jitter on the 48 spinning threads. This costs ~10% of mean t/s on long generations (mean 101.9 vs median 91.5 in the light trace).

---

## 8. Prefill (llama-bench, `-ngl 99 -ncmoe 40 -t 48 -fa on -b 4096`, node-1 cpuset, r=1, single run each)

| prompt | -ub 512 | -ub 2048 | -ub 4096 |
|---|---:|---:|---:|
| pp4096 | 43.65 t/s (11.7 s per ubatch) | 101.65 t/s (20.1 s per ubatch) | **135.10 t/s** (30.3 s per ubatch) |
| pp16384 | 42.90 t/s (11.9 s per ubatch) | 98.05 t/s (20.9 s per ubatch) | **134.49 t/s** (30.5 s per ubatch) |

VRAM peak at pp4096 (all three ubs, 2 s sampling): 13,053 MiB, so ub 4096 fits easily on 32 GB.
During the whole pp16384 run, `nvidia-smi dmon` (2 s samples) shows `rxpci` (host→GPU) **pinned at a median of 6.92 GB/s** in every active phase (mean 3.9-6.8 GB/s), with SM at 100%. So prefill is driven by the CUDA backend's op-offload. For every ubatch it copies the expert weights from the **pageable mmap** to the GPU (MUL_MAT_ID batch ≥ 32). The ~6.9 GB/s ceiling is a pageable-memory copy rate. PCIe3 x16 from pinned memory would allow ~12 GB/s (UNVERIFIED on this box).
Reading (DERIVED): the time per ubatch is almost the same at 4k and 16k (30.3 vs 30.5 s at ub 4096). The prompt's own attention cost is small next to moving the weights. A bigger ubatch spreads one weight sweep over more tokens: 512 → 2048 → 4096 gives 43 → 100 → 135 t/s. At ~6.9 GB/s, 30 s is ~200 GB and 11.8 s is ~80 GB. So the smaller ubatches copy fewer bytes. A likely reason is that only the experts actually used get copied, and routing is skewed (UNVERIFIED).
Levers for our build (UNVERIFIED): pin and register the host expert memory, or stage through pinned double buffers, to approach 12 GB/s. Use the 2nd GPU's PCIe link in parallel. Use ub ≥ 4096 when VRAM allows (13 GB peak at ub 4096 leaves room for ub 8192). Keep the GPU-resident expert layers out of the stream.
Noise: one run each (r=1), pp4096 with warmup and pp16384 without (`--no-warmup`).

---

## 9. What this means for our implementation (levers ranked by measured ms per token)

1. **NUMA placement of experts (−18.7 ms/token, ~25%).** Node 1 cannot hold all 289 GB of experts. Choose on purpose which ~20 GiB miss out, and handle them: (a) put those layers' experts on the GPU(s) (that is what `ncmoe 38/39` does by accident: the last layers are both the remote ones and the ones `-ncmoe` offloads); (b) compute node-0-resident experts with node-0 threads (local 35-39 GB/s gives ~3 ms per layer instead of 7) — UNVERIFIED; (c) split each layer's experts across both sockets and run two thread pools in parallel. The aggregate bandwidth would be ~100 + ~38 GB/s — UNVERIFIED. Also: the 2-GPU split tests should place the GPU-resident expert layers exactly where node 1 overflows.
2. **Overlap the GPU with the CPU (up to ~25 ms hidden, in theory).** Today the GPU is idle 72% of the time and the 48 CPU threads spin during GPU segments. Candidates: run the shared expert (~2.4 ms) and router post-processing on the GPU at the same time as the CPU routed experts. Use speculative or multi-token batches (DSpark) so each 112.8 MB expert read serves more than one token. This is the main reason DSpark n=1 reaches 13 t/s.
3. **The CPU expert phase is bandwidth bound (~102 GB/s local).** Kernel work will gain little, except: the ~24% barrier spin, and the layer-0 anomaly (~1.8 ms). Fewer bytes per token needs a GPU expert cache for hot experts. Higher bandwidth needs both sockets, and maybe huge pages (UNVERIFIED).
4. **GPU segment (~25 ms):** about 9.9 ms of attention projections at 510-700 GB/s, ~5 ms of tiny launch-bound kernels (255 rms_norm, 325 hc, 164 quantize, 137 rope calls per token), and ~3.6 ms of graph-launch and sync gaps across 40 GPU splits. Fusions and fewer splits help here.
5. **Engram:** negligible for speed. Keep its page cache off node 1, or read it with `O_DIRECT`.
6. **Tail stalls:** worth ~10% of mean t/s. Find the cause before quoting long-run numbers (watch node-1 reclaim: `/proc/vmstat` `pgscan_kswapd`, `pgsteal` per node).

## 10. Things that were not measured / caveats

- No hardware perf counters (`perf` is not installed, and no root). Bandwidths are bytes ÷ time, not DRAM counters.
- The heavy trace adds ~6 ms per token (97.4 vs 91.5 median). Its GPU kernel times are taken as close to true; its launch gaps are inflated.
- The KV depth during the traces was short (~20-530 tokens). Attention and indexer costs at 16k-72k depth were not profiled.
- The decode config used `-cmoe` only, not the best config (`-ncmoe 39 + DSpark`). The DSpark draft step was not profiled.
- Page cache: every run was checked with `numastat -m` before and after. Node-1 FilePages stayed in 254.0-255.1 GB (start 254.9 GB). The nsys run lowered it by about 0.8 GB, and later runs restored it. No eviction was triggered on purpose. The prefill runs left node-1 FilePages at 255.1-255.2 GB. Node-0 FilePages grew by ~7 GB during the prefill runs (from 41.5 to 48.9 GB). Cause UNVERIFIED: maybe evicted shard-7 or Engram pages being read back.
