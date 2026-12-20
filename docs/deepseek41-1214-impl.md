# #165 - DeepSeek-V4.1-Flash-1214 in the fork: implementation doc

Status: APPROVED 2026-12-18 (v2: the independent review's 2 blockers + 13 majors folded in, see section 11).
The user's picks are in section 9a. Work on branch `165`, a commit per step. Parent plan: `docs/deepseek41-1214-plan.md` (facts, stock
probes in sections 11-12). Research behind this doc: `research/165/` (A port inventory, B Lapilli/Basalt, C other
engines, D stock profile, S1 hardware, impl-review).

## 1. Goal and contract (user, 2026-12-18)

- Our fork serves DeepSeek-V4.1-Flash-1214 on 10.5.6.2's V100s faster than Lapilli, the best engine there.
- Race file: unsloth **UD-Q4_K_XL** (MXFP4 routed experts 269 GiB, Q8_0 Engram table 195 GiB, Q8_0/F32 rest) + the
  1214 DSpark drafter (Q8_0, 7.98 GB) + mmproj-F16 (vision). User: vision YES, DSpark YES, 1 V100 first, then 2.
- Quality: stock llama.cpp quality and accuracy. No lossy shortcut (no top-5 routing, no lossy requant, no
  approximate kernels). Gate definition: section 7 (user decision D1).
- Two possible bars (user decision D0):
  - Lapilli v0.12 as served today: 1 V100, 1017 GSQ-RCO IQ2_XXS pack (its own table: KLD 0.43 / top-1 80 % vs BF16,
    expert 8.6 MB vs our 18.8 MB): decode 23-30 t/s short, 10.6-22 after 15-51k prompts; prefill 90-120 t/s at
    2-5k, 240-280 at 17-47k.
  - Lapilli on OUR file (#166, Q8_0 Engram support; needs the disk decision first) - the fair same-file bar.

## 2. Where we start (measured 2026-12-18, stock image `llamacpp:v100-server` 6ffc54b77, same file)

| Shape | decode t/s |
|---|---|
| stock defaults (`-cmoe`, 48 thr both nodes, page cache spread) | 7.1-7.3 |
| experts in node-1 page cache (`numactl --preferred=1` preload), `-t 48` on node 1 | 10.1-11.2 |
| + DSpark n-max 1 + layer 39 experts on GPU | 13.0-13.1 |
| 2 V100, layer split, 2 expert layers per card by `-ot`, DSpark n1 | 15.7-15.9 |
| 2 V100, `-sm tensor` + NCCL (best of 3 shapes) | 12.8-14.8 |
| prefill, 1 V100, `-ncmoe 40`, ub 512 / 2048 / 4096 (t/s) | 43 / 98-102 / 134-135 |

Per-token profile (research D, `-cmoe -t 48` node 1, ~92 ms/token, nothing overlaps):
- CPU routed experts, layers 0-35: 41.7 ms = 1.10 ms/layer = ~102 GB/s, i.e. already at node-1 bandwidth
  (112.8 MB of experts per layer, 4.51 GB per token; GB = 1e9 bytes throughout this doc).
- CPU routed experts, layers 36-39: 23.0 ms. Their pages sit on node 0 (experts 289 GB > node 1's ~258 GB of
  page cache), and node-1 cores read node-0 pages at 15 GB/s: 25 % of the token.
- GPU segments 25.3 ms: kernels 21.7 ms in 1,705 kernels/token (~900 tiny ones ~5 ms). Split: attention 12.9,
  HC 2.1, shared expert + router + top-k 3.6, rms_norm 1.6, indexer 0.5, head 0.84. GPU idle 72 %.
- Layer 0 is 2.6x slower (2.9 ms), cause unknown. 24 % of CPU thread time is barrier spin.
- Tail stalls: p99 181 ms, 3 of 389 tokens > 1 s, all inside CPU expert windows (~10 % of mean t/s), cause unknown.
- Engram: 48 row reads/token, < 0.1 ms while the table is in page cache.
- Prefill: bound by expert bytes over PCIe (~6.9 GB/s, already from pageable memory; pinned measured 6.70 vs
  pageable 6.57 in S1, so pinning is NOT a lever here).

Hardware: node-1 RAM 122 GB/s (252 GiB), node-0 37 GB/s (220 of 256 GiB seen: suspected bad or mismatched DIMM, the
user's to check), all 3 V100 on node 0, H2D 6.7 GB/s from either node, Gen3 x8 each, ~13.5 GB/s for 3 at once.

## 3. The arithmetic of the target (DERIVED; every term is measured as its lever lands)

Decode of one token is a chain: layer l+1's attention needs layer l's MoE output. So only the GPU work that runs
DURING the CPU expert work of the same layer can hide: the shared expert (~2.5 ms/token) and the GPU-cached routed
experts (~1-2 ms). Attention, HC, norms, router and head (~20-22 ms today, ~13-17 ms after fusions) stay serial.

| 1 V100 (CPU bytes 4.51 GB x 0.79 = 3.56 GB if the GPU cache covers 21 % of picks) | ms |
|---|---|
| CPU experts at node-1 speed (~102 GB/s) | ~35 |
| CPU experts at ~130-140 GB/s (both nodes, each expert row-split, L1) | ~26 |
| serial GPU after fusions (L4) | ~13-17 |
| handshakes (40 per token) | ~2-4 |
| **token** | **~41-56 ms = 18-24 t/s; with DSpark n1 (~+10 %) ~20-26 t/s** |

2 V100 (37 % coverage): ~21-28 t/s, ~23-31 with DSpark.

What this means, stated plainly:
- On short chats, ONE V100 on the Q4_K_XL most likely does NOT beat Lapilli's 23-30 t/s, which Lapilli gets from a
  2-bit file with 2.2x smaller experts and much lower quality.
- The likely wins are:
  - decode after long prompts (Lapilli drops to 10.6-22, because it loses its GPU cache to prefill);
  - prefill, with prompt prune + big ubatches;
  - 2 V100s;
  - the same-file race (#166).
- The biggest unknown is the GPU cache's real hit rate on 1214. The 21 %/37 % figures are Strata's STATIC profile
  of an older checkpoint (recorded before 2026-11-11, i.e. 1017 or earlier). Lapilli reaches ~80 % hits with a
  dynamic cache, but it promotes ~14 experts per token; at our 18.8 MB that is ~263 MB = ~39 ms of PCIe per token,
  which is not sustainable. A fill budget of ~0.35 x 6.7 GB/s x 35 ms = ~80 MB (~4 experts/token) is. Where 1214
  lands between static and dynamic is measured in step L2.

## 4. Route: port mainline's deepseek41 into the fork (research A)

Mainline's `llama_model_deepseek41` derives from mainline's refactored deepseek4 class and its helpers; the fork's
deepseek4 is a different class tree. So the port follows the #164 pattern:
- new `src/models/deepseek41.cpp` (~1,250 lines);
- a private copy of mainline's deepseek4 helpers + hparams loader (~700-800);
- a renamed private copy of mainline's dsv4 KV cache with its V4.1 branches (~2,700);
- ~20 guarded hunks in shared files.
The fork's `deepseek4.cpp` and its dsv4 cache stay untouched, so V4-0731 is safe. Port FROM upstream/master
80ca635e1; the stock build on 10.5.6.2 hashes identical for every deepseek41-relevant file.

Dependency choices:
- `ggml_rope_set_offset`: not ported; each use becomes view + rope + concat (fork deepseek4.cpp:881-917 math; a few
  extra concat kernels).
- `n_kv_max` in attention: dropped, as in #164. This matters only for prefill; decode takes the gather path.
- `ggml_swiglu_clamp`: not needed (fork clamp + `swiglu_split` is the same math).
- Mainline's own MoE cache (3.2k lines) and #34173: not ported; the fork's cache + doorbell is used instead.
- The fork already has `prefetch_rows` / `gather_tables` (llama-model.h:742-756). The Engram table MUST be nominated
  as a gather table (with `LLAMA_MMAP_RANDOM`), or the shard map's MAP_POPULATE (llama-mmap.cpp:532) pages in all
  195 GiB at load.
- Missing indexer CUDA commits upstream: check them; they matter for long-context decode, our best race leg.

Sites where a miss computes wrong with no error (research A section 2 + review):
- clamp-before-SiLU: llama-graph.cpp:1673 (shared), :2225 (routed), :2116 and :2300 (MoE-cache chains),
  llama-moe-doorbell.cpp:124 (CPU misses);
- weight-sum epsilon, :2032: `scale_bias(sum, 1, 1e-20)` for deepseek41;
- rope type, llama-model.cpp:3367: the switch falls through to NONE (:3494) if missed;
- the token stored for embedding (image) rows feeds the Engram hash: the fork stores
  `ple_image_token_id`/`ple_eos_token_id` (llama-kv-cache.cpp:1258-1264), mainline `ple_embd_token` = NULL for
  deepseek41. Wrong with vision on;
- semi-silent: llama-model.cpp:3082 (nextn filter), :3282 (`n_swa` = 0), the K/V type check;
- **must NOT add** deepseek41 at llama-kv-cache.cpp:367 (indexer-K Hadamard rotation is off for V4.1).

Softplus: mainline computes `log1pf(expf(x))`, the fork `logf(1+expf(x))`; porting it globally shifts V4-0731
routing. Proposal: a per-op mode only deepseek41 turns on (~40 lines), done BEFORE P3, so the CPU-only port can aim
at bitwise-identical logits with stock (D2).

In scope (user): chat template + DSML tool calls + thinking (~340 lines), DSpark (~350-450: the 74bca3950-era dflash
hunk + the efa8709c5 SWA replay), vision (~700, needs 7798007a2 + 9400c8946 first).

Size: text-only core ~5.1-5.3k lines; everything ~7.5-8.5k. Effort ~5-7 sessions before speed work.

## 5. Port steps (each builds and is gated; reference = the stock build on 10.5.6.2, same file and flags)

- P0 Worktree `llama.cpp-work/165` (branch `165`) from master 966de1022. Drop in deepseek41.cpp; the compile errors
  are the adaptation list.
- P1 Registry, keys, hparams, tensors, Engram as a gather table, stub graph. Gate: loads the real GGUF without
  paging in the table; `print_info` matches stock's.
- P2 dsv41 KV cache copy + model routing; upstream arch tests ported. Gate: a synthetic deepseek41 decodes on CPU.
- P2b Softplus mode (D2).
- P3 Dense graph on CPU. Gate: logits BITWISE equal to stock CPU on 32 tokens (the relevant files are
  hash-identical), else KL at the noise floor with top-1 100 %.
- P4 Sparse path on CUDA, 1 V100, `-cmoe`. Gates:
  - G-base (section 7) against stock, same flags;
  - 4 texts read;
  - the #164 no-regression ladder (V4-0731, GLM-5.3, Flash-Next byte identity).
- P5 Prompt prune (efa8709c5). Gate: prune on/off at KL noise at 2k/16k (rounding moves; G-ref, not G-exact).
- P6 Chat/DSML/thinking. Gates: ported test-chat cases, a live tool call, thinking on/off.
- P7 DSpark. Gates: greedy text spec-on == spec-off with the cache frozen; acceptance ~0.67 at n-max 1 (stock's).
- P8 Vision. Gates: one image prompt, text read, KL vs stock (exercises the embd-token site).
- P9 Record a 1214 routing profile (the fork writes one at teardown, llama-moe-cache.h:54) for L1/L2 placement.
- P10 VRAM budget per card: weights, KV, compute, the 7.98 GB drafter (on GPU or with its experts on CPU), cache.
- Then the speed levers (section 6), each alone, each gated.

## 6. Speed levers (each: implement, gate quality, measure with Lapilli's `bench_serve.py` client)

In order:
- **L0 MXFP4 repack check.** On AVX2, MXFP4 is repacked (repack.cpp:4695-4699) and cache/doorbell then skip it.
  `--moe-cache` already sets `no_extra_bufts` (common/arg.cpp:3337). Check the load log; S1 says plain = repacked
  speed on node 1.
- **L5 tail stalls + layer-0 anomaly (first, cheap, ~10 %):** find the cause (reclaim under node-1 pressure,
  Engram page faults filling node-1 page cache). Candidate fix: Engram rows read with O_DIRECT into a small row
  cache (Lapilli's way, ~0.25 ms/token), keeping the table out of the page cache.
- **L1 NUMA row split.** Every expert's rows are split across the two nodes in proportion to measured bandwidth
  (~77/23 for 122/37 GB/s); two thread pools pinned per node, each computing its rows of every expert, no
  cross-node barrier (Strata: 531 vs 216 us per expert across vs within a socket). This is exact: each output row is
  computed whole by one node, with the same kernel. Whole experts per node would gain only ~5 % (node 0 is 2.8x
  slower per expert). Expected: removes the 23 ms node-0 penalty and adds node-0 bandwidth (~26 vs ~35 ms for the
  CPU share). Needs bandwidths read at start (DIMM fix may change them). D3 chooses the memory mechanism.
- **L2 GPU hot-expert cache (the fork's MoE cache)** seeded from the P9 profile; misses on the CPU (doorbell), never
  fetched synchronously (one expert over PCIe = 2.8 ms vs ~0.3 ms on the CPU). Fill budget ~80 MB/token;
  `pcie_gbps` set to the measured 6.7 (default 11, llama-moe-cache.h:51-53). Measures the real 1214 hit rate (the
  plan's biggest unknown). Rounding: GPU vs CPU kernels differ at ulp level (G-ref, D1).
- **L3 overlap:** doorbell, one handshake per layer through mapped memory; the shared expert and the GPU hits run
  while the CPU runs the misses; CUDA graphs for the GPU segments. Hides ~3-5 ms/token, not the attention. The
  doorbell sums the misses on the host and joins them as a partial (llama-moe-doorbell.h:7-10), which reorders the
  expert sum: G-ref, not G-exact.
- **L4 GPU segment shrink:** the fork's L7-style fusions (HC, norms; keep eps 1e-20 out of fp16), fuse the ~900 tiny
  kernels, the top-k MoE fusion. Target 25 -> 13-17 ms serial. Each fusion re-gated against unfused.
- **L6 prefill:**
  - prompt prune (P5);
  - ubatch 4096-8192;
  - overlap expert upload with compute (the fork's prefill stream ring);
  - keep the GPU expert cache across long prompts (Lapilli's post-prompt slowdown is it losing its cache).
  Targets: > 135 t/s at 4-16k (stock today), and Lapilli's 240-280 at long prompts.
- **L7 DSpark n-max 1-2**, with the drafter placed per P10; re-tuned after L1-L3, since verify cost changes.
- **L8 two V100s:** layer split with experts placed per card (P2P adds nothing in layer split, measured), the cache
  on both cards. Lapilli keeps P2P off on Volta (it gave wrong data there): any peer read needs its own gate.

## 7. Quality gates (D1: the user's definition of "stock quality")

Facts:
- Any GPU-computed expert rounds differently from the CPU kernel: stock with its cache gave different (fluent) text.
- The fork already drifts ~0.0176 KLD from upstream on V4 (quality-battery reference, TASKS #110).
- The fork's cache/doorbell only engage at n_tokens <= 8 (llama-moe-cache.h:39), so a batched KL run never exercises
  them.
- A dynamic cache makes output depend on earlier requests.

Proposed gates:
- **G-base:** the port with no levers vs stock: KL (ubatch <= 8 when levers are on), top-1, PPL, plus exact-answer
  decode probes (quality-battery skill). It sets the floor every lever is compared to.
- **G-ref:** per lever, KL vs stock within the floor measured between two stock placements with a GPU lane share
  like the lever's (e.g. `-cmoe` vs `-ncmoe 32`, ~20 % of lanes on the GPU); top-1 and exact-answer probes in the
  same band. Applies to cache, doorbell, prompt prune, fusions.
- **G-exact:** levers that only move work without changing per-row arithmetic (L1 row split, L5, DSpark with the
  cache frozen) must give byte-identical greedy text vs the same build without them.
- **Frozen-cache mode** (a seeded, non-promoting cache) for G-exact and DSpark gates and for reproducibility tests.
- **G-text:** read the generated text every leg: decode set, a long prompt, a tool call, an image.
- **G-noregress:** V4-0731 / GLM-5.3 / Flash-Next / Kepler battery unchanged.

## 8. Risks

- R1 Port drift: mainline's dsv41 cache sits on ~20 cache commits the fork lacks; stubs may hide state bugs.
- R2 RAM: experts 269 GiB + Engram pages + KV on 472 GiB; node-1 MemFree fell to ~1 GB during tests; experts can be
  evicted under pressure.
- R3 Node 0 hardware: a DIMM fix changes node-0 bandwidth; L1 must measure, not hardcode.
- R4 Short-chat decode on 1 V100 likely below Lapilli's 1017-pack numbers (section 3). Wins are expected on long
  context, prefill, 2 GPUs and the same-file race.
- R5 The dynamic hit rate on 1214 is unknown; it decides how much L2 gives.
- R6 DSpark lands in common/speculative.cpp, a known merge hotspot.
- R7 Disk: the GGUF fills 10.5.6.2's NVMe (126 GB free); dev images and logs must stay small.

## 9. Decisions for the user

- **D0 Success bar:** Lapilli's current numbers (1017 IQ2_XXS) or Lapilli on our Q4_K_XL (#166, same file, needs the
  disk decision), or both.
- **D1 Quality gate:** G-base + G-ref + G-exact as in section 7 (recommended). The alternative, byte identity vs
  stock everywhere, forbids GPU expert compute and caps speed near stock's ~13-16 t/s. Also: is cache-history
  dependence of the text acceptable (Lapilli's and mainline's caches have it), with the frozen mode for tests?
- **D2 Softplus:** deepseek41-only `log1pf` mode (recommended) / port mainline's change for all (breaks V4-0731
  identity) / keep the fork's form (deepseek41 differs from stock by rounding).
- **D3 Expert memory for L1.** Facts:
  - `mbind` does not place page-cache pages of a regular file: they follow the policy of the task that faults them;
  - `move_pages` can move them only while unpinned;
  - pinned pages cannot migrate.
  Options:
  - (a) the engine faults expert pages in from per-node threads with a node policy (page cache, no extra RAM,
    evictable);
  - (b) anonymous per-node buffers filled at load (cannot be evicted, needs 269 GiB anonymous RAM, slower load);
  - (c) keep the outside `numactl` preload (no code, but no row split).
  Precondition: the node-0 DIMM check.
- **D4 Order:** the full port first (P0-P10), then speed; or the text-only core (P0-P5, P9-P10), then L0-L5, then
  chat/DSpark/vision.
- **D5 Branch and commits:** worktree `llama.cpp-work/165`, commits per step on branch `165` (the user's call).

## 9a. Decisions taken (user, 2026-12-18)

User's words: "go with your recommendation, i dont want to be strick with stock quality what i dont want is to see
degradation in quality ... i want to be able to run it at max speed according to what my hardware can deliver and
retain its quality. so based your decisions around this. do a commit per step on a branch that's fin."

- D0: the bar is the fastest this hardware can deliver with no quality loss. Lapilli's numbers (1017 pack today, our
  file once #166 lands) are reference points, not a stop condition.
- D1: G-base + G-ref + G-exact (section 7). Cache-history dependence is accepted; the frozen-cache mode is used for
  the exact gates.
- D2: deepseek41-only `log1pf` softplus mode matching mainline; other archs unchanged.
- D3: (b) anonymous per-node buffers, filled at load with O_DIRECT reads (no second copy in the page cache).
  Measured 2026-12-18: the box has 472 GiB (node 0 225 GB, node 1 258 GB), so the 269 GiB of experts fit
  (~207 GiB node 1 + ~62 GiB node 0 at the 77/23 split). Why not (a): the 195 GiB Engram table is read through the
  page cache too, and under (a) its reads can evict expert pages; that would make speed vary for no gain. Cost: a
  slower load and 269 GiB held for the serve's life. The node-0 DIMM check stays a precondition for the split ratio.
- D4: the text-only core first (P0-P5, P9-P10), then the levers L0-L5, then chat/DSpark/vision (P6-P8), then
  L6-L8. Reason: the biggest unknown (R5, the dynamic hit rate) is measured earliest.
- D5: worktree `llama.cpp-work/165`, branch `165`, one commit per step.

## 9b. Route changes during the port (2026-12-18)

- P2: no renamed KV cache copy. Mainline itself puts V4.1 into the shared dsv4 cache with every change gated on
  `arch == DEEPSEEK41` (74bca3950); the fork does the same (~280 lines instead of ~2,600 copied lines plus copied
  graph-input classes). For deepseek4 every gated expression evaluates as before (ratios 4/128, overlap
  CSA/indexer true and HCA false, the scratch-row write keyed on a `pad_blocks` flag that is true exactly where the
  old `ratio == 4` test was, `comp_kv_src[il] == il`). Safeguard: the V4-0731 byte-identity leg at P4.
- The fork has no mixed token/embedding ubatches and no `seq_pos_tok_le`; the Engram hash and the shared-history
  check use the fork's equivalents (identical for consecutive positions; vision re-checked at P8).
- The P2 decode gate moves to P3 (it needs the graph).

## 9c. Lever measurements and designs (2026-12-18)

### Hardware, final (user decision: keep 7 sticks on node 0, slot P1-DIMMG1 stays dead)

likwid-bench `load_avx`, 24 physical cores, 8 GB arrays:

| Reader cores -> memory | GB/s |
|---|---|
| node 0 -> node 0 | 38.7 (38.6 with 8 cores: a ceiling, not a core limit) |
| node 1 -> node 1 | 123.7 |
| node 0 -> node 1 | 50.1 |
| node 1 -> node 0 | 14.0 |

Cause: with 7 DIMMs the BIOS interleaves node 0 in 2-DIMM blocks (e820: 3 x 64 GiB + 1 x 32 GiB), so any address
range is served by 1-2 channels. Slot G1 fails training with two different sticks (BERT "DIMM Locate: P0G0 ...
physical memory map-out event"). L1's split uses these numbers (~76/24).

### L0 result: repack buys nothing

Our build, `-cmoe -t 48`, cpuset node 1, experts preloaded into node-1 page cache, probe3 (352 tokens, 3 runs x 2):

| Layout | t/s (non-stalled runs) | text sha |
|---|---|---|
| repacked MXFP4 (default) | 10.16-10.45 | fe5d1a69 |
| plain (`-nr`) | 9.43-10.39 | fe5d1a69 |

Same text, same speed. So the plain layout that the MoE cache, the doorbell and L1 need costs nothing. One run in
three ran at ~4 t/s in both layouts: that is L5.

### L5 diagnosis: Engram rows through the page cache

The Engram table is 208.9 GB (shard 8), the experts 289 GB; RAM is 472 GiB, so the table never fits next to the
experts. One server, counters per request (`~/bench165/l5.sh`):

| Run | Request | t/s | server major faults | kswapd pages scanned / stolen |
|---|---|---|---|---|
| same prompt x 6 | 1 | 3.98 | 801 | 32.7 M / 56 k |
| | 2-6 | 10.41-10.44 | 0-166 | 0 |
| 10 different prompts | 1 | 3.50 | 276 | 32.7 M / 60 k |
| | 2-5, 7, 8, 10 | 9.89-10.38 | 136-1,215 | 0 |
| | 6, 9 | 9.07-9.22 | 771-1,086 | ~2 M / 144 k |

Each new text needs Engram rows that are not in memory. They come from the NVMe through the page cache. Node 1
has ~300 MB free (page cache full of experts), so each read needs reclaim. kswapd1 runs on the cores our 48
compute threads use; the first reclaim after load scans ~125 GB of LRU to free 220 MB (the first request runs at
1/3 speed), later ones cost ~10 % (the "tail stalls" of section 2).

### L5 design: Engram rows read with O_DIRECT (Lapilli's way)

- At load (`load_arch_tensors`, POSIX only): if the table is a CPU tensor read from a file, open that shard a
  second time with `O_DIRECT` (via `/proc/self/fd/<fd>`, no path needed) and keep the table's file offset, row
  size (272 B for Q8_0 x 256) and row count. Any failure (no O_DIRECT, not a file, table on a GPU, `--no-mmap`):
  the old path, logged once.
- The graph no longer gathers from the table. Each Engram layer gets an F32 input `engram_rows-<il>`
  [head_dim*n_heads, n_tokens]. `set_input` hashes the ids as today, then fills it:
  - unique rows across both Engram layers (decode: 16 ids/token);
  - a row cache (open addressing, 262,144 rows x 272 B = 68 MiB, CLOCK eviction) holds the raw Q8_0 bytes;
  - misses: one aligned read of the 4 KiB block(s) that cover the row (a row crosses a block edge at most once:
    8 KiB), spread over a pool of 16 reader threads (NVMe latency ~80-100 us; 16 misses per decode token = one
    round, ~0.1-0.2 ms; a 4096-token prefill = ~65 k rows, ~0.5 s at ~150 k IOPS);
  - dequantized with ggml's own Q8_0 `to_float` (the function CPU `get_rows` calls), so the values are
    bit-identical: G-exact.
- The table's mapped pages are never touched, so it never enters the page cache, and decode allocates nothing.
- Kill switch: `LLAMA_ENGRAM_DIRECT=0` keeps the old path. Default on for deepseek41 only. The input-class
  `can_reuse` checks the new tensors exactly as it checked `engram_ids`.
- Gates: (1) G-exact: same text sha as the old path on the probe prompt and the 10 P9 prompts (same server
  flags); (2) KL on the 2k chunk vs the old path = 0; (3) speed: request 1 after load and the 10-prompt run, with
  kswapd/major-fault counters, expect no scan storm and 10.2-10.4 t/s on every request; (4) prefill t/s at 4k
  not below the old path by more than the read time.
- Out of scope here: experts still live in the page cache until L1 moves them to per-node anonymous buffers
  (D3). The layer-0 anomaly is measured after this lands.

### L5 review (independent reviewer, 2026-12-18) and what changed

Baseline facts checked first:
- The baseline runs had `LLAMA_MMAP_RANDOM=1`: the table is left out of the load prefetch, its range is
  `MADV_RANDOM` (no fault readahead), and rows get per-page `WILLNEED`. So the old path was already the best
  page-cache path.
- A/B on the first request after load: when the probe prompt's rows were already in the page cache (from earlier
  runs), request 1 ran at 9.35 and 10.12 t/s, with 0 major faults and 83 k / 0 pages scanned. With uncached rows
  it ran at 3.50-3.98 with 32.7 M pages scanned. The ~44 k minor faults happen in both cases and are harmless. So
  the storm is the Engram reads needing new node-1 pages, not first touch of other buffers.

Findings folded in:
1. The table must never be touched by the loader: in direct mode it is always nominated as a gather table (no
   load prefetch, whatever `LLAMA_MMAP_RANDOM` says), skipped by `GGML_CUDA_REGISTER_HOST` and mlock, and
   `prefetch_rows` is not called for it.
2. Decide after load, not in `load_arch_tensors`: at the end of `load_tensors`, once the gather ranges are
   checked against live mappings (so the table really sits in a CPU_Mapped buffer, `-ot` and `--no-mmap`
   included), and while the loader's file descriptors are still open (the mapping's saved fd is the loader's,
   closed after load). The reader reopens `/proc/self/fd/<fd>` with `O_DIRECT`. If the reader cannot be opened,
   the graph keeps the old `get_rows`, logged once. `--mlock` keeps the old path. `--direct-io` loading (mmap
   off) loads the table into RAM.
3. Reads: alignment from `statx(STATX_DIOALIGN)`, else `st_blksize`, else 4096. Loop on `EINTR` and short reads.
   A row may span two blocks. Any read error (`EIO`, `EINVAL`, ...) copies that row from the mapping instead,
   which gives the same bytes, and is logged once.
4. Threads: the reader (row cache plus reader pool) sits behind one mutex. It is one object per model, and
   `set_input` calls from several contexts take turns. CLOCK eviction happens only under the lock. The DSpark
   drafter is a separate GGUF with no Engram table. The reader threads block in `pread`. They cannot avoid
   node-1 cores when the container is pinned to node 1, but they sleep while the IO is in flight.
5. Load-time self-check, on by default and cheap: 64 rows (first, last, rows that span a block, random ones)
   read with O_DIRECT and compared with `memcmp` against the mapping. A mismatch logs and falls back.
6. Extra gates: an `engram_rows` tensor dump on both paths (equal), and `-np 2` with two requests at once
   (both texts equal to their single-slot runs).

### -np 2 first-round slowdown: not reproduced

With counters (`~/bench165/np2.sh`), `-np 2` at `-ub 512` and `-ub 2048`: round 1 runs at 7.9/5.5 and 8.8/6.0 t/s,
rounds 2-3 at 9.0-9.2/6.5. The 2-2.7 t/s round 1 of the L5 gate came right after the tensor-dump runs had churned the
page cache; it is a cold-page-cache effect, and L1 takes the experts out of the page cache. (Round-1 texts of a
concurrent pair can differ from later rounds: the two requests land in different ubatch mixes. The old path does
the same.)

### L1 design: each expert row-split across the two NUMA nodes

Decision (taken on the user's behalf, standing instruction 2026-12-18): implement L1 as below, switch
`LLAMA_NUMA_SPLIT` (off by default until gated; then the default for deepseek41 when the box has 2 nodes and the
experts are on the CPU).

Exactness: CPU `mul_mat_id` computes each output row whole in one thread
(`ggml_compute_forward_mul_mat_id_one_chunk`, one `vec_dot` over all of K), so which thread computes which row
cannot change any value. G-exact by construction; gated anyway (text shas + logits sums).

Memory (D3 (b)):
- Expert tensors (`ffn_{gate,up,down}_exps`) that land on the CPU get their own buffer type: a thin wrapper of the
  CPU buffer type. A non-default buffer type is never mapped from the file. It is allocated anonymously,
  untouched, with `MADV_NOHUGEPAGE`, because THP is `always` on this host and a 2 MB page would put up to 2 MB of
  each split on the wrong node.
- Before the data load, per expert e of each tensor (rows N, row bytes rb; expert slice = N*rb = 6,266,880 B,
  page-aligned): rows [0, s) are `mbind`-ed to the fast node, rows [s, N) to the slow node (`MPOL_BIND`). The
  first touch during the load places the pages. At most one boundary page per expert sits on the other node.
- The load copies through the mapping as today. Afterwards the copied ranges get `POSIX_FADV_DONTNEED`, so the
  page cache does not keep a second copy. (Filling with O_DIRECT reads is a later load-time optimization; it does
  not change decode.)
- s = round(N * f / 32) * 32, f = BW_fast / (BW_fast + BW_slow). Default from a 0.5 s per-node read probe at load
  (node 1 ~124, node 0 ~39 GB/s here, so f ~0.76). `LLAMA_NUMA_SPLIT_FRAC` overrides it.
- Memory budget here: node 1 ~205 GiB of experts (of 240), node 0 ~64 GiB (of 210).

Compute (ggml-cpu):
- A small registry in ggml-cpu (`ggml_backend_cpu_numa_split_register(data, nbytes, n_rows, s, node_fast,
  node_slow)`, through `ggml_backend_reg_get_proc_address`, like the fork's other CPU extensions) plus a cpu->node
  table read from /sys.
- `mul_mat_id` looks up `src0->data`. For a registered tensor, each expert's rows form two queues, [0, s) and
  [s, N), each with its own atomic chunk counter (32-row chunks in decode). A thread reads its node once per op
  (`getcpu`), drains its own node's queue, then steals from the other queue. Every chunk is taken exactly once
  whatever the thread placement or migration, so correctness does not depend on pinning.
- The work buffer grows by one cache line per expert (two counters instead of one).
- Unregistered tensors: the code path is unchanged.

Threads: the container cpuset spans both nodes. The thread count and pinning (`-t`, `-C`/`--cpu-strict`) are tuned
in the gate (node 0 saturates its 38.7 GB/s with ~8 cores).

MoE cache / doorbell: the buffer stays plain-layout and host, so the cache reads it as before. The doorbell's
extra-buft refusal does not apply (it is the CPU buffer type, not an extra one). Checked again at L3.

Gates: (1) text shas = the L5 build on the probe prompt and the 10 P9 prompts, same flags; (2) logits sums
identical (eval-callback); (3) `numastat -p` shows the expert pages split ~f/(1-f) and the page cache free of
expert shards after load; (4) decode t/s on the 10 prompts, against node-1-only (expected ~10.4 -> 12.5-13.5);
(5) prefill 17k not slower; (6) load time recorded.

### L1 review (independent reviewer, 2026-12-18) and the design as built

Review: the exactness argument holds (one `vec_dot` over all of K per dst element, `_one_chunk` ggml-cpu.c; the src1
quantization splits on whole blocks; a non-extra buffer type reaches the generic `mul_mat_id`). Fixed from the
review:
- Gate baseline = the L5 build with `-nr` (plain `vec_dot`); the default build's repacked GEMV sums in another
  order.
- The buffer-type hook runs after every CPU choice (plain, repack, the host->CPU swap), so `-cmoe` cannot bypass
  it. It also has to accept a host buffer type with no device: the CPU buffer type reports none.
- Own anonymous `mmap` buffer (`ggml/src/ggml-cpu/numa-split-buft.cpp`, `CPU_NUMA`), 4 KiB pages, not
  `ggml_aligned_malloc`.
- No page-cache doubling: the experts' file ranges are never prefetched (`mmap_no_prefetch`). Before placement
  their page cache is dropped (`POSIX_FADV_DONTNEED`). The load reads them with 8 parallel `pread`s straight into
  the placed memory and drops each tensor's page cache right after; the mapping is never touched for them. (The
  first try copied through the mapping after a drop that also set `MADV_RANDOM`: 4 KiB faults with no readahead,
  >9 min. Fixed.)
- Stealing one way only: slow-node threads help with the fast queue. Fast-node threads never take slow rows, unless
  no thread of the op runs off the fast node; per-thread flags in the work buffer decide that, read after the op's
  barrier. Each queue counter sits on its own cache line and starts at 0.
- `mbind` needs CAP_SYS_NICE in docker (measured: EPERM). Placement is by first touch instead: 16 pinned threads
  per node write one byte per page; `numa_balancing` is 0 on this host. The result is read from
  `/proc/self/numa_maps` and logged.
- The split fraction comes from the gate's sweep, not a load-time probe. Config:
  `LLAMA_NUMA_SPLIT=<fast_node>,<frac>`; off by default.

Gate so far (eval-callback, `-cmoe -t 64 -nr`, cpuset 0-95, `LLAMA_NUMA_SPLIT=1,0.76`):
- `engram_kv-1` / `-14` / logits sums 2122.302246 / -6161.954590 / -36254.292969 = the L5 baseline exactly.
- Resident: node 1 205.20 GiB, node 0 63.75 GiB (planned 205.32 / 63.63); placement 18.9 s, load 233 s.

### P7 design: DSpark for V4.1 (2026-12-19)

The fork has DSpark for V4 (`--spec-type draft-dspark`, `models/dflash.cpp` with a DSV4 backbone, the Markov and
confidence heads, the server's RS-type rollback used by GLM/Qwen). V4.1 needs four deltas, all ported from stock
6ffc54b77:

1. **Rollback planes** (`llama-kv-cache-dsv4.*`). The fork's dsv4 cache refuses a partial `seq_rm`, so the server
   restores a checkpoint and re-decodes the accepted tokens: one extra ~65 ms step per rejection, more than the draft
   wins. Stock keeps `n_rs_seq` snapshot planes of each compressor state (kv, score):
   - state tensors become [n_embd_state, state_size, n_stream*(1 + n_rs_seq)]; plane 0 = current, plane d = the
     state d tokens before the end of the last ubatch;
   - plan: `state_restore_*` (plane rs_idx[seq] -> plane 0, identity when nothing is pending) and
     `state_snapshot_*` (rows of [all planes | ubatch scratch] -> planes 1..n_rs_seq), fixed width;
   - cache: `rs_idx` (pending rollback, single use) and `rs_max` (largest valid one); `seq_rm(p0 <= pos_max)`
     accepts a rollback of 1..rs_max, removes the raw cells and sets rs_idx; a ubatch consumes it
     (`update_rs_for_ubatches`, called by `apply()` / the context ctor exactly where stock does);
   - `split_equal(..., n_keep_tail = n_rs_seq + 1)`, state write from plane rs_idx, state read / clear reset both.
   `llm_arch_supports_rs_rollback` gains DEEPSEEK41 only. For V4 n_rs_seq stays 0: no planes, no new inputs, the same
   graph (gate: the V4 synthetic logits hash).
2. **Target graph** (`deepseek41.cpp`): restore before the state is read, snapshot after the ubatch's state exists
   (stock lines 637-676); prune keep_window = n_swa + n_rs_seq; the DSpark feature capture: mean over the 4 HC copies of
   each target layer's input AFTER Engram, padded back to n_tokens when the prune cut rows, zeros for a fully pruned
   slice.
3. **Drafter graph** (`dflash.cpp`, `hyper_connection.single_pass`): no hc_head; n_swa + 1; lagged pre-mix (stage 0
   takes copy 0, the FFN takes the attention's pre, the next attention the previous FFN's pre, the head the last FFN's);
   the query has the q_a norm but no per-head norm; plain rope (no YaRN); all block queries share the anchor's mask row;
   the confidence head takes the un-normed collapsed state.
4. log1p softplus for the drafter's router when the target is V4.1 (as the target itself, D2).

Expected gain, stated plainly: stock on this box +10-12 % with n-max 1 (10.1-10.8 -> 11.8-11.9 t/s; the 13.1 figure
also had an expert layer on the GPU).

Gates: (1) V4 and V4.1 synthetic logits hashes unchanged with n_rs_seq = 0; (2) rollback test on the synthetic V4.1:
decode k tokens, seq_rm d of them, decode others = the same logits as never having decoded them, bit for bit, for every
d <= n_rs_seq and both block phases; (3) real model: greedy text spec-on = spec-off on the probe and 10 P9 prompts (a
2-token batch may round differently: if a text differs, the first diverging token's logits margin is checked);
(4) acceptance at n-max 1 ~0.67 (stock's); (5) decode t/s on the 10 prompts for n-max 1, 2, 3.

P7 review (independent reviewer, 2026-12-19) - all folded in:
- B1 the drafter is arch DFLASH, so the clamp-gate-before-SiLU rule (5 sites) misses it: one helper, keyed on the
  drafter's `single_pass` (V4 drafts stay as they are; they have the same bug, noted separately).
- B2 loader: new key `hyper_connection.single_pass`, hc_head_* only without it, `n_swa += 1` before the cache exists.
- M3 `block_uniform` flag carried through `set_input_kq_mask` (default off).
- M4 `update_rs_for_ubatches` is called once, in the batch ctor after the plans are built. If the compute fails, the
  snapshots were never written: rs_max of those sequences goes to 0 so `seq_rm` refuses (stock has that hole).
- M5 the fork tries `split_simple` first with one stream: skipped when n_rs_seq > 0.
- M6 layer-input rows need their own batch permutation for np > 1 (stock `embd_batch_idxs`), plus the
  row_floats == n_embd assert.
- M7 the spec tree (`LLAMA_SPEC_TREE`) is refused for this arch (ranged seq_cp).
- M8 order inside a ubatch: restore -> compress -> snapshot -> persist. A snapshot row that no batch token replaces
  comes from plane 0 as it was BEFORE the persist.
- M9 gates: compare the live compressor-state rows (bytes), not only logits, against a one-token-at-a-time run; plus a
  bit-exact run with the same batch shape and other rejected tokens; d = 1..k, both parities, repeated rollbacks,
  save/load with a rollback pending, np 2.
- m10-14: get_kv/get_score = plane 0; lid plans with lid's own state size; reserve sizes; clear all planes; seq_cp
  copies plane rs_idx[src]; keep_window at all three prune sites and zero features for a fully pruned slice; rope
  without YaRN at three places; log1p keyed on the drafter's own single_pass; `sample_from_anchor = false` refused.

## 10. Sources

`research/165/`: A-port-inventory, B-lapilli-basalt, C-other-engines (Strata's deleted dsv41 engine, leloch expert
cache, FreeToken, 1Cat, ninfer), D-stock-profile, S1-hardware, impl-review. Stock probe logs on 10.5.6.2:
`~/bench165/`.

## 11. Review (2026-12-18, independent reviewer; `research/165/impl-review.md`)

2 BLOCKER, 13 MAJOR, 11 MINOR. I checked these in code:
- the doorbell partial join (llama-moe-doorbell.h:7-10);
- the cache `max_batch = 8` (llama-moe-cache.h:39);
- MAP_POPULATE (llama-mmap.cpp:532);
- the embd-token site (llama-kv-cache.cpp:1258-1264);
- `no_extra_bufts` at common/arg.cpp:3337.
B1 (decode is a layer chain) and B2 (whole experts per node gain little) follow from the dependency and the
bandwidth numbers.

Folded in:
- B1: section 3 model and verdict;
- B2: L1 becomes a row split;
- M1, M10: doorbell and prompt prune move to G-ref;
- M2, M3: KL at ubatch <= 8, G-base, a floor sized to the lane share;
- M4: frozen-cache mode + the D1 question;
- M5: P10 VRAM budget;
- M6: P9 1214 profile, fill budget, `pcie_gbps` 6.7;
- M7: pinned dropped from L6;
- M8: gather table in P1;
- M9: the embd-token site;
- M11: D0;
- M12: softplus before P3;
- M13: D3 facts;
- minors: L0 as a check, units, sites 13/15/19 + rope fallthrough, `n_kv_max` prefill-only, L5 first + Engram
  O_DIRECT, DIMM precondition, Lapilli's P2P caveat.
