# #165 — DeepSeek-V4.1-Flash-1214 on ONE V100: plan

Status: REVIEWED DRAFT 2026-12-17 ~20:10 (draft 19:40, independent review 19:50-20:00, fixes folded in; the
review's findings and what changed are in section 10). Nothing built. Decisions the user must make = section 9.

## 1. Goal and contract

- Goal (user, 2026-12-17): "serve DeepSeek V4.1 Flash 1214 better than any other" on ONE V100 of 10.5.6.2.
  Lapilli ("basalt" engine) is the teacher: it serves the 1017 checkpoint on the same box.
- "Better" is measured: same box, same card, same model file, the fork beats Lapilli and mainline llama.cpp on
  decode t/s (short answers AND after long prompts) and prefill t/s (short AND long prompts), quality no worse
  (KL vs a reference + read texts). Every number names its engine, file, GPU count and context.
- No-regression contract (as #164): GLM-5.3-Flash, Qwen3.8-Flash-Next and V4-Flash (0731) keep their gates.
  deepseek41 work must not change the fork's `deepseek4` math (see 8.3).
- Exact math by default. Lossy speedups only as opt-in switches with a KL number.

## 2. Facts (verified 2026-12-17; UNVERIFIED marked)

Hardware, 10.5.6.2:
- 3x V100-SXM2 32 GB at PCIe Gen3 x8 (width 8 of 16; ~7.9 GB/s theoretical, real copy rate UNVERIFIED), NVLinked
  to each other, **all three attached to NUMA node 0**.
- 2x EPYC 7402 (48 cores / 96 threads). NUMA node 0 = 220 GiB, node 1 = 252 GiB (uneven: DIMM population likely
  differs; per-node bandwidth UNVERIFIED). 472 GiB total.
- Disk: /home 142 GB free of 888 GB. In use there: the 1017 Lapilli pack (258 GB), a duplicate 8 GB drafter.
- 2026-12-17: rebooted, launcher on image l7p1, no model loaded, GPUs idle.

The 1214 file being downloaded (unsloth UD-Q4_K_XL, coordinator `/mnt/models-b/DeepSeekV4.1-Flash-1214/`):
- arch `deepseek41`, 748B-A16B, 40 layers, hidden 5120, 384 routed experts top-6 + 1 shared, expert FFN 2304,
  4 hyper-connection streams, SWA 128, indexer top-512 with a candidate stage (layer 20, 2048 blocks of 8),
  KV shared from source layers 2/8/14/20, Engram on layers 1 and 14 (4-gram, 8 heads/n-gram, token_map to 99,092
  classes), `compress_ratios` has 43 entries (40 + 3 drafter), rms eps 1e-20 (Lapilli's default too).
  Chat template: 19 kB Jinja with thinking modes and DSML tool calls. Vision: separate mmproj (1 GB);
  `exp_probs_b_vl` routing bias used only for image tokens.
- Sizes: routed experts 268.9 GiB, **all MXFP4**; Engram table 194.6 GiB **Q8_0**; the rest 8.5 GiB.
  Total 472.0 GiB (506.9 GB). One expert = 18.8 MB; one decoded token reads ~4.5 GB of experts.
- Other unsloth 1214 files (README sizes, match our headers): whole quants UD-IQ1_S 233, UD-IQ1_M 250,
  UD-IQ2_XXS 300.5, UD-Q2_K_XL 334.8, UD-IQ3_XXS 394.7, UD-Q4_K_XL 506.9 GB. Engram tables BF16 393 / MXFP8 203 /
  Q8_0 209 / Q6_K 161 / Q5_K 135 / IQ4_NL 111 GB (mainline refuses MXFP8).

Our fork (master 966de1022):
- Merge base with mainline = 9b2a08881 (2026-07-30); **mainline is 3,254 commits ahead**.
- Knows only `deepseek4` (src/llama-arch.cpp:82) + `dflash` (:138). No deepseek41, no Engram, cannot load 1214.
- Has: an older `llama-kv-cache-dsv4`, dsv4 hyper-connection ops, the qwen4exp PLE n-gram gather (Engram's
  family), MoE cache + doorbell + pinning + profiles + prefill ring, MXFP4 MMVQ/MMQ on CUDA (dp4a path on sm_70).
- **On AVX2 CPUs, MXFP4 weights are repacked** (`ggml/src/ggml-cpu/repack.cpp:4695-4699`) -> they stop being plain
  host tensors -> the MoE cache skips them and the doorbell turns off. Never seen before: no earlier vehicle was MXFP4.

Mainline (upstream/master 80ca635e1, fetched 2026-12-17):
- deepseek41 since 2026-10-25 (#31086, 39 files +2,798) + #31137 fixes, #31185 `--ple`/`--shard` external Engram
  table, #32016 DSpark/DFlash refactor (`dspark.cpp`), #33578 prompt prune past the last KV-source layer (exact),
  CUDA top-k MoE fusion #32943, `MUL_MAT_ID` for its own MoE cache #34173, its own `--moe-cache-mib`.
- Also changes softplus to `log1pf(expf(x))` in CUDA/CPU (the fork has `logf(1+expf(x))`): affects V4-0731 routing.

Lapilli on this box (its source + the user's engine logs on 10.5.6.2):
- **Cannot load the 1214 UD-Q4_K_XL file**: it refuses MXFP4 as expert gate/up
  (`src/models/deepseek41/expert_support_test.cpp`) and reads only IQ4_NL / Q5_K / Q6_K / MXFP4 / MXFP8 Engram
  tables (`tools/convert/arch/deepseek41.py:16-22`), not Q8_0. It runs the 2-bit-class files: UD-IQ1_S, UD-IQ1_M,
  UD-IQ2_XXS, UD-Q2_K_XL.
- 1017 GSQ-RCO IQ2_XXS pack (258 GB), ONE V100, no drafter: decode 23-30 t/s on short contexts (26.8 on a 12k
  answer) but **10.6-22 t/s after 15-51k-token prompts**; prefill ~90-95 t/s at 1.8k, ~120 at 5k, 240 at 17k,
  ~250-280 at 28-47k. With DSpark: 28.7-30.9 t/s on 3 short prompts (no clear gain). The 47.8 t/s numbers are 2 GPUs.
  Experts per layer in VRAM: 71-74 (66 with the drafter); lookups ~80 % VRAM / ~5 % PCIe / ~13-15 % CPU.
- Its methods (exact by default): hot-expert VRAM cache with use-count ranking + promotion; all experts in pinned
  RAM, one blob each; misses split CPU (47 AVX2 threads) vs PCIe with an adaptive share; flag-word joins; CUDA
  graphs; prefill streams experts per layer with read-ahead; Engram table on SSD with O_DIRECT row reads and a row
  cache (~131 GiB RAM total for its 241 GiB pack); DSpark with 32 of 128 experts per stage on the GPU (2.4 GiB).
- It has no NUMA code. Decode-time next-layer prefetch: UNVERIFIED.
- Its precision table on 1017: GSQ-RCO IQ2_XXS (the user's pack) KLD 0.43 / top-1 80 %; UD-IQ2_XXS 0.24 / 85 %;
  UD-Q2_K_XL 0.15 / 88 % (vs BF16).

## 3. The file question (decide first)

Two separate reasons to choose the file:
- Fit: Q4_K_XL (472 GiB) does not fit 472 GiB RAM, nor 142 GB of disk.
- Comparison: Lapilli cannot load Q4_K_XL at all. A same-file race with Lapilli needs a 2-bit-class file.

Options (disk = GB on 10.5.6.2; RAM = GiB if all experts live in RAM):
- F-A UD-Q2_K_XL whole (335 GB; RAM ~312 GiB, less if the Engram table stays on disk). Best quality Lapilli can
  load. **Same-file race with Lapilli possible.** Recommended as the main target.
- F-B UD-IQ2_XXS whole (300 GB). Same race possible, lower quality.
- F-C Q4_K_XL experts (MXFP4) + a swapped Engram table: IQ4_NL (409 GB disk, ~381 GiB RAM) or Q6_K (459 GB,
  ~428 GiB). Higher quality; only mainline as a rival; ~2x expert bytes per token -> slower.
- Disk room for any of these needs: deleting models on 10.5.6.2 (user's pick), another disk, or NFS from the
  coordinator over the 10 GbE. A Lapilli conversion needs the source GGUF AND the pack on disk at the same time.
- The download running now (Q4_K_XL) is useful only for F-C (its experts) and as a quality reference.

## 4. Route to a working model

- Route P (recommended): port mainline's deepseek41 into the fork, in a worktree, starting with an inventory
  (trial cherry-pick, as #164 S2 did). What it pulls in (review finding 4):
  - model file 1,247 lines + ~250 lines of models.h; it builds on mainline's refactored deepseek4 graph helpers
    (`build_hc_mixes`, `build_hc_mean`, `build_raw_attention`, `comp_plan`) - keep them in the new file, do not
    rewrite the fork's `deepseek4.cpp`;
  - `llama-kv-cache-dsv4` (+748/-191 vs the fork, ~20 upstream commits), `build_attn_mha` with `n_kv_max`;
  - `ggml_rope_set_offset` (with a CUDA rope change that must stay Kepler-safe), `llama_prefetch_rows`;
  - the `--ple`/`--shard` loader; new hparams/keys/tensors (`dsv41_*`, source-layer and candidate keys, Engram
    keys/tensors, `exp_probs_b_vl`); chat template + thinking + DSML tool-call parsing (+ tests);
  - `dspark.cpp` (1,058) + `common/speculative.cpp` (+~800, a known merge hotspot) if DSpark is in scope;
  - mtmd vision (~200) if vision is in scope.
  Estimate **~5-7k lines**, bigger than #164. The inventory step gives the real number before code.
- Route M: full upstream merge, **3,254 commits** (the #164 trial at 1,359 commits hit 74 files / ~470 hunks).
- Route L: run and tune Lapilli itself (only on 2-bit-class files; outside the fork).

## 5. Speed levers (after the port works, each gated on its own)

- L0 Make the fork's MoE machinery see MXFP4 experts: `--no-repack` (or skip the AVX2 MXFP4 repack for cached
  experts) - otherwise cache and doorbell are silently off. Gate: the load log shows both ON. (Only for F-C;
  F-A/F-B experts are K/IQ quants - check their repack rules too.)
- L1 Expert cache sized per file: F-A/F-B experts are ~8-9 MB (Lapilli holds 71-74 per layer = ~19 %);
  F-C 18.8 MB (~800-1,000 total = 5-7 %). Needs a 1214 routing profile and tuned heat rules for 384 experts.
- L2 CPU side for misses: the doorbell executor on 48 cores; measure the CPU expert throughput per quant (MXFP4
  on AVX2 may be compute-bound); NUMA: GPUs are on node 0 but node 0 cannot hold all experts -> hot and
  PCIe-candidate experts on node 0, CPU-computed experts split across nodes with threads bound to their node.
  Lapilli has no NUMA code: this is a lever it lacks.
- L3 PCIe side: pinned experts (`GGML_CUDA_REGISTER_HOST=1` forced; auto is off above RAM/2), fill budget for a
  Gen3 x8 link (`LLAMA_MOE_CACHE_PCIE_GBPS` measured, not the default 11).
- L4 Prefill: the prefill stream ring (#154); mainline's prompt prune (#33578) comes with the port, not a lever.
  Target Lapilli's weak spot: short-prompt prefill (90-120 t/s at 2-5k).
- L5 Long-context decode: Lapilli falls to 10-22 t/s after 15-51k prompts; `n_kv_max` attention + KV layout.
- L6 GPU floor: CUDA graphs, dsv4 op fusions, MXFP4 / IQ GEMV speed on sm_70; check mainline fix #32159
  (one-column MUL_MAT_ID writing past expert rows) is in the fork first.
- L7 DSpark for 1214 (dflash arch, 128 MXFP4 experts x 3 stages): place it like Lapilli (32 of 128 experts per
  stage on GPU, ~2.4 GiB), not the whole 8 GB; interacts with the prompt prune (mainline's "SWA bounded replay").
- L8 Opt-in lossy: routing prior toward GPU-held experts. Only with a KL number.

## 6. Gates

- G-load: loads; the load log shows cache/doorbell state; chat text coherent (read it); stops correctly;
  thinking on/off and a DSML tool call parse; Engram table rows read correctly.
- G-ref: same file, fork vs mainline at the ported commit. KL vs mainline logits at noise level (quality-battery
  protocol). Greedy text identity is a bonus, not the gate (softplus form may differ, 8.3).
- G-speed: decode on 4 prompts (short, 4k answer, 12k answer, code) AND decode after 16k / 32k / 48k prompts;
  prefill at 1-2k, 4k, 16k, 32k. Same harness against Lapilli (same file) and mainline in its best shape
  (`--moe-cache-mib`, `-ncmoe`/`-ot`, threads). Read every text.
- G-noregress: GLM-5.3-Flash, Flash-Next, V4-0731 identity + speed on their saved shapes (#164 R-ladder).
- Kepler: K80 build + battery when the card is back on the coordinator's bus.

## 7. Steps

- S0 Tell the user now: the running download is Q4_K_XL, which Lapilli cannot load and which does not fit.
- S1 Measure and confirm (no model needed, user's go for the box): per-NUMA-node RAM bandwidth (STREAM-type),
  real host->V100 copy rate (pinned, per node), CPU expert throughput per quant (MXFP4, Q2_K, IQ2_XXS) on AVX2.
- S2 Decisions D1-D7 (section 9).
- S3 Get the chosen file(s) onto 10.5.6.2.
- S4 Baselines on one V100 (GPU + RAM window): mainline (80ca635e1, best shape) and Lapilli on the chosen file;
  Lapilli 1017 re-measured with the same harness.
- S5 Route P inventory (trial cherry-pick, list every arch-gated site, size), then the port in worktree
  `llama.cpp-work/165`; GPU-free gates first (CPU build, arch test, loader, chat tests).
- S6 G-load + G-ref on 10.5.6.2.
- S7 Levers L0-L6 one at a time, each gated; L7/L8 last.
- S8 Image, G-noregress, roll = the user.
- Each step logs to TASKS #165 and section 11.

## 8. Risks

- 8.1 Arch gates: `LLM_ARCH_DEEPSEEK4` is tested in ~15 places (llama-graph.cpp 1673/2116/2225/2300 for the
  clamp-before-SiLU order, llama-moe-doorbell.cpp:124, llama-model.cpp, llama-context.cpp:2932,
  llama-kv-cache.cpp:367, ...). Each needs a deepseek41 decision; a missed clamp site computes experts WRONG
  silently (#154 HIGH class). Mainline also gates the DSpark drafter (`DFLASH && dsv4_hc_mult > 0`).
- 8.2 MXFP4 repack turns cache/doorbell off (L0).
- 8.3 Softplus form: porting mainline's `log1pf` changes V4-0731 routing bits (identity gate fails); not porting it
  makes deepseek41 differ slightly from mainline. Default: do not touch the shared op; KL-based G-ref.
- 8.4 Port drift: mainline's deepseek41 sits on later refactors (graph helpers, kv cache, attention signature).
- 8.5 RAM: any 1214 serve takes 300-430 GiB of 472 -> it cannot run beside the GLM serve or Strata. Forced
  pinning of F-C experts takes 269 GiB (57 % of RAM).
- 8.6 NUMA: GPUs on node 0 (220 GiB) -> PCIe copies from node-1 memory cross the socket link.
- 8.7 fp16 epsilon: fused norms that keep eps in fp16 turn 1e-20 into 0 (check L7-style fusions).
- 8.8 Lapilli comparisons on different files are not fair; every number names its file.

## 9. Decisions for the user

- D1 Route: P (port, recommended) / M (full merge, 3,254 commits) / L (Lapilli itself).
- D2 File: F-A UD-Q2_K_XL (recommended: best quality Lapilli can load, fair race) / F-B UD-IQ2_XXS / F-C Q4_K_XL
  experts + IQ4_NL or Q6_K Engram table (quality option, mainline is the only rival). Several are possible.
- D3 Disk room on 10.5.6.2: delete models (which), another disk, or NFS from the coordinator.
- D4 The running Q4_K_XL download: keep (F-C / quality reference) or stop.
- D5 GPU + RAM window on 10.5.6.2 (a 1214 serve cannot share RAM with GLM/Strata).
- D6 DSpark in scope from the start, or after L0-L6.
- D7 Vision (mmproj) in scope, or text only.

## 10. Review (2026-12-17 ~19:50-20:00, independent reviewer; checked by me where marked)

25 findings: 2 blockers, 13 major, 10 minor. All folded into sections 2-9 above. The main ones:
- B1 Lapilli cannot load 1214 Q4_K_XL (MXFP4 gate/up refused, Q8_0 Engram refused) - CHECKED in its source.
  -> section 3 rebuilt around file choice; F-A recommended for a fair race.
- B2 Ask the file/disk questions only after telling the user about B1 and the fit -> S0 added.
- M merge base is 9b2a08881, 3,254 commits, not 1,895 (that was from aa94f2086) - CHECKED.
- M Route P is ~5-7k lines with the listed dependencies, not 3-4k -> section 4; inventory step added.
- M clamp-order arch test exists at ~15 sites, not one -> 8.1 checklist.
- M softplus form change in mainline breaks V4-0731 identity if ported -> 8.3, G-ref is KL-based.
- M AVX2 MXFP4 repack silently disables the cache and doorbell - CHECKED (`repack.cpp:4695-4699`) -> L0.
- M NUMA: nodes are 220/252 GiB and all GPUs are on node 0 - CHECKED (numa_node = 0 x3) -> L2, 8.6.
- M CPU ceiling 120-150 GB/s was a guess -> removed; S1 measures it.
- M Lapilli numbers fall to 10-22 t/s decode after long prompts and 90-120 t/s prefill on short prompts; some
  headline numbers were 2 GPUs -> section 2 corrected, G-speed covers its weak spots.
- M prompt prune (#33578) is part of the port, not a lever -> L4.
- M mainline baseline must be its best shape (it has its own MoE cache) -> G-speed, S4.
- M RAM can't be shared with the GLM serve -> 8.5, D5. M DSpark placement and arch -> L7.
- M chat/thinking/DSML parsing missing -> route P list, G-load. Vision -> D7.
- Minor: Engram on SSD precedent (Lapilli), disk math in GB, 1e-20 eps reframed (fp16 fused norms), 43-entry
  compress_ratios, prefill prefetch exists in Lapilli, unverified PCIe rate, Lapilli expert counts per run,
  mainline fix #32159, MXFP4 on sm_70 is the dp4a path.

## 12. S4a - stock engine first (user, 2026-12-18)

The user's call: before any route work, measure how fast the STOCK engine runs 1214 on ONE V100.
- Engine: X99 image `llamacpp:v100-server` (from `~/server/services/llama.cpp`, branch glm-next-merged, HEAD
  6ffc54b77, build 11149). It has deepseek41, dspark, mtmd deepseek41, `--ple/--shard`, `--moe-cache-mib`,
  `--moe-cache-cpu-share`, `--lazy-mode`, `--numa`, `-nr/--no-repack`, `-ncmoe`.
- File: the user's UD-Q4_K_XL (local NVMe copy, `~/server/models/DeepSeekV4.1-Flash-1214/`), mmproj-F16, DSpark Q8_0.
- RAM fact: 472 GiB file on 472 GiB RAM -> the Engram table (195 GiB) must stay on disk: `--lazy-mode on` (rows read
  on demand) or mmap page cache. Experts (269 GiB) live in RAM.
- NUMA fact (S1): node 1 RAM 122 GB/s, node 0 37 GB/s (hardware fault suspected); GPU H2D the same from both.

Harness: one fixed prompt set, run 3x per leg, report decode t/s and prefill t/s, and read the text every leg:
- short chat (~200 tokens in, 512 out), 2k-token and 5k-token prompts, a 30k-token prompt + 512 out;
- one image prompt (vision) once the text legs settle.

Knob ladder, one change at a time from a base of `-ngl 99 -cmoe -fa on -c 65536 -np 1 --jinja`:
- K1 expert cache: `--moe-cache-mib` 0 / max that leaves >= 2.5 GB VRAM free; then `--moe-cache-cpu-share`.
- K2 placement instead: `-ncmoe N` (some layers' experts fully on GPU) vs the cache.
- K3 threads + NUMA: `-t` 24 on node 1 (`--cpuset-cpus`/`--cpuset-mems`), 47 on both, `--numa distribute/isolate`.
- K4 repack on/off (`-nr`), K5 `-ub/-b` 512/2048/4096 for prefill, K6 KV type f16 vs q8_0.
- K7 Engram: `--lazy-mode on` vs `auto` vs mmap page cache.
- K8 DSpark: `--spec-type draft-dspark` with `-md` the 1214 Q8_0 drafter, draft max 2-8, drafter experts on CPU vs GPU.
- Then the best shape on 2 V100s (user: 1 card first, then 2).
Gate per leg: text reads right (no loops, answers the question); speed numbers name file + image + flags.
Self-review (2026-12-18): risk that K1-K3 interact -> after the ladder, re-run the best 2-3 combos together;
mmap from NVMe makes the first runs slow (page-in) -> one warm-up run is discarded per load.

## 11. Log

- 2026-12-17 ~19:40 - draft from two studies + direct checks.
- 2026-12-17 ~20:10 - review folded in (section 10).
- 2026-12-18 ~11:00-12:30 S4a stock-engine probes (image llamacpp:v100-server, UD-Q4_K_XL, GPU 0, -fa on -c 72000
  -np 1, greedy 390-token B-tree answer x3, decode t/s; text sha identical unless noted):
  - defaults -cmoe (48 thr both nodes) 7.1-7.3; -t 24 node1 7.6-8.1; -t 48 node1+HT 8.7-8.8; -t 24 node0 5.6-5.8;
    -t 96 7.9-8.1; -nr 7.2-7.3; ncmoe38 7.6-7.8; --moe-cache-mib 15000 (cpu-share 0 default) 3.8-4.0, DIFFERENT text.
  - Page placement: the rsync copy had left the file in page cache spread over both nodes. Evicted with
    posix_fadvise(DONTNEED) (no root), then `numactl --preferred=1 cat` the expert shards (2-7,9; 169 s) -> node 1
    holds ~250 GiB of experts, ~30 GiB spill to node 0, the Engram shard faults in lazily (node 0).
  - numa1 -t 48 10.1-10.8; numa1 -t 24 9.0-9.4; numa1 ncmoe38 11.9-12.5; numa1 -tb 48 10.5-11.2;
    cache 15000 cpu-share 1.0 11.7-12.0 (coherent, differs from CPU text, deterministic); cpu-share 0.9
    11.8-12.4 but text changes run to run (REJECT).
  - DSpark (1214 Q8_0, draft-dspark): n-max 3 (default) 9.3-9.6 (accept 0.39); n-max 2 11.0-11.1; n-max 1
    11.8-11.9 (accept 0.67, same text as no-spec); +ncmoe 39 **13.0-13.1 (best, same text)**; +cache 8000
    cpu-share 1 11.9-12.3 nondeterministic text (REJECT).
  - Full Lapilli bench_serve run on the best setting started (~/bench165/best1-ds1-ncmoe39).
- 2026-12-18 ~13:00 user: stop the full bench (stopped during its warm-up, no results), go to 2 GPUs with P2P.
  2-GPU probes (GPUs 0+1 NVLinked NV2, -sm layer unless noted, DSpark n-max 1, experts in node-1 memory, -t 48 node 1):
  - `-ncmoe 36` OOMs on CUDA1 (the GPU expert layers are the last ones -> all on GPU 1). Fix: place by hand,
    `-ot blk\.3[67]\.ffn_.*_exps=CUDA0 -ot blk\.3[89]\.ffn_.*_exps=CUDA1 -cmoe`: **15.7-15.9 t/s** (VRAM 28.2 + 22.5 GB);
    text coherent, differs from the 1-GPU text (sha 64449bc4 vs 50d78067), same across runs and P2P on/off.
  - + layer 35 on CUDA1 (5 GPU expert layers): 15.0-16.1. GGML_CUDA_P2P off: 14.5-15.7 (P2P ~ no effect in layer split:
    one activation vector crosses per token).
  - `-sm tensor` (experimental, all experts CPU): 8.9-9.8, worse; backend sampling falls back to CPU.
- 2026-12-18 ~13:40 fair `-sm tensor` test (user asked): GPUs 0+1, DSpark n1, node-1 experts, -t 48, GPU expert layers via -ncmoe
  (in tensor mode each GPU layer's experts are split over both cards). NCCL 2.25.1 in the image, rings 0<->1
  "via P2P/direct pointer" (NVLink).
  - ncmoe 36 NCCL 12.7-14.4; same with GGML_CUDA_ALLREDUCE=internal 10.5-12.8; ncmoe 35 NCCL 11.2-13.8;
    ncmoe 34 NCCL 12.8-14.8 (31.6 GB each, full). All below layer split's 15.7-15.9. Text coherent, steady per setting.
  - Verdict: layer split + hand-placed GPU expert layers stays the best stock 2-GPU shape.

- 2026-12-18 ~22:00 #165 P3 GATE (CPU, 10.5.6.2, UD-Q4_K_XL, -fa on -nr --no-op-offload, 2048-token chunk of
  README+build.md, so the indexer's top-512 really selects among ~1024 CSA rows):
  | pair | mean KLD | max KLD | same top-1 | PPL (first named) |
  |---|---|---|---|---|
  | stock CPU build (same source 6ffc54b77, AVX2) vs stock image (CUDA build, -ngl 0) | 0.0032 | 0.170 | 98.2 % | 2.3157 vs 2.3036 |
  | ours vs stock image | 0.0034 | 0.099 | 98.0 % | 2.2997 |
  | ours vs stock CPU build | 0.0039 | 0.220 | 97.7 % | |
  | ours vs stock image, LLAMA_DSV41_SPARSE=0 both | 0.0033 | 0.110 | 98.4 % | |
  Two builds of the SAME stock source differ as much as ours does: the end-to-end KL is the cross-build floor.
  Tensor dump (llama-eval-callback, both CPU builds, same AVX2 flags, 14-token prompt): every tensor equal (sums to
  1e-6) through embeddings, hc mixes, norms, q/kv and the partial rope; the FIRST difference is the flash-attention
  output attn_raw-0 at 7e-6 relative, grown by the Q8_0-activation matmuls. Cause: the fork's CPU FA accumulates
  V*softmax in FP16 when V is F16 (older kernel); stock accumulates in F32. Fork-wide and CPU-only; serving runs FA
  on the V100 (CUDA), compared directly at P4. Possible later fork-wide fix (port the F32 accumulator; changes CPU
  numerics of every model): user's call. Greedy smoke "The capital of France is" -> " Paris." VERDICT: P3 PASS
  (structure exact; residual = CPU FA accumulator). Not yet exercised: candidate-block selection (> ~32k tokens).

- 2026-12-18 late #165 P4 GATE (1 V100, 10.5.6.2; dev bins in llamacpp-local-v100:latest, LLAMA_MMAP_RANDOM=1):
  - G-base KL, same 2048-token chunk, -ngl 99 --cpu-moe -fa on --no-op-offload:
    | pair | mean KLD | max KLD | same top-1 |
    |---|---|---|---|
    | ours vs stock image | 0.0034 | 0.284 | 98.3 % |
    | stock -ub 256 vs stock -ub 512 | 0.0035 | 0.156 | 97.9 % |
    | stock -ncmoe 38 vs stock --cpu-moe | 0.000001 | 0.0003 | 99.9 % |
    Stock is deterministic with itself, but any rounding change (even the micro-batch size) moves this model by
    ~0.0035 (the indexer's top-k turns tiny differences into different selected rows). Ours sits at that level;
    P3's tensor dump shows the graph itself is exact.
  - Synthetic (test-llama-archs, upstream fixtures): deepseek41 CPU vs V100 NMSE 1.6e-12, meta split over 2
    V100s 1.7e-12; deepseek4 CPU vs V100 9.9e-13.
  - No-regression: synthetic deepseek4 (V4-0731 code path) and qwen4exp (Flash-Next) GGUFs give BIT-IDENTICAL
    logits under master 966de1022 and branch 165 (FNV over all logits, prefill + decode steps). glm5-next's
    synthetic file does not reload under either build (saver/fixture gap, pre-existing); it touches no changed code.
    The real V4-Flash (145 GiB) is only on the coordinator's USB-2 disk and does not fit 10.5.6.2's free 124 GB.
  - G-text, /completion with the stock-rendered prompt (our jinja engine lacks `dict`: chat template = P6),
    greedy 400 tokens, -cmoe: stock 7.76-7.90 t/s (364 tokens, 13.5 GB VRAM), ours 7.54-7.61 t/s (352 tokens,
    11.3 GB VRAM); each deterministic over 3 runs; texts diverge at char 329, both correct and well written (read).
  VERDICT: P4 PASS. Open: candidate-block selection on the real model (> ~32k tokens), P6 chat template.

- 2026-12-18 late #165 P5 GATE (prompt prune, upstream efa8709c5; LLAMA_DSV41_PRUNE=0 disables), 1 V100,
  -ngl 99 --cpu-moe, perplexity (outputs only for the scored second half, so prune engages):
  | chunk | pass time off -> on | KLD on vs off (mean / max) | same top-1 |
  |---|---|---|---|
  | 2048 (ub 512) | 57.7 s -> 47.1 s | 0.00078 / 0.089 | 99.41 % |
  | 8192 (ub 1024) | 234.4 s -> 181.7 s | 0.00078 / 0.282 | 99.73 % |
  Below the 0.0035 rounding floor (P4). Serving (one output per prompt) prunes more than perplexity does.
  VERDICT: P5 PASS.

- 2026-12-18 late #165 P9 (routing profile, R5 answered). Branch 165 server, 1 V100, -ngl 99 --cpu-moe, 10 varied
  prompts x 300 greedy tokens (research/165/p9-routing-profile-1214.txt, the fork's moe-cache profile format):
  | run | VRAM | decode t/s over the 10 prompts |
  |---|---|---|
  | --cpu-moe | 11.1 GB | 6.99-7.51 |
  | --cpu-moe --moe-cache 15000 (LRU) | 26.3 GB | 7.40-7.99 (+6 %) |
  Ideal STATIC hit rate from the profile (18.8 MB per expert): global top-800 (15 GB) 31 %, top-1000 (19 GB) 35 %,
  top-2000 (38 GB, two V100s) 51 %; per-layer top-32 (24 GB) 40 %; 8 % of experts never used. Routing is flat:
  even a perfect cache on one V100 leaves ~65 % of expert bytes to the CPU. Consequence for the levers: L1 (NUMA
  row split), L3/L5 (overlap, tail stalls) and CPU kernels decide 1-V100 speed; L2 (GPU cache) is secondary;
  2 V100s double the cache share.

- 2026-12-18 late #165 P10 (VRAM budget, 1 V100 32 GB, branch 165, -ngl 99 --cpu-moe -fa on): non-expert weights +
  KV at -c 72000 + compute = 11.3 GB (stock 13.5 GB). Keep >= 2.5 GB free (fork trap: prefill ring, decode-cache
  buffers, CUDA graphs). Left for GPU expert slots: ~18 GB without the drafter, ~10-12 GB with the 7.98 GB DSpark
  drafter on the GPU (its experts can stay on the CPU). By P9, 18 GB of ideal static cache = ~35 % hits.

- 2026-12-18 night #165 HARDWARE + L0 + L5 (impl doc 9c). Node 0 keeps 7 DIMMs (user; slot P1-DIMMG1 fails training
  with two sticks): likwid load_avx node0 38.7 GB/s, node1 123.7, node0->node1 50.1, node1->node0 14.0.
  L0: repacked vs plain MXFP4 experts, node 1, -cmoe -t 48: same text (fe5d1a69), same speed (~10.4 t/s). PASS: the
  plain layout costs nothing.
  L5 (Engram rows with O_DIRECT, src/llama-row-reader.*, LLAMA_ENGRAM_DIRECT=0 = old path), 1 V100, -cmoe -t 48
  -nr, node 1, experts in node-1 page cache:
  | gate | old path | new path |
  |---|---|---|
  | 10 P9 prompts, texts | 10 shas | the same 10 shas |
  | request 1 after load | 3.50-3.98 t/s, 32.7 M pages scanned | 10.09 t/s, 0 scanned, 0 major faults |
  | requests 2-10 | 9.07-10.38 (2 reclaim dips) | 9.89-10.20, no reclaim |
  | engram_kv-1 / -14 / logits sums | 2122.302246 / -6161.954590 / -36254.292969 | identical |
  | -np 2, two at once (round 2) | b51154b2, 6eecefc2 | the same, in both rounds |
  | prefill 17k tokens, -ub 2048 | 60.7 / 62.9 (2nd run warm) | 59.8 / 60.8 |
  VERDICT: L5 PASS (G-exact). Costs: prefill ~2-3 % (row reads are serial in set_input: follow-up = overlap or a
  bigger cache). Seen, NOT fixed: with -np 2 -ub 2048 the first round ran at 2-2.7 t/s on BOTH paths (first
  touch of big host compute buffers on a node with ~300 MB free?) - next item.

- 2026-12-19 #165 L1 GATE (experts row-split across the NUMA nodes, impl doc 9c; LLAMA_NUMA_SPLIT=<fast>,<frac>).
  1 V100, -ngl 99 -cmoe -nr, cpuset 0-95 (L5 baseline: node 1 only, -t 48, experts in node-1 page cache):
  | run | t/s, 10 P9 prompts | texts |
  |---|---|---|
  | L5 baseline (node 1 only) | 9.89-10.20 | reference |
  | split 0.76, -t 48 unpinned | 13.69-14.35 | same 10 shas |
  | split 0.76, 36 pinned (node 1 24-47 + node 0 0-11) | 14.35-15.01 | same |
  | split 0.76, 32 pinned (24 + 8) | 14.66-15.18 | same |
  | split 0.70, 36 pinned | 12.76-13.45 | same |
  | **split 0.82, 36 pinned** | **15.11-15.43** | same |
  | split 0.86, 36 pinned | 14.25-14.83 | same |
  eval-callback sums (engram_kv-1/-14/logits) = the L5 baseline exactly; resident node 1 205.20 / node 0 63.75 GiB
  at 0.76; load 233 s (placement 19 s); prefill 17k at -ub 2048: 60.4 t/s (L5 59.8-60.8).
  DECISION (user's standing go): LLAMA_NUMA_SPLIT=1,0.82 with -t 36 -C 0xFFFFFF000FFF --cpu-strict 1 on this box
  (+50 % decode). Node 0 delivers less than its standalone 38.7 GB/s under the real load, so the best fraction is
  above the bandwidth ratio. VERDICT: L1 PASS (G-exact).

- 2026-12-19 #165 L2/L3 on top of L1 (split 1,0.82, 36 pinned threads, -cmoe -nr, --moe-cache 15000, 10 P9 prompts):
  | run | t/s | note |
  |---|---|---|
  | split only (L1) | 15.11-15.43 | exact reference |
  | cache, LRU fills | 13.75-14.27 | fills (CPU-staged copies) cost more than they win |
  | cache + doorbell (old executor) | 12.18-12.97 | executor not NUMA-aware |
  | cache seeded from the P9 profile, no fills (STEP_MB=0) | 15.38-16.69 | hit 31.4 % (profile = these prompts: best case) |
  | seeded + fills | 14.73-16.07 | hit 30.2 % |
  | seeded, no fills, doorbell, OLD executor | 11.05-13.59 | |
  | seeded, no fills, doorbell, NUMA-aware executor | 14.23-16.52 | same 10 shas as the old executor |
  Doorbell counters: wait 27.7 ms + work 35.6 ms per token (4.15 missed experts/layer, ~3.1 GB at ~88 GB/s).
  Cache runs change the text (GPU vs CPU rounding, G-ref). DECISION: default stays split-only (exact); the cache
  is revisited after L4 shrinks the GPU part. Prefill 17k with the split: 60.4 t/s (one run; run 2 cut by the next
  leg's cleanup).

- 2026-12-19 #165 L4 profile (Nsight, split-only decode, ~416 tokens): GPU kernels 25.0 ms/token, 2,618 launches.
  Q8_0 GEMV 12.7 ms (~8.0 GB/token at ~630 GB/s; the wide ones at 820-840 GB/s, the short-K/small ones at
  380-600), flash attention 2.0, F32 GEMV 1.3 (router + HC fn at ~350 GB/s), rms_norm 1.6, HC fused 1.3, rest ~6
  (small element-wise kernels). Doorbell wait 27.7 ms/token agrees.
  L4a (GGML_CUDA_SMALLK2, default on): Volta small-K rows-per-block also for rows of two block passes. attn_q_b
  (32768 x 1280) 3.48 -> 2.32 ms/token. Exact (eval-callback sums identical: each row's sum order depends only on
  nwarps and the thread layout). PASS.

- 2026-12-19 #165 P6 GATE (chat): Jinja dict() (stock's toobject) + the DeepSeek DSML handler taught V4.1 (tag
  names with a leading space, block "calls", tools on a system message, reasoning running straight into a call,
  bare </think> in thinking mode; as stock common/parsers/deepseek.cpp). Gate tool research/165/p6/chat-render.cpp.
  - 6 conversations (plain, thinking off, multi-turn with reasoning, tools defined, tool round trip, effort max)
    render byte-identical to stock's /apply-template (with stock's server default preserve_reasoning=true).
  - parse: reasoning/content split, tool call after </think>, tool call straight out of the reasoning, thinking off.
  - test-chat (all formats) and test-jinja pass.
  - live, real model, /v1/chat/completions --jinja: tool call {"city":"Paris","days":3} with thinking on and off
    (finish_reason tool_calls), follow-ups use the tool result correctly, plain answer correct, 15.35 t/s.
  DECISION: the fork's server keeps the template's default (drop earlier reasoning, as DeepSeek's encoder);
  --preserve-reasoning gives stock's default. reasoning_effort remap of stock skipped: this GGUF's template accepts
  none/minimal/low/medium/high/xhigh/max. VERDICT: P6 PASS.

- 2026-12-19 #165 P7 GATE (DSpark for V4.1; design + review in impl doc 9c). Offline, synthetic models:
  rs-rollback (research/165/p7): 153 random rounds (batch 1-4, reject 1..all), np 1 and np 2: state bytes and logits
  identical between two runs with different rejected tokens, save/load with a rollback pending identical, 2e-9 from a
  one-token-at-a-time run; two deliberate bugs are caught (one of them only by the state bytes). V4 / qwen4exp logits
  hashes = master.
  Real model, 1 V100, 10 P9 prompts x 300 tokens, greedy:
  | run | t/s | acceptance | texts = draft off |
  |---|---|---|---|
  | draft off | 15.12 | | |
  | n-max 1 | 15.75 (+4 %) | 0.668 (stock ~0.67) | 6 of 10 |
  | n-max 2 | 15.29 (+1 %) | 0.563 | 2 of 10 |
  The differing texts come from 2-3 token batches rounding differently (tie check queued). VRAM 19.2 GB with the
  drafter. Confidence thresholds (--spec-draft-conf-min) queued.

- 2026-12-19 #165 P7 QUALITY GATE. KL of multi-token steps against 1-token steps, real text, teacher-forced
  (2 chunks of 1024, prune off): ub 1 again 0.000000; ub 2 0.0019 (top-1 98.7 %); ub 4 0.0036 (98.6 %); PPL ratio
  0.998-1.003. At or below the model's own rounding floor (0.0035, stock ub 256 vs 512), so the DSpark texts that
  differ from draft-off are rounding. PASS.
  DSpark settings, 10 P9 prompts (off 14.94-15.12 t/s): n-max 1 15.75; n-max 1 conf 0.5 16.22; n-max 1 conf 0.7 15.79;
  n-max 2 15.29; n-max 3 conf 0.7 16.70 (+11 %).
- 2026-12-19 #165 P8 GATE (vision, tools/mtmd/models/deepseek41v.cpp; stock image as reference). 2 images x 2 questions,
  greedy, thinking off (research/165/p8): prompt tokens equal (525/533/217/225); both engines read the images
  correctly ("MEN WALK ON MOON", NYT July 21 1969, "LLaMA C++" white/orange); same tokens for 83/87, 56, 28 and 0
  tokens, then other wording (the last starts with "##" instead of "**"); logprobs of the shared tokens differ by
  0.024-0.029 on average, 0.35 at most. Text blocks and images are joined with blank lines as the template wants.
  PASS.
- 2026-12-19 #165 L6 (prefill). 17k prompt, 1 V100: -ub 2048 60, 4096 91, 8192 119 t/s (stock 66.9 at 2048).
  Uploads run at the PCIe x8 limit (6.6 GB/s) 75 % of the time. Time to the first token, experts on the GPU (upload) vs
  on the CPU (GGML_OP_OFFLOAD_MIN_BATCH): 50 tokens 10.6 -> 1.4 s, 200 19.0 -> 3.5, 400 19.5 -> 5.4, 800 25.5 -> 9.2,
  1600 29.4 -> 17.1, 3200 33.7 = 33.8. DECISION: cutoff 3200 tokens on this box.

- 2026-12-19 #165 L6/L8 closing measurements, 1 V100 unless noted. 17k prompt: 149.4 t/s with -ub 8192 and
  GGML_OP_OFFLOAD_MIN_BATCH=3200. CPU-route prompts with -tb 96 (all hardware threads): 200 tokens 3.0 s, 800 7.6,
  3200 27.6, 4800 40.2 (GPU route 41.6) -> cutoff 4800. Rejected, no gain: CPU threads sharing both row queues in
  prefill (115.0 vs 116.1 t/s), GGML_SCHED_PREFILL_STREAM, page-locking the experts (54.6 vs 60), --poll 100,
  OMP_WAIT_POLICY=active.
  Expert layers on the GPU: 1 card x 2 layers 15.51 t/s (+3 %). 2 cards, 4 layers + DSpark (drafter on card 1):
  18.28 t/s (stock best on 2 cards 15.7-15.9). 3 layers per card run out of memory on prompts (the upload buffer).
  Fused HC pre stays on with two GPUs (the boundary op is placement, not missing support): synthetic V4.1 over 2 cards
  vs CPU NMSE 1.7e-12.

- 2026-12-19 #165 LONG CONTEXT + FINAL SHAPES. 51,417-token document with two planted facts, greedy: ours and stock give
  the same answer, 43 of 43 tokens, logprob diff mean 0.013; second question same content, 21 of 106 tokens the same.
  Prefill 120.6 (stock 117.7, both -ub 8192), decode 12.99 (stock 10.70). Candidate-block selection now exercised.
  -tb 96 with a drafter dropped decode to 7.4 t/s: verify steps (2-4 tokens) ran on the prompt threads. Fixed in
  llama_context (up to 1 + n_rs_seq tokens per sequence = decode threads).
  | shape | decode | 400-token prompt | 17k prompt | VRAM after |
  |---|---|---|---|---|
  | 1 card, DSpark, ub 4096 | 17.27 | 4.9 s | 98.5 t/s | 25.1 GB |
  | 2 cards, 3 expert layers, DSpark, ub 4096 | 18.15 | 4.4 s | 108.9 t/s | 23.1 + 26.9 GB |
