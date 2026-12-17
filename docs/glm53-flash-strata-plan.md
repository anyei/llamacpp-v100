# GLM-5.3-Flash at Strata-class efficiency on the X99 (TASKS #163): analysis + options

Status: **2026-10-10 - the S2 trial merge was measured and the implementation document written (`docs/glm53-flash-implementation.md`): 74 conflicted files / ~470 hunks on the protected paths; route P (port glm5-next, shared code untouched) recommended over the filed merge - user's pick pending. Before: 2026-10-09 - ROUTE PICKED: the lean route of section 8 is filed as TASKS #164 (target 35 t/s MTP decode, under a
no-regression contract; M0 run 2026-10-09, section 8.5); the merge starts after S0 (the user commits the current tree).
Before: 2026-10-08 - ANALYSIS DONE, NOTHING BUILT, awaiting the user's picks (section 6).** Written before any code,
per the implementation-document rule. Nothing was launched on the X99 (Strata is serving there); every number below is
either parsed from a file, read from a log, or quoted from its source with the hardware it was measured on.

The ask (user, 2026-10-08): "Can we do something like Strata, tailored for Qwen Flash, but for GLM-5.3-Flash? Strata beats
us on prefill and token generation. Analysis document on how to copy Strata's approach for GLM-5.3-Flash. We have #152 for
taking llama.cpp's mainstream implementation; if implementing from scratch with Strata as the teacher gets us far better,
I want that."

## 0. TL;DR

1. **Somebody already did exactly this.** Project Maya (`mw00/project-maya`, v1.0.0 2026-10-07, v1.0.16 2026-10-08) is
   Strata's engine rewritten for GLM-5.3-Flash by the Strata community: expert tiers over VRAM / pinned RAM / NVMe,
   a two-to-sixteen GPU layer split, MTP on the second GPU, GLM kernels (KDA, mHC, DSA + absorbed MLA), its own quants,
   and our exact file (GSQ-RCO 3.5-bit) as a supported download. Measured by them on our hardware class:

   | Machine | Decode | Prefill | Source |
   |---|---|---|---|
   | 1x Tesla V100 32 GB, i5-12600T, 64 GB RAM (Maya-S 96.5 GB) | up to 19 t/s (17.1-19.1) | 263 / 578 / 620 t/s at 2K / 8K / 16K prompts | Maya README + CHANGELOG v1.0.12 / v1.0.15 |
   | 2x Tesla V100 32 GB, **Xeon E5-2690 v4** (the X99's CPU), 30 GB RAM, NVMe | 29-40 t/s (MTP on GPU 2) | 560-670 t/s | Maya README, bench 2026-10-06-glm-spec |
   | 1x RTX 3090 24 GB (PCIe 3 x8), 2x Xeon Gold 6152, 177 GB RAM, **GSQ-RCO 3.5-bit = our file** | 18.7-19.9 t/s (15.3 before) | 469 / 767 / 974 t/s at 7.8K / 14.8K / 26.6K | Maya PR #12 |
   | the user's own upstream llama.cpp on the X99 (2026-09-25, `-ncmoe 40 -t 14`, 44k-64k tokens deep) | **7.15-7.25 t/s** | 21 t/s on a 218-token prompt (= the PCIe line, 3.2) | `docker logs llama-cpp-server` |

2. **The ceiling is physics, not engine design.** GLM-5.3-Flash moves **3.52 GB of routed-expert bytes per token**
   (8 experts x 42 layers x 10.48 MB), 3.6x Flash-Next's ~1.0 GB. One V100 holds ~1,900 of the 12,096 experts (16 %);
   at the hit rates measured for that budget (55-70 %) the CPU streams 1.1-1.6 GB per token from DRAM: 18-27 ms at
   the X99's measured 59 GB/s. That alone caps plain decode near 35-50 t/s, and the GPU side of a 45-layer hybrid
   graph adds a floor of its own. Maya's 17-20 t/s on one V100-class setup is what a Strata-style engine gets from
   those physics today; a from-scratch engine of ours would land in the same band, after months.
3. **The fork already has the Strata pieces that matter for this class of model, generically:** the VRAM expert
   cache (#151), the doorbell that computes misses on the CPU at DRAM speed while the GPU runs (#154, +33 % on
   Flash-Next), the prefill stream ring (#155), stable CUDA graphs (#156). None of it is Qwen-specific. What is
   missing is the model: `glm5-next` does not load on the fork (934+ commits behind upstream).
4. **Upstream moved under #152:** PR #27773 (glm5-next) **merged 2026-09-30**; GLM5Next MTP merged 2026-10-07
   (#29928); upstream also merged its own `src/llama-moe-cache.{h,cpp}` (#29887, 2026-10-07, `--moe-cache-mib`) - a
   file-name collision with the fork's cache, and a weaker design for GLM (misses are uploaded over PCIe and computed on
   the GPU: 1.1-1.6 GB per token over PCIe 3 = 96-144 ms, i.e. 7-10 t/s; the fork's doorbell computes them from DRAM).
5. **Answer to "from scratch with Strata as the teacher":** no. Maya took ~25k GLM-specific lines on top of Strata's
   ~96k, nine days from study to v1.0.0, and still lands at 17-20 t/s on one V100 because the bytes have to come from
   somewhere. Our route to the same band is the #152 route with the fork's machinery on top, plus the Maya-specific
   levers (section 4.E). The one structural thing Strata/Maya have that a ggml graph cannot copy is the captured
   per-layer CUDA graph (GPU side ~22 ms per token vs a launch-bound ggml graph); #156's graph reuse is our analogue.
6. **Recommended order (user pick, section 6):** measure first (section 5: Maya itself on the X99 with our file = the
   teacher's number on our box; MiMo-V2.6 on the current fork image = our machinery on a GLM-class model; upstream
   master rebuilt = today's baseline), then route A (#67 merge taking upstream's glm5-next + MTP, keep the fork's cache
   and doorbell, splice an MTP block into our GGUF), then the 4.E levers by measured value. Expected on one V100:
   15-30 t/s decode, 300-600 t/s prefill, vs 7 t/s today. Two V100s (the carrier's second card) would roughly double
   the cache and is where Maya's 30-40 t/s comes from.

## 1. Facts gathered (2026-10-08)

### 1.1 The model file (header parsed with a pure-python GGUF reader; `/mnt/models-b/GLM-5.3-flash/`, also on the X99 at `/home/anyei/server/models/GLM-5.3-flash/`)

`GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf`: 137.06 GB, 1,383 tensors, 313.3 G params, **3.500 bpw**, arch `glm5-next`,
`general.size_label 288x10B`, file_type 11 (Q3_K base recipe), converted from pfeifferj's community quant (not ISTA's;
the HF repo is `pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF`: 3.0bit 117.5 GB, 3.5bit 137.1 GB, mmproj BF16 1.16 GB, a
`native-f32-mmf.patch`, no MTP / nextn file).

| Piece | Value |
|---|---|
| Layers | 45: **0-2 dense** (FFN 12288, Q8_0), **3-44 MoE** (42 layers) |
| MoE | 288 routed experts, **top-8**, 1 shared expert, expert FFN **2048**, n_embd **4096**; sigmoid gating with `exp_probs_b` bias, renormalised, scale 2.5; SwiGLU clamp 10 (`swiglu_clamp_exp` / `_shexp`) |
| Attention | 34 **KDA** linear-attention layers (`attn_q/k/v` 4096->8192 Q8_0 = 64 heads x 128, conv k=4, low-rank gates `ssm_f_a/f_b`, `ssm_g_a/g_b`, `ssm_beta`, `ssm_a`); 11 **NoPE MLA + DSA** layers (3, 7, ..., 43: `attn_q_a` 4096->1536, `attn_q_b` 1536->16384, `attn_kv_a_mqa` 4096->512 BF16, `attn_k_b`/`attn_v_b` 512->256x64 BF16; indexer 32 heads x 128, top-k 2048, **k-pool 4**, `kpool_select_tail`, `index_share_mtp`); rope dim 0 |
| Residual | manifold hyper-connections x4 (`hc_attn_fn`/`hc_ffn_fn` 16384x24 F32 per layer), Sinkhorn 20 iterations |
| Vocab / ctx | 154,880 / 1,048,576; `token_embd` + `output` Q8_0 0.67 GB each |
| MTP | **none** (the quantizer dropped the NextN block; `index_share_mtp = true` in the header is just config) |

Where the bytes are:

| Class | GB | share | per expert |
|---|---|---|---|
| routed experts Q3_K (35 layers, gate+up+down) | 109.0 | 79.5 % | 10.81 MB |
| routed experts Q2_K (down of 7 layers, gate+up of 6) | 15.1 | 11.0 % | ~8.3 MB |
| routed experts Q4_K (gate+up of 1 layer) | 2.7 | 2.0 % | ~13 MB |
| **routed experts total** | **126.8** | **92.5 %** | **10.48 MB mean (12,096 experts)** |
| everything else (attention 5.7, shared experts 1.1, embed+head 1.35, dense FFN 0.5, hc/indexer/KDA gates ~1.2) | 10.3 | 7.5 % | GPU-resident |

**Per token: 8 x 42 = 336 routed-expert reads = 3.52 GB.** Flash-Next (our GSQ-RCO 3.5bit): 10 x 48 x ~2.0 MB =
~1.0 GB (Strata's own figure for its Q2_0 pack: 664 MB). Ratio **3.6x**. The expert types are Q3_K / Q2_K / Q4_K: all
have AVX2 kernels in ggml-cpu (no Q2_0, so #154 item 1 is not a lever here) and all are MMQ types on the V100.

### 1.2 The X99 today (checked over ssh)

- 2 sockets x 14 cores (56 threads) E5-2690 v4, AVX2/FMA, no AVX-512; **one NUMA node exposed** (`lscpu`: NUMA
  node(s) 1 for 2 sockets; socket 0 = cpus 0-13,28-41, socket 1 = 14-27,42-55): either BIOS node interleave or all
  DIMMs on one socket - not knowable without root/dmidecode; 251 GB RAM; the measured ggml CPU wall is 59 GB/s at 40
  threads (#154 section 1, every AVX2 type).
- **One V100 visible** (`nvidia-smi -L`: Tesla PG500-216, 32,768 MiB; PCIe 3.0 x16, Max/Current gen 3). The memory
  entry says 3x V100 on the PEX8749 carrier; since 2026-09-28 only one enumerates (#152). Not re-verified physically.
- NVMe `/home` 888 GB, **50 GB free** (95 % used); `/` 17 GB free. The GLM GGUF + mmproj already sit there
  (`/home/anyei/server/models/GLM-5.3-flash/`). The coordinator's `/mnt/models-b` has 1.3 TB free.
- Running: **Strata** (`strata-v100`, up 36 h, healthy, 32,208 MiB of VRAM, 53 threads, ~55 GB pinned): Qwen3.8-Flash-Next
  GSQ-RCO IQ3_S, `--max-context 262144 --kv int8 --kv-resident 32768 --spec 4 --spec-min-p 0.5 --expert-cache auto
  --prefill auto` (8,192-token chunks), vision on, 12,197 experts / 23.15 GiB cached. Its log over the last day:
  **decode 60-66 t/s at 125k-137k context** (93-96 % cache hit, 0.4-1.9 % of routed experts over PCIe), 73 t/s on
  short prompts, **prefill 135,435 tokens in 115 s = ~1,180 t/s**, 29k tokens in 22 s. The fork's launcher
  (`1300d2bef-156p5`) is stopped; the user's upstream GLM container (`local/llama.cpp.upstream:v100`, built
  2026-09-24) is stopped.
- The fork on the same model and box (docs/strata-followups-plan.md, 156p5): ~50-58 t/s on short prompts (MTP, ~55 ms
  per verify step), ~330 t/s prefill at `-ub 4096` + stream ring. Strata's lead on Flash-Next is therefore ~1.2-1.4x
  decode (more at long context) and ~3.5x prefill. That gap is a Flash-Next lane (section 4.F), not this task.

### 1.3 The user's upstream llama.cpp run of GLM-5.3-Flash on the X99 (the only GLM number on our box)

Container `llama-cpp-server` (created 2026-09-25): `--model .../GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf --mmproj ... -np 1
--n-cpu-moe 40 -fa on -ctk q8_0 -ctv q8_0 -c 262000 -b 4096 -ub 4096 -t 14 -tb 28 --jinja --reasoning-preserve
--load-mode none`, CUDA_VISIBLE_DEVICES=0. Two long generations: **43,961 tokens at 7.25 t/s** and **64,121 tokens at
7.15 t/s** (138-140 ms per token); prompt eval 218 tokens in 10.4 s (21 t/s). 40 of the 42 MoE layers' experts on the
CPU, 14 threads, no cache. Loads in ~2.3-5.5 min.

The 218-token prompt at 10.4 s is the PCIe line of section 3.2 exactly: every ubatch streams the whole 127 GB expert set
to the GPU once (127 GB / 10.4 s = 12.2 GB/s), so a prompt shorter than the ubatch costs the same as a 4,096-token one.

### 1.4 Upstream llama.cpp (fetched 2026-10-08, `upstream/master` = de7fa0a3c)

- **#27773 glm5-next merged 2026-09-30** (timkhronos; `src/models/glm5-next.cpp` 1,085 lines today; hybrid-idx memory
  +604 lines for the k-pool indexer; fused mHC ops `GGML_OP_DSV4_HC_COMB/PRE/POST` with the Sinkhorn inside; KDA on
  `ggml_gated_delta_net`; `llama-quant.cpp` keeps the precision-sensitive tensors high). Follow-ups since: dead indexer
  slots fix (#29745), **sparse-attention gather path removed (#30042)**, nextn row cropping helpers (#30017), sched
  re-reserve on nextn flag change (#30020).
- **GLM5Next MTP merged 2026-10-07 (#29928, pwilkin; supersedes the draft #27917)**: `graph_mtp` builds the NextN block
  (eh_proj over enorm(tok)+hnorm(h), one plain DSA layer, the shared lm_head), headless forwards pruned (4-token catch-up
  6.9 -> 0.33 ms), `--spec-type draft-mtp`. **It reads the trunk's own `blk.45.nextn.*` tensors** (`nextn_flags(ml)`,
  `TENSOR_NOT_REQUIRED` only for the embed/head copies). Reported on the draft PR (Q4 NextN): acceptance 74.5 %,
  mean length 4.13, +15-30 % on CPU-offloaded setups. Our GGUF has no nextn block (section 4.A step 4).
- **Upstream now has its own MoE expert cache: #29887 (am17an, merged 2026-10-07, 761 lines, `--moe-cache-mib N` /
  `LLAMA_ARG_MOE_CACHE_MIB`) + #30112 multi-GPU banks.** Design: for batches <= 32 tokens the host experts' MUL_MAT_ID
  runs on the GPU with an LRU cache of experts; **the misses are uploaded** and computed on the GPU; large batches take
  the stock offload path. Their numbers (Flash-Next Q4_0): RTX 4090 25.0 -> 40.7 t/s (77 % hit), RTX 5090 30.8 -> 67.8
  t/s (89 % hit, 18.6 GB cache). Files `src/llama-moe-cache.{h,cpp}` = **the same names as the fork's** (#151).
- Also relevant to the fork's deltas: **Qwen4Exp MTP in-GGUF (#29761)** and shared nextn flags (#30097) vs the fork's
  separate head-file MTP (#143); probabilistic sampling for MTP drafts (#27694).
- **The clone is shallow** (`.git/shallow`, `git rev-parse --is-shallow-repository` = true; no merge base with
  `upstream/master`; 1,225 upstream commits visible in the shallow window). `git fetch --unshallow upstream` (or a
  deepen past 52be8d1d6, the last merge) is step 0 of the #67 merge.

### 1.5 The fork's Strata-derived machinery is generic (verified in the code)

- `build_moe_ffn` (`src/llama-graph.cpp:2064-2150`): the cache branch needs only host-resident `ffn_{up,gate,down}_exps`
  (`llama-moe-cache.cpp:49`), `n_tokens <= max_batch()`, no local-expert mask; the doorbell branch additionally
  `n_expert_used == moe_doorbell->n_used()` and `n_tokens <= max_tokens()`. The router (sigmoid + bias + norm + scale) and
  the shared expert stay in the graph. No arch check anywhere except: `llama-moe-doorbell.cpp:124`
  `gate_clamp_first = (arch == LLM_ARCH_DEEPSEEK4)` - the SwiGLU clamp order. Upstream's glm5-next uses the same
  `ggml_swiglu_clamp(gate, up, limit)` as DeepSeek-V4 (`silu(min(gate, limit)) * clamp(up, +-limit)`, confirmed by
  Maya's parity notes), so GLM needs that flag too (or the flag derived from the graph op, not the arch).
- The executor refuses a layer whose expert type has no CPU `vec_dot` (`:100-103`); Q3_K/Q2_K/Q4_K all have one.
- `graph_max_nodes` (`llama-context.cpp:2915-2924`) has a large-graph list (QWEN4EXP, MIMO2 added in #152); GLM5_NEXT
  must join it (the cache's per-layer split overflowed the default 8x budget on MiMo).
- `--numa distribute|isolate|numactl` exists (`common/arg.cpp:3276`, `ggml-cpu.c:636`), unused by the doorbell executor.
- The MiMo-V2.6 data point (#152, 2026-09-28, pre-doorbell image 1c63c03a1-smt2, `-t 30`): 256 experts x top-8 x 48
  layers = 3.75 GB/token - the same class as GLM. All experts on the CPU: **8.4 t/s**; with `--moe-cache` 16.4 GB
  (1,633 resident = 13.3 %, hit 54.5 %): 8.2-9.2 t/s = no gain, because every layer still took the GPU->CPU->GPU
  detour. That detour is exactly what the doorbell removed two days later (+33 % on Flash-Next). **MiMo on the current
  image with the doorbell is the cheapest proxy for GLM on the fork (M2).**

### 1.6 The teachers

- **Strata** (`Niko1221/Strata`, 0.1.41, main @ fb58e0d 2026-10-08; clone in the scratchpad): ~96k lines of C++/CUDA
  (generate.cpp 12k, expert_source 4.4k, prefill 4.1k, verify 3.2k, iq_kernels 3.6k, ...), one model family
  (Qwen3.8-Flash-Next and fine-tunes; MODELS.md lists nothing else). GLM in Strata proper: PR #1315 (gopinath87607, open,
  no maintainer reply): RTX 3060 12 GB, UD-IQ4_XS, **decode 6.4 t/s, prefill 6-10 t/s**, no verify window, no vision -
  a prototype on a weak box, not a ceiling. PRs #1420 / #1476 (apr3ndi5) port Maya into Strata as an optional model.
  Volta: `docs/NVIDIA_V100.md` (community build, CUDA 12.x, `-DSTRATA_EXPERIMENTAL_SM60=ON`; 2026-10-07 V100 decode
  kernels: GPU work per verify window 22.8 -> 21.2 ms; `prompt_attn_v70_kernel` +10-15 % prefill).
- **Project Maya** (`mw00/project-maya`, clone in the scratchpad; `docs/GLM5-FLASH.md` is their port study of
  2026-09-29, 583 lines): "its engine started from Strata's and was rewritten for GLM-5.3-Flash". GLM-specific
  sources: `glm_fast_path.cu` 3,835, `glm_fast.cu` 3,367, `glm_prefill.cu` 2,576, `glm_model.cu` 2,300, `glm_batch.cu`
  1,891, kernels `glm_kda/hc/ffn/dsa.cu` + parity suites + `tools/maya_quant` (~20-25k lines); the study's own weighting:
  "Phase 2 (the mixers) ~60 %; the critical path runs through the MLA attention kernels and their parity harness".
  Timeline: study 09-29, v1.0.0 **10-07**, v1.0.16 10-08. Where their single-GPU token goes (2x V100 "Mercury",
  E5-2690 v4, 30 GB RAM, bench 2026-10-06): "~11 ms of compute per half plus ~8 ms of misses (RAM->VRAM pulls over
  PCIe ~0.56 ms an expert, disk reads ~3.1 ms)"; "a CPU expert path is slower than the PCIe pull on this Xeon (1.4 vs
  0.56 ms an expert)" (their CPU path then; their later calibrate on a 2-socket Xeon Gold picked "PCIe share 0 and 40
  threads" = CPU computes every RAM-tier miss, 21.6 t/s, vs 8.4 with a 10 % PCIe share). Cache policy finding:
  "replaying 1000 tokens of routes, LRU = LFU (97.7 / 96.4 %) and even Belady's optimum only reaches 98.6 / 98.0 % -
  the misses are capacity, not policy". MTP in Maya drafts on the **second** GPU only; the GSQ file has no draft block,
  so on two GPUs it takes one from a Maya GGUF (`STRATA_GLM_MTP_GGUF`, `tools/maya_quant/mtp_gguf.py`: copies
  `blk.45.*` from a Maya GGUF, no requantization). Maya's own quants (`peasantsmith/GLM-5.3-Flash-Maya-GGUF`,
  Maya-S 96.5 GB / S24 94.7 / M 116 GB) are ordinary GGUFs made with ggml's quantizers from the FP8 release, **with the
  NextN block**, and "load in upstream llama.cpp with glm5next support".

## 2. "Strata's approach", piece by piece, and where the fork stands

| Strata / Maya piece | What it is | Fork status (Flash-Next) | For GLM-5.3-Flash |
|---|---|---|---|
| All experts pinned in RAM, VRAM cache of the hottest, CPU computes the misses in place while the GPU runs the hits | the core | **DONE**: #151 cache + #154 D2 doorbell (misses summed on the host, joined on the GPU; +33 %) | applies unchanged once the model loads; the clamp-order flag (1.5) |
| Per-layer slot budget, LRU/LFU with heat, async fills with a PCIe budget per step | cache policy | DONE (even split; `LLAMA_MOE_CACHE_*` rows in docs/env-gates.md) | Maya: slots per layer by routing share -7 % ms/token (4.E.3) |
| Profile warm start (expert prior ranks every expert at load) | cold-start | CLOSED on Flash-Next (7 % on request 1; #154 8.1) | GLM fills are 5x slower per slot (10.5 MB); revisit (4.E.6) |
| Copy-engine (PCIe) share of the misses when the CPU is arithmetic-bound | DMA split | CLOSED (#154 8.1: PCIe costs 2x the CPU per expert) | same ratio per byte; Maya's calibrate also picked 0 on a 2-socket Xeon; measure, don't build (4.E.4) |
| Multi-token CPU expert kernels (one unpack serves every row of the verify window) | CPU kernels | CLOSED (21 % of misses share an expert) | top-8 of 288 shares even less; closed |
| x86 SIMD Q2_0 kernel | CPU kernels | DONE (#154 item 1) | GLM has no Q2_0 experts; n/a |
| Prefill in 8,192-token chunks sized from borrowed cache slots, MMQ in place on the pool, next-layer experts streamed during attention, helper copy threads | prefill | PARTIAL: stream ring at `-ub 4096` (4.1x, 330 t/s); `-ub 8192` closed for VRAM; MMQ via op offload (experts copied per ubatch) | the big lever for GLM: the PCIe line is 356 t/s at 4096 and 712 at 8192 (3.2); Maya chunks up to 32k with 40 KB/token of MoE intermediates (4.E.2) |
| One captured CUDA graph per layer / per verify width, host loop around a doorbell | GPU side | PARTIAL: #156 stable decode-graph reuse (-13.7 % per step); ggml stays launch-bound | the one structural advantage of a native engine (GPU ~22 ms/token in Maya); make sure #156's reuse survives GLM's kpool dummy entries |
| KV streaming (`--kv-resident`), int8 / K8V4 KV | long context | CLOSED for 32k, open for 262k (#154 8.5) | MLA latent is small (11.3 KB/token fp16): 1.4 GB at 128k; less pressure than Flash-Next |
| MTP draft layer as a separate file, `--spec N --spec-min-p`, prompt lookup, draft vocab | speculation | DONE for Flash-Next (#143 head file, n-max 3) | upstream's `graph_mtp` needs `blk.45.nextn.*` in the trunk GGUF; splice from Maya-M or convert from FP8 (4.A step 4) |
| Vision (`strata-vision` = pinned llama.cpp mtmd) | vision | n/a (we are llama.cpp) | upstream mtmd glm4v tower + the 1.16 GB mmproj we have |
| NUMA-aware CPU lanes (Maya v1.0.12: "on two-socket machines the RAM tier is spread over both sockets' memory") | CPU side | NOT DONE (`--numa` exists, the executor ignores it) | potentially the largest CPU-side lever on the X99 (3.4, M0) |
| SSD tier (Maya), low-RAM mmap mode (Strata) | memory | n/a: 251 GB holds everything pinned | n/a |

## 3. Why GLM-5.3-Flash is a different economy from Flash-Next (the budget model, with its anchors)

### 3.1 Decode, one V100 + the X99

VRAM: 32 GiB - dense weights 9.6 GiB - KV/state at 32k ~0.6 GiB (MLA latent 11 x 32k x 512 x 2 B = 0.36 GB, indexer
cache ~0.2 GB, KDA states 0.14 GB) - compute buffers at `-ub 4096` ~2.5 GiB - CUDA context ~0.4 GiB = **~19 GiB for the
cache = ~1,900 slots of 10.48 MB (16 % of 12,096)**; ~1,800 with the vision projector loaded. Cross-check: Maya on a 24
GiB RTX 3090 with our file: dense 8.6 + state/KV 0.9 + pool 12.8 GiB = 1,314 slots (their 12.8 GiB / 1,314 = 10.45 MB).

Hit rate at that budget (anchors; GLM's routing skew is not profiled yet, M4): Maya's single-V100 sweep (UD-IQ1_S, LFU
with a prior, 128-token chats): 714 slots (5.9 %) 29-50 %, 1,302 (10.8 %) 44-65 %, 2,562 (21.2 %) 61-84 %, 3,738
(30.9 %) 74-82 %; the fork's MiMo run: 13.3 % resident -> 54.5 %. **Assume 55-70 % at ~1,900 slots.**

| Term | Value | How |
|---|---|---|
| misses per token | 101-151 experts (336 x 0.30-0.45) | |
| CPU bytes per token | **1.06-1.58 GB** | x 10.48 MB |
| CPU time at the measured 59 GB/s wall (40 threads, one NUMA node) | **18-27 ms** | #154 section 1 rates hold for Q3_K/Q2_K at K = 4096 / 2048 |
| the same if the box really has two memory domains at ~110 GB/s | 10-14 ms | M0 decides |
| GPU side per token in a ggml graph | **25-45 ms (to measure, M3)** | 10.3 GB of dense GEMVs (~16 ms at HBM2 rates) + ~2 GB of cached-expert reads + a launch-bound 45-layer hybrid graph (Flash-Next's floor was 33 ms for ~8,000 nodes; upstream's fused hc/KDA ops help, CUDA graphs via #156 help) |
| the same in Maya (captured per-layer graphs, fused kernels) | ~22 ms | 2 x "~11 ms of compute per half", MoE layer 138 us, DSA layer ~50 us, hc3 0.42 ms |
| per-layer handoff without the doorbell | ~8-9 ms (42 x ~0.2 ms) | #154 7.1 |
| **plain token, fork route A with the doorbell (CPU overlapped under the GPU)** | **max(25-45, 18-27) + ~2 = 30-50 ms = 20-33 t/s** | |
| **plain token, upstream's cache (misses uploaded over PCIe 3, ~11 GB/s)** | 96-144 ms of PCIe alone = **7-10 t/s** | why the fork's design is the right one for 10 MB experts |
| plain token, the user's run (40 layers on 14 threads, no cache, no overlap) | 140 ms measured | ~57 ms CPU (3.35 GB at ~59 GB/s) + GPU floor + handoff + 64k-deep attention |

MTP changes less than on Flash-Next: a 4-row verify step multiplies the misses ~4-5x (#154 measured 5.77 vs 1.2 misses per
layer per step at 4 vs 1 rows) while the GPU side stays near its launch floor, so the step becomes CPU-bound at 80-120
ms for ~2.5-3 accepted tokens = **20-35 t/s**: roughly the plain-decode band, +15-30 % at best (upstream's own figure
for CPU-offloaded GLM MTP). It pays more once the hit rate is high (two GPUs) - that is why Maya drafts on GPU 2 only.

**Projection for route A on one V100: 15-30 t/s decode (most likely ~20), vs 7.2 today; Maya's measured 17-20 on one
V100-class setup is the independent anchor.** Falsifiers, decided now: if M2 (MiMo with the doorbell) does not at least
double its 8.4 t/s, the overlap model above is wrong for this class and the GLM port inherits the problem; if M0 shows
one memory domain, drop 4.E.1.

### 3.2 Prefill: the PCIe line

Every prompt ubatch streams the host experts to the GPU once: 126.8 GB at ~11-12 GB/s (PCIe 3 x16 behind the PEX
switch; #154 item 4 measured ~12 GB/s on small copies; the user's 218-token prompt measured 12.2 GB/s) = **~11 s per
ubatch, whatever its width**:

| `-ub` | PCIe ceiling (t/s) | note |
|---|---|---|
| 512 | 45 | |
| 2048 | 178 | |
| 4096 | **356** | the fork's production width; the user's run used it |
| 8192 | 712 | the fork's `-ub 8192` reached 419-442 t/s on Flash-Next and OOMed on the cache reserve (#154 8.6, #160) |
| 16384-32768 | 1,400+ | Maya's chunks ("up to 32,768 tokens, sized from the free VRAM", 40 KB/token of MoE intermediates) |

The second line is compute: the V100 spent ~2 ms of GPU per prompt token on Flash-Next (~5 B active) = ~500 t/s ceiling;
GLM is 18 B active, so the same kernel efficiency would cap near 140-200 t/s - but Maya measured 1.6-3.8 ms per token on a
V100 (263-620 t/s) with MMQ in place on the pool and FP16 tensor-core projections, so the ggml MMQ path's real number
on GLM is the thing to measure (M3, `-ub 4096` and `8192`, 4k and 16k prompts). **Projection for route A: 300-600 t/s
once the ubatch can grow; 150-350 at `-ub 4096` depending on which line binds.** Strata's 1,180 t/s on Flash-Next comes
from both lines being far away (50 GB of experts, 8k chunks).

### 3.3 Two V100s

If the carrier's second card comes back: the cache doubles (~4,000 slots, Maya's anchor 74-82 % -> 98 % at 8,458) and
the CPU bytes per token drop 2-3x, which is where Maya's 30-40 t/s (MTP on GPU 2) comes from. Upstream's cache has
multi-GPU banks (#30112); the fork's cache is one device per layer (a layer split puts each layer's cache on its GPU,
which is the same thing). Not planned here; recorded because it moves the ceiling more than any software item.

### 3.4 The NUMA unknown (X99)

One NUMA node for two 14-core sockets means either node interleaving in the BIOS or memory on one socket only. In
both cases half the threads read remote memory and the 59 GB/s wall is consistent with it (4-channel DDR4-2400 per
socket is 77 GB/s theoretical; two sockets ~150). Strata's own setup tip on this box: "expert workers on the other
socket have been measured slower than fewer, local ones (35 vs 17-18 on 2-socket Xeons)". Maya v1.0.12 spreads the RAM
tier over both sockets. For a DRAM-bound model this is the largest CPU-side lever on the table, and it is a one-minute
measurement (M0) plus, if it pays, a BIOS change (user) and a NUMA-aware doorbell executor (4.E.1).

### 3.5 What an engine design can and cannot change

Cannot: the 3.52 GB per token, the 16 % of experts that fit, the 59 (or ~110) GB/s, the 11 GB/s PCIe, the 32 GB.
Can: whether the CPU and GPU overlap (the fork has it), whether misses come from DRAM or PCIe (the fork: DRAM), the
GPU side's launch floor (native engines ~22 ms, ggml 25-45 ms; this is the ~+20-40 % a from-scratch engine could buy
on the GPU side, and only matters once the CPU side is hidden), the prefill chunk width (PCIe line), the hit rate
through per-layer budgets and a prior (single digits of %). That is the whole "far better" question in one paragraph.

## 4. Options

### 4.A Upstream glm5-next into the fork + the fork's MoE machinery (the #152 route, updated) - RECOMMENDED

1. **#67 upstream merge** (the skill's ladder; 1-2 sessions + the regate ladder). New since #152's decision:
   `git fetch --unshallow` first; take upstream's `src/models/glm5-next.cpp`, `kimi-k3.cpp`, the hybrid-idx (+604),
   the fused `GGML_OP_DSV4_HC_*` ops, `ggml_swiglu_clamp`, GLM5Next MTP (#29928), the mtmd glm4v tower. **Decisions
   the merge forces (user picks):** (a) the cache collision - keep the fork's `llama-moe-cache` (CPU misses + doorbell,
   the right design for 10 MB experts) and rename or drop upstream's (`--moe-cache-mib`), carrying its multi-GPU banks
   as an idea; (b) Flash-Next MTP - upstream's in-GGUF `graph_mtp` (#29761) vs the fork's head file (#143): both can
   coexist (the head-file classifier is a server delta), but the regate must cover the production Flash-Next config;
   (c) the fork's qwen4exp deltas (#156 QSA block mode, #158 per-conversation map) re-applied on upstream's file or
   kept on the fork's. The ten hotspot files of the merge skill apply; the name-tag contract check applies.
2. **GLM enablement** (1 session): `LLM_ARCH_GLM5_NEXT` in the large-graph list; the clamp-order flag in the doorbell
   (derive from the graph op) + a `test-moe-doorbell` case with GLM shapes (n_embd 4096, n_ff 2048, k 8, Q3_K/Q2_K)
   bit-exact vs ggml's CPU chain; env-gates rows; wizard model entry (ncmoe 42, `--moe-cache auto`, doorbell on,
   stream ring on, `-ub 4096 -b 4096`, `-t 40`, `-ctk/-ctv q8_0`, mmproj optional); the `native-f32-mmf.patch`
   question from the GSQ card (`NVIDIA_TF32_OVERRIDE=0 GGML_CUDA_MMF_F32_DISABLE=1` for the F32 indexer / hc / KDA
   gates: check what upstream does today and gate it on the V100 MMF path, #153 T1).
3. **Gates** (1 session, the X99, user's serve window): load; coherence reads (the Rayleigh / code / story probes,
   READ the text); KLD at `-ub 4` with the cache vs the CPU chain (expect the float-order class, ~0.02); decode A/B
   plain vs cache vs cache+doorbell at `-t 40`; prefill at 4k / 16k prompts at `-ub 4096` and `8192`; a 3,000-token
   stress; counters (hit rate, misses per layer, executor ms).
4. **MTP block for our GGUF** (0.5-1 session; needed for `--spec-type draft-mtp` since upstream's `graph_mtp` reads
   `blk.45.*` from the trunk): (a) **splice** the `blk.45.*` tensors of Maya-M (Q3_K gate/up, Q4_K down; 116 GB
   download, or Maya-S 96.5 GB with Q2_K/Q3_K) into a copy of our file with gguf-py (Maya's `splice.py` is the
   pattern; the copy is ~142 GB - write it on the coordinator's `/mnt/models-b`, 1.3 TB free, then move; the X99 has
   50 GB free); or (b) quantize the NextN layer from the FP8 release (layer 45 = one DSA layer + 288 experts ~7.3 B
   params ~8 GB of FP8 shards) with upstream's converter; or (c) extend the fork's head-file route (#143) to glm5-next
   (more code, keeps the file untouched). Acceptance is an empirical question per quant; the user's upstream run had
   none. Expected +15-30 % (3.1).
5. Then the 4.E levers by measured value.

Expected: **15-30 t/s decode, 300-600 t/s prefill on one V100** (3.1, 3.2); 4-6 sessions to a measured serve, most
of it the merge the fork needs anyway. Risks: the merge (RPC proto ladder, meta backend, server/wizard), the indexer's
cost at 64k-262k in upstream's graph (the gather path was removed in #30042; the fork's #156 did similar work on
qwen4exp), the launch-bound GPU floor (3.1), the MiMo-class 8.4 t/s outcome if the overlap does not hold (M2 first).

### 4.B A standalone Strata/Maya-style engine for GLM-5.3-Flash, from scratch, Strata as the teacher - NOT RECOMMENDED

What it is: Maya. Their study (docs/GLM5-FLASH.md) and tree are the honest cost sheet: on top of Strata's ~96k lines
they wrote ~20-25k GLM-specific lines (KDA with per-channel low-rank gates and the -5 lower bound; mHC with the
per-token Sinkhorn inside the graph; sigmoid router with the noaux_tc bias trap; clamped SwiGLU; the k-pool indexer
and absorbed NoPE-MLA attention; a dense-FFN layer type; the pack format; the glm4 pre-tokenizer; parity suites with
negative controls for every kernel; the prefill path with borrowed buffers; the MTP block; the quant pipeline from
FP8), in nine days from study to v1.0.0 with Strata in hand and llama.cpp's glm5-next vendored as the oracle. From
scratch for us means Strata's base too: expert source and tiers, pinned arenas, the pool, the session/doorbell loop,
verify windows and MTP protocol, sampler, prefill pipeline, server, vision: **60-100k lines, months**, outside the
fork (no RPC/meta/fleet, no wizard, no launcher, a second serve stack to maintain), and the result lands in the same
15-30 t/s band on one V100 because section 3.5 does not move. What such an engine buys over route A is the GPU side's
captured graphs (~+20-40 % once the CPU side is hidden) and nothing on the CPU/PCIe side. Verdict: not "far better";
take Maya's measured design decisions (4.E) into the fork instead, and run Maya itself as the reference (4.C).

### 4.C Run Project Maya on the X99 as-is - RECOMMENDED AS THE FIRST MEASUREMENT (M1), and a usable serve meanwhile

Zero engineering: `./maya.sh --gguf-dir /home/anyei/server/models/GLM-5.3-flash --gpu 0 --context 32768` (the folder
must be writable: the ~1 GB pack goes inside; `--no-vision` or Maya's vision files; CUDA 12.x build for sm_70 as in
`services/strata-v100/dockerfile`; `--bench` and `--calibrate` give decode / prefill / the CPU-lane choice on this
box). Needs the V100 (Strata stopped: user's call), ~10 GB of the 50 GB free, and it pins all but ~6 GB of free RAM
(the 127 GB RAM tier fits even with Strata's 55 GB pinned; both cannot own the GPU). On one GPU Maya does not draft
(MTP is GPU-2 only) and the GSQ file has no draft block anyway. Expected from their numbers: ~15-20 t/s decode (their
single-V100 box has a 6-core i5 and partial SSD tier; the X99's 28 cores and full RAM tier should not do worse),
263-620 t/s prefill. This is the teacher's number on our box: the thing route A is measured against.

### 4.D Upstream llama.cpp master as-is (the user's container, rebuilt) - the baseline (M3), 0.5 session

Rebuild `local/llama.cpp.upstream:v100` from master (glm5-next + MTP + `--moe-cache-mib` are all in) and run the
user's command with `-t 40 --n-cpu-moe 42 --moe-cache-mib 17000 -ub 4096 -b 4096` (and `-ub 8192`), 4k and 16k
prompts, 256-token answers: today's upstream decode and prefill on the X99, the PCIe-upload cache on 10 MB experts
(3.1 predicts 7-10 t/s), and the ggml GPU floor by `-t 1` vs `-t 40`. Not a route (the fork is the serve stack), but
the number every projection above is checked against.

### 4.E Maya/Strata levers worth taking into route A (ranked by expected value on the X99; each needs its measurement)

1. **NUMA-aware CPU side** (if M0 shows two domains): `--numa distribute` + the doorbell executor pinning its threads
   per socket and touching each layer's expert pages from the socket that will compute them (first-touch; the cache's
   fill worker reads them too). Expected: CPU 18-27 -> 10-14 ms per token (3.1); BIOS change = user.
2. **Wider prefill ubatches with lean MoE intermediates**: `-ub 8192` (and 16384) needs the #160 computed reserve and
   Maya's trick (add each expert's output as it is computed: 185 -> 40 KB/token of intermediates; chunk 15.9k -> 31k on
   24 GB). Expected: prefill 356 -> 712+ t/s PCIe line (3.2), if compute allows.
3. **Per-layer cache budget by routing share** (Maya: 35.5 -> 32.9 ms/token): needs the GLM profile (M4,
   `LLAMA_EXPERT_PROFILE` or Maya's `expert_counts.txt`); #154 closed it for Flash-Next's even routing.
4. **PCIe share of the misses**: a measurement, not a build - if M2/M3 show the CPU at the DRAM wall with the copy
   engine idle, +11 GB/s is +15-20 % miss throughput; Maya's calibrate picked 0 on a 2-socket Xeon, Strata keeps 20 %
   for Q2_0. The fork's instrument from #155 can answer it.
5. **MTP block** (4.A step 4): +15-30 % (upstream), less while CPU-bound.
6. **Prior-ranked static fill at load**: GLM fills 1,900 x 10.5 MB = 20 GB at 11 GB/s = ~30 s of cold requests;
   `LLAMA_MOE_CACHE_STATIC` exists as an instrument, a profile-ranked variant is small.
7. **Long context**: q8_0 MLA latent (`-ctk q8_0` already works upstream, the user's run), the kpool indexer's cost at
   64k-262k (Maya: "0.07 ms per layer at 64K, where it was 21.5 ms"), `-kvu`/stream policy; measure at 64k/128k.
8. **Graph reuse on GLM**: #156's stable-graph path must survive glm5-next's kpool dummy entries and KV views; the
   per-layer captured graph itself is not portable.

### 4.F Not this task: the Flash-Next gap to Strata (for the record, since the user raised it)

Strata on the X99 today: 60-66 t/s at 130k context, 1,180 t/s prefill; the fork: ~50-58 t/s short prompts, ~330 t/s
prefill. What Strata has that the fork does not, on Flash-Next: 8,192-token chunks borrowed from the cache, MMQ in
place on the pool + FP16 tensor-core projections, the Volta prompt-attention kernel (+10-15 %), the 2026-10-07 V100
decode kernels (22.8 -> 21.2 ms GPU per window), KV streaming at 262k, `--spec 4 --spec-min-p 0.5` + prompt lookup,
exchange rotation (+8 % in one A/B), `--parallel`. A separate follow-up lane (#156's successor), measured one item at a
time as #154 did.

## 5. Measure first (before any build; all but M0 need the X99's GPU = the user's serve window)

| # | Measurement | Why | Cost |
|---|---|---|---|
| M0 | per-socket DRAM bandwidth on the X99: a STREAM-like read test pinned to socket 0 cores, then socket 1, then all 40 threads (CPU only, ~1 min; perturbs Strata briefly) | decides 4.E.1 and the CPU term of 3.1 | minutes, user's OK to run beside Strata |
| M1 | **Maya on the X99 with our GSQ file** (4.C): `--bench`, `--calibrate`; decode / prefill / VRAM split / hit rate / CPU lanes | the teacher's number on our box; the reference for route A | 1-2 h incl. build; V100 free |
| M2 | **MiMo-V2.6 on the fork's current image** (1300d2bef-156p5, X99 config 56108195676 + `--moe-cache auto`, `LLAMA_MOE_DOORBELL=1`, `GGML_SCHED_PREFILL_STREAM=1`, `-t 40`, `-ub 4096`): decode, hit rate, executor counters; prefill at 4k/16k | the fork's machinery on a GLM-class model (3.75 GB/token) without the merge; falsifier of 3.1 (must beat 2x 8.4 t/s) | 30-60 min; V100 free |
| M3 | **upstream master rebuilt** (4.D): decode at `-t 1/14/40`, `--moe-cache-mib` on/off, prefill at `-ub 4096/8192` | today's upstream baseline; the ggml GPU floor; the PCIe-upload cache on 10 MB experts | 1 h; V100 free |
| M4 | GLM routing profile (fork `LLAMA_EXPERT_PROFILE` after the merge, or Maya's `expert_counts.txt` from M1) | hit rate per slot count; 4.E.3; the warm-start prior | rides on M1 / route A |

Decision rule after M1-M3: if Maya on the X99 lands at >= 2x what route A's projection allows for (i.e. > 50 t/s on one
V100), section 3 is wrong and the standalone option gets re-opened with Maya's numbers as the spec; otherwise route A.

## 6. Recommendation and the picks needed from the user

Recommendation: **C + A**: run Maya on the X99 as the reference and as an interim GLM serve (M1), run M2/M3 in the
same window, then route A (the #67 merge taking upstream's glm5-next + MTP, the fork's cache + doorbell on top, the
MTP block spliced into our file), then 4.E.1 / 4.E.2 first among the levers. Option B (from scratch) is rejected on
the physics of section 3 and Maya's measured 17-20 t/s; it would cost months to arrive at the same band.

Picks:

1. The route: A (merge + fork machinery), B (standalone engine), or C only (serve GLM with Maya, keep the fork for
   Flash-Next and the fleet).
2. The measurement window on the X99 (Strata must stop for M1-M3; M0 can run beside it with your OK).
3. For route A: the cache collision at the merge (keep the fork's, drop/rename upstream's) and the MTP-block source
   (splice Maya-M, convert from FP8, or the head-file route).
4. Whether the carrier's second V100 is worth chasing (section 3.3 moves the ceiling more than any item in 4.E).

## 7. Sources

- This box: `/mnt/models-b/GLM-5.3-flash/*.gguf` (header parsed 2026-10-08); `../llama.cpp-work/pr27773-glm53.diff`
  (the PR as of 2026-09-27); `upstream/master` de7fa0a3c (fetched 2026-10-08, shallow).
- X99 (ssh 192.168.68.88): `nvidia-smi`, `lscpu`, `df`, `docker logs strata`, `docker inspect/logs llama-cpp-server`,
  `services/strata-v100/{dockerfile,docker-compose.yml,strata-data/config/*.json,strata-data/mtp/*}`.
- Strata: github.com/Niko1221/Strata @ fb58e0d (README, MODELS.md, HOW_IT_WORKS.md, DETAILS.md, NVIDIA_V100.md,
  bench/results/2026-10-07-v100-decode-kernels, docs/{DISJOINT_EXPERT_CACHE,EXCHANGE_ROTATION,VRAM_ELASTIC,BATCHED_DMA}.md),
  PRs #1315, #1420, #1476, issue #1501, #310.
- Project Maya: github.com/mw00/project-maya @ 746ee3f (README, CHANGELOG v1.0.0-v1.0.16, docs/GLM5-FLASH.md,
  bench/results/{2026-10-05-glm-single-gpu,2026-10-06-glm-spec}/README.md, bench/results/MAYA-S.md, PR #12,
  tools/maya_quant/{mtp_gguf,splice,quantize}.py); huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF.
- Upstream llama.cpp: PR #27773 (merged 2026-09-30), #29928 (GLM5Next MTP, merged 2026-10-07), #27917 (superseded
  draft: acceptance 74.5 %, mean 4.13), #29887 + #30112 (MoE cache), #29761 (Qwen4Exp MTP), #30042, #30097.
- Fork: docs/strata-port-plan.md (#154), docs/strata-followups-plan.md (#156), docs/moe-cache-plan.md (#151),
  docs/env-gates.md, TASKS.md #152 / #154 / #155 / #156 / #159-#162, the upstream-merge skill (#67),
  `src/llama-graph.cpp` 2064-2150, `src/llama-moe-doorbell.cpp` 100-150, `src/llama-moe-cache.cpp` 12-180,
  `src/llama-context.cpp` 2915-2924.

## 8. Execution plan (TASKS #164, filed 2026-10-09): the lean route under a no-regression contract

User (2026-10-09): "35 t/s for GLM I'm happy but still I leave room for improvements"; "why so many measurements?";
"yes, file task for this new proposal, make sure we do not have regressions since I already like very much the progress
and the current version of the fork". The proxies M2 / M3 are dropped: the merge is needed no matter what they say, and
the first GLM gate on the fork (S6) measures GLM itself. M1 (Maya on the X99) stays optional in section 5.

### 8.1 Target and the ceiling ladder

MTP decode of GLM-5.3-Flash GSQ-RCO 3.5bit on the X99, one sequence: **35 t/s**. The rungs (section 3 and the 2026-10-08
chat): one V100 with the fork's cache + doorbell + 40 threads 20-30 t/s (Maya's 17-20 is the anchor); + two memory
domains 35-50 (M0 decides, 8.5); + the carrier's second V100 40-60; + the third 50-70 (GPU-bound, the regime of the
user's Qwen3.8-27B serve at 60 t/s peak); a native engine's captured graphs would add +20-40 % only after that.

### 8.2 The protected baseline (what must not regress; measured against, never overwritten)

- Image `1300d2bef-156p5` (`:latest` on the X99; `-kepler` on the K80 box), kept as the rollback tag everywhere.
- The saved wizard configs in use: Flash-Next 55366197782 (~55 ms per MTP step on short prompts, -19 % at 28k-95k,
  ~330 t/s prefill, texts coherent), MiMo 56108195676 (8.4 t/s, coherent), the user's Qwen3.8-27B MTP serve (60 t/s
  peak, recorded by the user).
- The loopback byte-identity references `c80261ff` (default stack) and `2265c9e7` (LP); deployed RPC workers keep
  connecting (the op-set fingerprint); the wizard catalog (`gen-wizard-flags.py --check` clean); the PPL family
  3.7669-3.7950; the K80 Kepler battery (docs/moe-cache-plan.md 12.12).

### 8.3 Steps

- **S0 (user):** commit the current tree - `src/llama-batch.{cpp,h}`, `src/llama-memory-hybrid-idx.cpp` (the #158 fix),
  the skills and docs are uncommitted - and tag it `pre-164`. The merge needs a clean baseline to diff and to roll back to.
- **S1:** M0, the per-socket DRAM bandwidth probe (`X99:~/bench164/membw`, CPU only, run beside Strata): result in 8.5.
- **S2:** `git fetch --unshallow upstream`; worktree `llama.cpp-work/164` (the official working copy is not touched until
  the ladder is green, as #156 did); merge `upstream/master` per the upstream-merge skill. Decisions recorded now: keep
  the fork's `src/llama-moe-cache.{h,cpp}` and the doorbell (misses computed from DRAM), rename or drop upstream's
  #29887 / #30112 files and `--moe-cache-mib`; keep the fork's head-file MTP (#143) as the default behavior of every
  saved Flash-Next config (upstream's in-GGUF qwen4exp MTP, #29761, may coexist, off by default); re-apply the fork's
  qwen4exp deltas (#156 block-level QSA, #158 one conversation per ubatch) and the name-tag contract; the RPC proto
  ladder stays >= upstream's.
- **S3:** the regression ladder R0-R6 (8.4) on the merged tree **before any GLM code**.
- **S4:** GLM enablement: `LLM_ARCH_GLM5_NEXT` in the large-graph list; the SwiGLU clamp order in the doorbell derived
  from the graph op instead of the arch (`llama-moe-doorbell.cpp:124`) with a `test-moe-doorbell` case at GLM shapes
  (n_embd 4096, n_ff 2048, k 8, Q3_K + Q2_K) bit-exact against ggml's CPU chain; env-gates rows; a wizard model entry
  (`-ncmoe 42 --moe-cache auto`, doorbell + stream ring on, `-ub 4096 -b 4096 -t 40 -ctk/-ctv q8_0`); the GSQ card's
  F32-MMF question checked on the V100 path.
- **S5:** the MTP block into our GGUF: splice Maya-M's `blk.45.*` with gguf-py on the coordinator's `/mnt/models-b`
  (1.3 TB free; the X99 has 50 GB); alternatives: quantize the NextN layer from the FP8 release, or the head-file route.
- **S6:** GLM gates on the X99 = the first real GLM measurement: load; coherence READS; KLD at `-ub 4` cache vs CPU chain
  (the ~0.02 float-order class); plain / cache / cache + doorbell at `-t 40`; MTP n-max 3; prefill at 4k / 16k prompts at
  `-ub 4096` and `8192`; a 3,000-token stress; the counters (hit rate, misses per layer, executor ms).
- **S7:** the levers by measured value: the NUMA-aware executor + `--numa distribute` (only if 8.5 says two domains);
  wider prefill ubatches with lean MoE intermediates (needs #160's computed reserve); per-layer budget by routing
  share; a prior-ranked static fill.
- **S8:** roll on a pinned tag; `:latest` re-pointed only after R0-R6 and S6 are green and the user says so; the rollback
  tag stays on the X99, the K80 box and the registry.

### 8.4 The regression ladder (any failure = stop; the production tag stays)

| Gate | What | Pass rule |
|---|---|---|
| R0 | `build-cpu` (+tests), `build-cuda75`, the Kepler build | clean; feature strings `WIRE_Q8`, `EXPERT_DEFER`, `BCAST_FUSE` present |
| R1 | unit tests incl. `test-moe-doorbell` | all pass, doorbell cases bit-identical |
| R2 | loopback byte-identity; a merged-tree client against the DEPLOYED worker image | `c80261ff` 6/6 both |
| R3 | Flash-Next production shape A/B, old image vs merged image (config 55366197782; arms old/new/new/old; three 256-token prompts + the 3.7k and 15.9k prefills; the `exp-final154b.sh` protocol) | ms per verify step and prefill t/s within +-3 %; KLD vs the old image mean <= ~0.02 and same top >= 95 %; decode probes 17/17; texts READ coherent; hit rate unchanged |
| R4 | MiMo 56108195676 | loads, coherent, t/s within +-5 % |
| R5 | launcher / wizard / router / `/fleet` endpoints, saved configs, catalog | smoke clean; `gen-wizard-flags.py --check` clean; configs load unchanged |
| R6 | the K80 image + the Kepler battery (12.12 protocol) | passes |
| R7 | only once a second V100 is back: the 2-GPU Flash-Next layer split and the Qwen3.8-27B MTP config | t/s within noise |

### 8.5 M0 result (2026-10-09, X99, beside the running Strata serve)

Probe: `X99:~/bench164/membw.c` (pthreads, each thread fills then reads its own 256 MiB buffer six times, memory barriers
around the timed loop, threads pinned with `pthread_setaffinity_np`; `gcc -O2 -march=native`); aggregate = total bytes /
the slowest thread's best pass. Run 17:12 X99 clock with Strata serving (53 threads of its own, mostly idle), so these
are floors, not ceilings. The first run (no barriers) reported 1e8 GB/s: the compiler folded the loop; discarded.

| CPU set | threads | GB/s |
|---|---|---|
| one core (cpu 0) | 1 | 10.2 |
| socket 0 physical cores (0-13) | 14 | 50.9 / 50.6 (two runs) |
| socket 1 physical cores (14-27) | 14 | 50.5 / 50.7 |
| socket 0 with its HT siblings (0-13, 28-41) | 28 | 50.4 |
| socket 1 with its HT siblings (14-27, 42-55) | 28 | 50.4 |
| both sockets, physical cores (0-27) | 28 | 61.2 |
| both sockets, the production shape (0-39) | 40 | **83.9** |
| every thread (0-55), 128 MiB each | 56 | 60.7 |

Reading: **the two sockets measure identically (50.5-50.9 GB/s each) and together reach 61-84, not 100+.** If all the
DIMMs sat on one socket, the other socket would read through QPI and measure far lower; it does not. So the BIOS
interleaves memory across both sockets (one NUMA node, half of every socket's traffic crosses QPI), which is exactly what
caps a socket at ~51 instead of the ~70 a 4-channel DDR4-2400 socket does locally, and the aggregate at 61-84 instead of
~130. ggml's measured 59 GB/s wall at 40 threads (#154) sits in the same band. **The NUMA lever exists**: with node
interleaving off in the BIOS (two NUMA nodes exposed) and the executor placing each layer's experts and the threads
that compute them on the same socket (expert halves per socket, first-touch from the owning threads, `--numa` for the
pool), the CPU side could approach ~2x the bandwidth: misses 18-27 ms -> ~10-14 ms per plain token, the rung that reads
35-50 t/s on one V100. It costs a BIOS change on the X99 (user) and the S7 executor work; it does not change any
default until measured. Recorded in TASKS #164.
