# GLM-5.3-Flash on the fork: implementation document (TASKS #164)

Status: **2026-10-10 - ROUTE P PICKED by the user ("way 2 port, only one or two files copy"; vocab gated to GLM-5.3, memory as a
separate copy, MTP block from Maya-M). S4a DONE: R0 (CPU all targets + the V100 and Kepler images), R1, R2 (sha 14dfebb9 6/6) and R6 (Kepler battery: floor
= reference run digit for digit, decode probes byte-identical 17/17 and 34/34) are GREEN; the real GGUF loads and
decodes on the CPU; image `feeca5c58-164p1` is on the X99 with the R3/S6 scripts and the 4.95 GB MTP head file. R3, R4,
R5 and S6 need the X99's V100 = the user's window (Strata serves there); nothing rolled (section 5). Before: ANALYSIS DONE after the S2 trial merge; route P recommended.**
Companion: docs/glm53-flash-strata-plan.md (the analysis, the ceiling ladder, the regression contract in section 8).
Written per the implementation-document rule before any code. Worktree `llama.cpp-work/164` (branch `164-merge`,
commit feeca5c58 = HEAD d6c02899a + the uncommitted #158 src snapshot, tag `pre-164-snapshot`) is clean; the trial
merge was aborted after the inventory was taken.

## 0. TL;DR and the decision

The filed plan (S2) merges upstream master before any GLM work. The trial merge measured what that costs:

| | Route M: merge upstream master | Route P: port glm5-next onto the fork |
|---|---|---|
| What moves | 1,359 upstream commits since the base 9b2a08881 (2026-07-30) against 854 fork commits; 2,291 files differ between the trees | one new model file (1,090 lines, adapted), one copied memory class (~1,200 lines, renamed), ~60 lines of additive, arch-guarded hunks in 12 shared files |
| Conflicts | **74 files, ~470 conflict hunks**: `qwen4exp.cpp` 60, `ggml-rpc.cpp` 45, `speculative.cpp` 27, hybrid-idx 37, `dflash.cpp` 24, `deepseek4.cpp` 22, `llama-context.cpp` 20, `server-context.cpp` 17, `llama-model.cpp` 16, ... (section 1) | none: no merge |
| Lands on the protected paths | yes, all of them: the Flash-Next graph, the MTP head-file drafter, the RPC wire protocol, the server/router/wizard, the cache (upstream ships a same-named `llama-moe-cache`) | no: the Flash-Next graph, memory, spec, RPC, server and cache files are not edited |
| Dependencies the fork lacks for GLM | n/a | **none that need kernels**: the delta-net base is byte-identical to upstream's, `ggml_gated_delta_net` already takes KDA's per-channel gate, no missing ggml op (section 2.3) |
| Effort to a measured GLM serve | 3-5 sessions of weaving + the full R0-R7 ladder, then the GLM work | ~1 session adaptation + build, 1 X99 window for the gates, 0.5 session for the MTP splice |
| Regression risk | the whole surface of #164's contract | the vocab hunk (2.2, must be gated) and ~10 arch-guarded lines |
| What it does not give | - | upstream's newer kernels/server/spec, upstream's in-GGUF Flash-Next MTP, future mergeability (unchanged: #67 stays due, on its own ladder) |

**Recommendation: route P now, route M later as #67 on its own ladder, decoupled from the GLM goal.** The user's
priority is no regressions; P keeps the production tree's code paths untouched and puts GLM on the fork in one
session of adaptation. The merge is still needed one day; doing it first makes the 35 t/s target hostage to a
470-hunk weave over exactly the files the contract protects.

Also done today (S1, S3 prep): M0 (plan 8.5); the loopback vehicle regenerated and the byte-identity reference
re-established with the production tree (section 3): **sha `14dfebb9`, stable 6/6** (the old `c80261ff` belonged to a
vehicle that was deleted on 2026-10-02 and cannot be reproduced).

## 1. The trial merge, measured (route M facts)

Merge base `9b2a08881` (upstream 2026-07-30 "CUDA: add Q2_0 support", the parent of the fork's last merge 52be8d1d6).
The clone was shallow; `git fetch --unshallow upstream master` fixed it (upstream/master = aa94f2086, 2026-10-10).
`git merge --no-commit --no-ff upstream/master` in the worktree: 127 files auto-merged, 74 conflicted, then aborted.
Files: `llama.cpp-work/164-conflicts.txt`, `164-conflict-hunks.txt`, `164-trial-merge.log`.

| Conflicted file | hunks | class | fork lines since base | upstream lines since base | what collides |
|---|---|---|---|---|---|
| `src/models/qwen4exp.cpp` | 60 | add/add | 1,463 (port of PR 27742) + 521/115 on top (#143 MTP head, rs_rollback, #156 block QSA, #158) | 1,461 (merged PR 27742, #27880 splits, #28023 indexer slices, #28136 PLE direct reads, #28901 hc ops, #29761 in-GGUF MTP, #30017/#30097 nextn helpers) | the production Flash-Next graph |
| `ggml/src/ggml-rpc/ggml-rpc.cpp` (+ `transport.cpp` 2, `ggml-rpc.h` 1) | 45 | content | +552 (proto 4.x ladder, W2W pulls, wire Q8/F16, op-set fingerprint) | +1,488 (transport rewrite) | the fleet's wire protocol; deployed workers (2026-08-19 image) must keep connecting |
| `common/speculative.cpp` (+ `.h` 2, `sampling.cpp` 4) | 27 | content | +865 (MTP head file, n-max/p-min, NO_PAD, timing, rs_rollback hooks) | +1,012 (#27694 probabilistic MTP sampling, n-gram fixes) | the production MTP path |
| `src/llama-memory-hybrid-idx.cpp` / `.h` | 26 / 11 | add/add | 508 / 163 (port) + 47 (#156/#158) | 981 / 235 (merged PR + #27941 + #28330 + the GLM k-pool + #30042) | Flash-Next's memory |
| `src/models/dflash.cpp` | 24 | content | +615 | +798 | the DFlash drafter |
| `src/models/deepseek4.cpp` | 22 | content | +565 (DSpark absorb 2a65a7c58) | +608 | V4 production |
| `src/llama-context.cpp` (+ `.h` 2) | 20 | content | +395 (cache/doorbell lifecycle, decode-graph cache, rollback, profiler) | +958 | everything |
| `tools/server/server-context.cpp` (+ `server-models.cpp` 6, `server.cpp` 1, `server-models.h` 2) | 17 | content | +1,103 / +703 (router, wizard, fleet endpoints, head-file classifier) | +2,565 / +1,160 (server refactor) | the launcher/wizard/router |
| `src/llama-model.cpp` (+ `.h` 3, `-loader` 3, `-saver` 3) | 16 | content | +198 (split policies, head-file MTP ctx type, mmap advice) | +897 | load paths |
| `src/llama-kv-cache.cpp` (+ `.h` 3, `kv-cells.h` 1) | 11 | content | +204 | +797 (refactor) | all KV models |
| `src/models/models.h`, `llama-arch.cpp/.h` | 10, 9+4 | content | +279, +80/+45 (QWEN4EXP, LP tags, rollback list) | +718, +268 | registries |
| `conversion/qwen4exp.py` (+ `deepseek.py` 7, `qwen.py` 4, `__init__` 2, `gguf-py` 6+3+1) | 10 | add/add + content | +80 (`--mtp` head export) | reorganized package | conversion only |
| `ggml/src/ggml-backend-meta.cpp` | 9 | content | +629 (the fork's meta backend on upstream's #19378 base) | +403 | the fleet EP path |
| `ggml/src/ggml-backend.cpp` | 8 | content | +303 (stream ring, graph-inputs capacity) | +598 | scheduler |
| `src/llama-quant.cpp` | 7 | content | +110 | +260 | quantize only |
| `ggml/src/ggml-cuda/mmvq.cu` 5, `fattn.cu` 2, `fattn-mma-f16.cuh` 1, `ggml-cuda.cu` 2, `allreduce.cu` 2 | 12 | content | #153 T1/T3 Volta routes, mmsmt, fattn-volta-small, the #151 sentinel row | mmvq/fattn rewrites | V100 kernels |
| `src/llama-moe-cache.cpp` / `.h` | 2 / 2 | add/add | 494 (#151: slot pools, CPU misses, doorbell hooks) | 639 (#29887: LRU, misses uploaded to the GPU; #30112 multi-GPU banks) | same file and class name, opposite miss strategy |
| `src/llama-mmap.cpp` 2, `llama-ext.h` 2, `llama-graph.cpp` 6, `llama-graph.h` 1, `llama-hparams.h/.cpp` 3+1, `llama-sampler` 1, `llama-adapter` 1, `llama-memory-recurrent` 1, `hy-v3.cpp` 1, `qwen35.cpp` 1, `include/llama.h` 1, tests 2, `src/CMakeLists.txt` 2, `common/arg.cpp` 2, `common/preset.cpp` 2, README 1 | ~30 | content | small | small | - |
| `tools/ui/...` 7 files + 4 modify/delete (`ModelsSelectorOption.svelte`, `routes.ts`, `ui.ts`, `stores/models.svelte.ts` deleted upstream, modified by the fork) | ~11 | content + modify/delete | wizard/model-loading tweaks | UI restructure | the web UI build |

Resolution rules if M is taken (recorded for #67, not executed now): (a) add/add files that are the fork's port of a
PR upstream later merged (`qwen4exp.cpp`, hybrid-idx, `conversion/qwen4exp.py`): take upstream's file, re-express the
fork's deltas (`git diff f536168fb HEAD -- <file>`: +521/-115, +47, +80 lines); (b) the cache: rename the fork's class
and files (`llama_moe_cache` -> `llama_moe_slot_cache`, `src/llama-moe-slot-cache.*`), keep upstream's with
`--moe-cache-mib`, add a mutual-exclusion guard (ours set => theirs off); (c) RPC: the fork's command ladder and
fingerprint re-woven onto upstream's transport, then R2 against the deployed worker image; (d) server: the fork's
endpoints and the `.nextn.` classifier onto upstream's refactor; (e) spec: the head-file drafter and NO_PAD onto
upstream's rewrite; (f) models/arch: upstream's, re-apply the LP lambda (hy-v3), the DSpark deltas (deepseek4), the
QWEN4EXP registry lines and the rollback list; (g) CUDA: the fork's Volta kernels on upstream's mmvq/fattn; (h) UI:
upstream's files, the fork's wizard tweaks re-applied where the deleted files were replaced. Then R0-R7. Estimate 3-5
sessions before any GLM line.

## 2. Route P: the GLM port design

### 2.1 Scope

In: text inference of `glm5-next` on the fork with the MoE cache, the doorbell, the stream ring and `--spec-type
draft-mtp` once the NextN block is spliced in (2.6). Out, for now: the vision tower (the fork's July-era mtmd would
need upstream's glm4v changes, ~250 lines in `tools/mtmd`; a later step), `llama-quant` protections (quantizing only),
the converter and gguf-py constants (the GGUF exists; the splice copies tensor info verbatim), Kimi-K3 (glm5-next has
its own `build_kda_layer`; `kimi-k3.cpp` is not a dependency), GLM on the RPC fleet (no new ggml ops, so nothing to
refuse; not a goal).

### 2.2 Files and hunks (the whole surface)

| File | Change | Lines | Shared with production? |
|---|---|---|---|
| `src/models/glm5-next.cpp` | NEW: upstream's file at aa94f2086 adapted per 2.3 | ~1,090 | no |
| `src/llama-memory-hybrid-kpool.{h,cpp}` | NEW: copy of upstream's `llama-memory-hybrid-idx.{h,cpp}` with the classes renamed `llama_memory_hybrid_kpool` / `_context` (2.4) | ~1,216 | no (the fork's `llama_memory_hybrid_idx` stays byte-identical) |
| `src/models/models.h` | `struct llama_model_glm5_next` declaration (upstream's, 70 lines) | +70 | additive |
| `src/llama-arch.h/.cpp` | `LLM_ARCH_GLM5_NEXT`; KV keys `attention.indexer.kpool`, `.kpool_select_tail`, `kda.gate_lower_bound`; tensors `indexer_compressor_gate` (MUL_MAT), `indexer_compressor_ape` (ADD); the arch in the three case lists upstream has it in (1147 / 1178 / 1235: recurrent, hybrid, ...); `llm_arch_supports_rs_rollback` | +~25 | additive (new enum values at the end) |
| `src/llama-hparams.h` | `indexer_kpool`, `indexer_kpool_select_tail`, `kda_gate_lower_bound` | +3 | additive |
| `src/llama-model.h/.cpp` | factory case; the memory-creation case (a `llama_memory_hybrid_kpool`); `nextn_flags()` helper (#30097, 21+7 lines) | +~35 | additive |
| `src/llama-graph.h` | the nextn row-cropping helpers (#30017, 10 lines) | +10 | additive |
| `src/llama-graph.cpp` | `LLM_ARCH_GLM5_NEXT` added to the two SwiGLU clamp-order checks (`build_ffn` 1840-class, `build_moe_ffn` 2234-class: the DeepSeek-V4 order `silu(min(gate,limit)) * clamp(up)`) | 2 lines | **arch-guarded**: other archs take the same branch as before |
| `src/llama-context.cpp` | `output_reorder` arch check (+1); re-reserve the sched when the nextn extraction flags change (#30020, +5); the large-graph list (+1) | +7 | the +5 is generic: review it; the rest arch-guarded |
| `src/llama-memory-recurrent.cpp` | tolerate a partial `seq_rm` when the context holds no recurrent layers (#29928, +4; the MTP draft context) | +4 | **generic**: review + R3 |
| `src/llama-kv-cache.cpp/.h`, `src/llama-kv-cells.h` | accessors `get_stream`, `get_k_storage`, `seq_pos_get` | +22 | additive |
| `src/llama-vocab.cpp` | upstream gives `glm4` and `glm5` pre-tokenizers `ignore_merges = true` (digit runs grouped by 3, Maya's #27 finding) | +6 | **changes GLM-4/4.5/5.2 tokenization** (`glm-dsa` uses pre `glm4`): gate as a GLM5_NEXT-only branch (`tokenizer_pre == "glm5"`, or `glm4` only when the arch is glm5-next) unless the user wants the upstream fix for GLM-5.2 too - a tokenizer A/B on a numeric prompt decides (2.7) |
| `src/llama-moe-doorbell.cpp:124` | `gate_clamp_first` for GLM5_NEXT (better: derive it from the same predicate `build_moe_ffn` uses) | 1-3 | arch-guarded |
| `src/llama-context.cpp:2915` `graph_max_nodes` | GLM5_NEXT in the list | +1 | arch-guarded |
| `src/CMakeLists.txt`, `tests/test-llama-archs.cpp` | the two new sources; the arch in the test | +3 | - |

Total shared-file surface: ~80 lines, of which ~15 are not behind an arch check (the +5 re-reserve, the +4 seq_rm
tolerance, the +6 vocab). Those three get a line each in the R3/R4 gate list.

### 2.3 Adapting `glm5-next.cpp` to the fork's helper API (what differs, verified)

| Upstream call in glm5-next.cpp | Fork status | Adaptation |
|---|---|---|
| `build_attn_mha(q, k, v, kq_b, mask, sinks, v_mla, n_kv_max, kq_scale, il)` (line 1083: `n_kv_max = inp_kpool->n_sel`) | fork's signature has no `n_kv_max` (`ggml_flash_attn_ext_set_n_kv_max` is a newer ggml API) | drop the argument: attention runs the full masked KV (correct; slower at long context - the same class as the fork's pre-#156 QSA mask; measured at S6 at 32k/64k; revisit with #156's gather work) |
| `build_recurrent_attn(inp_rs, ssm_states_all, q, k, v, g1, beta, state, il)` | `llm_build_delta_net_base::build_recurrent_attn` **identical** in both trees (`delta-net-base.cpp` has no diff) | none; the GLM graph class derives from `llm_build_delta_net_base` as upstream's does |
| `ggml_gated_delta_net` with `g : [S_v, H_v, n_tokens, n_seqs]` (KDA per-channel gate) | the fork's op declares the KDA form; the CUDA kernel file has no upstream change since the base | none |
| `build_gdn_l2_norm(ctx0, Q, eps)` | not in the fork | 5-line static helper in glm5-next.cpp (`ggml_l2_norm` per head, as the fork's GDN models do) |
| `build_hc_pre/post/sinkhorn/mean` | defined inside upstream's glm5-next.cpp with ops the fork has (no `ggml_dsv4_hc_*` fused op needed) | copied as is |
| `build_rs(inp_rs, s, size, n_seqs)` | same overload | none |
| `build_moe_ffn(cur, gate_inp, up, gate, down, exp_probs_b, n_expert, n_used, LLM_FFN_SILU, norm, scale, gating_func, il)` | same overload; the fork's adds the cache/doorbell branches internally | none; the clamp order via 2.2 |
| `build_ffn(...)` with the shared-expert clamp | the fork clamps with `ggml_clamp` + `ggml_swiglu_split` (no fused `ggml_swiglu_clamp`) | none beyond 2.2's arch check |
| `build_inp_mem_hybrid_k()`, `build_inp_out_ids()`, `build_norm`, `build_lora_mm`, `cb()` | present | none |
| `hparams.n_ff_exp(il)` | the fork has the scalar `n_ff_exp` (our GGUF stores a scalar 2048) | `n_ff_exp` |
| `nextn_flags(ml)`, nextn row-cropping helpers | not in the fork | ported (2.2) |
| `llama_memory_hybrid_idx_context` / `mctx_hyb->get_kpool_access/get_n_kpool/get_n_kpool_new`, `llm_graph_input_kpool` | the kpool API lives in upstream's hybrid-idx | the renamed copy (2.4); the nested input class stays in glm5-next.cpp |
| `LLM_GRAPH_TYPE_DECODER_MTP` `graph_mtp` (#29928) | the fork drives in-GGUF MTP through a draft context of type MTP (`common_speculative_impl_draft_mtp`, hy3/V4 style) | kept; needs the +4 recurrent tolerance and the rollback list entry; gated at S6 with the spliced block |
| `[TAG_RECURRENT_ROLLBACK_SPLITS]` (the last K_rs tokens share one ubatch) | the fork's rs_rollback (#143) has the same contract for qwen4exp | add GLM5_NEXT to `llm_arch_supports_rs_rollback` |

Rule for every adaptation: the fork's helper is called with the fork's signature and nothing in the fork's helper
bodies changes. Where upstream's helper did more (n_kv_max), the loss is performance, not correctness, and it is
measured at S6.

### 2.4 The memory class: copy, not extend (decision, with the alternative)

The fork's `llama_memory_hybrid_idx` is the port of PR 27742 plus #156 (block-level QSA selection, gather) and #158
(one conversation per ubatch, per-conversation selection map): production Flash-Next code. Upstream's version carries
the k-pool indexer (gather_key_gate / gather_pooled / scatter_pooled / kpool_access / kpool_build_state /
mem_idx_stale_*) and lacks the fork's additions. Two options:

- **Copy (recommended):** `src/llama-memory-hybrid-kpool.{h,cpp}` = upstream's file, classes renamed, used only by
  glm5-next. Zero lines change in the fork's class; R3 cannot regress through the memory. Cost: ~1,200 duplicated lines
  until #67 unifies them.
- Extend: port the kpool methods into the fork's class under `indexer_kpool > 0` guards. Less duplication, but the
  idx-cache row layout (key | gate | pooled) and `apply/seq_rm` paths are shared with Flash-Next, so every guard is a
  regression surface. Rejected for this round.

### 2.5 The MoE cache and the doorbell on GLM (data layouts, budgets, invariants)

- Eligibility: `ffn_{up,gate,down}_exps` host-resident (`-ncmoe 42`, or `-cmoe`), `ne[2] == 288`, the router on a
  device buffer; the cache allocates per-layer slot pools of the layer's expert byte size: Q3_K layers 10.81 MB per
  slot (gate+up 2 x 4096x2048 + down), Q2_K layers ~8.3 MB, the Q4_K layer ~13 MB. Budget `--moe-cache auto` = free
  VRAM after the reserve, split evenly over the 42 layers: ~19 GiB -> ~45 slots per layer (15.6 % of 288); #164 E.3
  (per-layer share) and #160 (computed reserve) come after S6.
- Doorbell: `n_used() == 8`, `max_tokens()` = `LLAMA_MOE_CACHE_MAX_BATCH` (8); mailbox slot = rows `T x 4096 f32`
  (128 KB) + ids `T x 8` + weights `T x 8` + partial `T x 4096 f32`; 42 slots ~ 11 MiB pinned. The executor's
  activation must equal the graph's CPU chain bit for bit: `silu(min(gate, limit)) * clamp(up, +-limit)` with
  `limit = swiglu_clamp_exp[il] = 10.0` and the DSV4 order (`gate_clamp_first`); a `test-moe-doorbell` case at GLM
  shapes (n_embd 4096, n_ff 2048, k 8, up/gate Q3_K, down Q3_K and Q2_K) is part of R1. Expert types all have CPU
  `vec_dot` (Q3_K, Q2_K, Q4_K); the quantized activation types follow `vec_dot_type` (Q8_K).
- The router (sigmoid, `exp_probs_b`, renorm, x2.5) and the shared expert stay in the graph on the GPU; the cache sees
  only `selected_experts` and `weights` (unchanged contract).
- `graph_max_nodes`: 45 layers x (KDA ~60 ops / DSA ~90 ops + hc ~40 + MoE ~25 + the cache's dual chain) > the 8x
  default; GLM5_NEXT joins the large-graph list (as MIMO2 did after the #152 abort).
- KV: MLA latent cache (K-only, `n_embd_head_k_mla` 512 per token per DSA layer) + the kpool indexer cache (key |
  gate | pooled rows) + KDA conv/recurrent states (34 layers x [4 x 8192 + 64 x 128 x 128] f32); `-ctk q8_0` applies
  to the latent cache as in the user's upstream run.

### 2.6 The NextN (MTP) block for our GGUF (S5)

Upstream's `graph_mtp` reads `blk.45.*` from the trunk GGUF (`nextn_flags`: `eh_proj`, `enorm`, `hnorm` required when
MTP is on; `embed_tokens`, `shared_head_head/norm` optional). Our file has no block 45. Recipe (gguf-py, on the
coordinator's `/mnt/models-b`, 1.3 TB free): read our 137 GB file and Maya-M's shards; write a new file with every
tensor of ours copied byte for byte plus Maya-M's `blk.45.*` tensors (its NextN block: Q3_K gate/up, Q4_K down,
Q6_K/Q8_0 attention and norms, ~5-6 GB) appended, `glm5-next.block_count` left at 45 and
`glm5-next.nextn_predict_layers = 1` added; the vision mmproj untouched. Maya's `tools/maya_quant/splice.py` is the
pattern (it replaces tensors; ours appends). Alternatives: quantize layer 45 from the FP8 release (~8 GB of shards,
upstream's converter), or extend the fork's head-file route (#143) to glm5-next (more code). Then
`--spec-type draft-mtp --spec-draft-n-max 3`; acceptance is measured, not assumed (upstream saw 74.5 % with a Q4
block on a different quant).

### 2.7 Gates for route P (the subset of plan 8.4 plus the GLM-specific ones)

| Gate | What | Pass rule |
|---|---|---|
| R0 | `build-cpu` (+tests) and `build-cuda75` in `llama-devcuda` from `/work/164`; the Kepler build | clean; feature strings present |
| R1 | unit tests; `test-moe-doorbell` + the new GLM-shape case | all pass, bit-identical |
| R2 | the off-only loopback leg on the regenerated vehicle (section 3) | **sha `14dfebb9` 6/6** (route P changes no RPC/meta line, so byte-identity is expected, not merely t/s parity) |
| R3 | Flash-Next production shape A/B old image vs 164 image (config 55366197782, interleaved arms, 3 prompts + the 3.7k/15.9k prefills) | with route P: **greedy texts IDENTICAL** and ms/step + prefill within noise; the three generic hunks (2.2) are the only way this can move |
| R3b | GLM-5.2 (`glm-dsa`) tokenizer A/B on numeric prompts, old vs new build | identical token ids unless the user opts into upstream's glm4 fix |
| R4 | MiMo 56108195676 | loads, coherent, t/s within +-5 % |
| R5 | wizard/launcher/router smoke; `gen-wizard-flags.py --check`; the GLM model entry loads | clean |
| R6 | K80 image + the Kepler battery | passes |
| S6 (GLM) | load (memory sizes logged), coherence READS on 6 probes, KLD at `-ub 4` cache vs CPU chain (<= ~0.02 mean), plain / cache / cache+doorbell at `-t 40`, MTP n-max 3 with the spliced block, prefill 4k/16k at `-ub 4096` and `8192`, 3,000-token stress, counters | numbers recorded against the 7.15 t/s upstream baseline and Maya's 17-20 |

### 2.8 Diagnostics plan

Load: `-lv 4` for the loader/cache/doorbell INFO lines (slot counts per layer, pool bytes, executor threads), the
memory breakdown (latent cache, kpool cache, KDA states, compute buffers) to check the ~19 GiB cache estimate.
Decode: `LLAMA_MOE_CACHE_STATS=64` (hit / fills / evict / resident), `LLAMA_MOE_DOORBELL_STATS` (misses per layer,
executor ms, GPU wait), `LLAMA_SPEC_TIMING` for the MTP split, `GGML_CUDA_DISABLE_GRAPHS` A/B. Prefill: `nvidia-smi
dmon` for PCIe RX during a 16k prompt (the 11 GB/s line of plan 3.2), `GGML_SCHED_PREFILL_STREAM` on/off. Quality:
the #151 KLD battery scripts (`llama.cpp-work/151-v100`), the decode probes, texts read. Failure triage: the
`llamacpp-v100-triage` skill; a GLM-specific signature to expect is the k-pool dummy entry changing graph shape
every 4 tokens (upstream notes it builds one dummy entry so the graph does not change shape; verify with the
decode-graph cache counters from #156).

### 2.9 Effort and order (route P)

1. S4a (one session, no GPU): the files of 2.2, the adaptations of 2.3, the memory copy of 2.4, R0, R1, R2.
2. S4b (the X99 window): R3, R3b, R4, R5 on the 164 image; then S6 text-only GLM (plain, cache, doorbell, prefill).
3. S5 (0.5 session, coordinator disk): the splice; S6 MTP leg.
4. S7 levers by measured value (NUMA executor first, M0 says the domains exist; wider prefill ubatches second).
5. S8 roll on a pinned tag; `:latest` only on the user's go. #67 (route M) filed as its own lane with section 1's
   inventory as the starting point.

## 3. The byte-identity reference, re-established (2026-10-10)

- Vehicle: `llama.cpp-work/hy3-trunc5-mtp.gguf` regenerated with `scripts/gguf-truncate.py /mnt/files/hy3-1M-MTP-Q4_K_M.gguf
  -n 5` (78 tensors, 9.76 GiB, `block_count` 5, `nextn_predict_layers` 0); sha256
  `ebd75e985c60585bdeb9675ee07942c84aa77e08e946d1317bdd9312461aa63a`, 10,474,452,448 bytes. The original was deleted
  on 2026-10-02; whether it was byte-identical is unknown.
- Leg: `71-defer-v2-gate-offonly.sh` in `llama-devcuda` with `/work/build-cpu` built from the production working tree
  (HEAD d6c02899a + the #158 snapshot; the binaries were already current): **off sha `14dfebb9`, stable 6/6, 7.81 t/s**
  (`llama.cpp-work/164-r2-ref.log`). The harness prints "FATAL: worker produced no output" before the workers' first
  connection; the leg loaded through the three workers and completed, so the lines are a harness quirk, noted.
- `c80261ff` is retired: it cannot be reproduced without the old file. Every R2 in #164 compares against `14dfebb9`.

## 4. Decisions needed from the user

1. **Route P or route M** (section 0; recommendation P, M later as #67).
2. The vocab hunk: GLM5_NEXT-only (recommended, zero change for GLM-5.2) or upstream's behavior for `glm4` too (then
   R3b documents the change for GLM-5.2).
3. The memory class: copy (recommended) or extend.
4. The MTP source: Maya-M splice (recommended; 116 GB download to the coordinator), FP8 convert, or the head-file route.

## 5. Work log

- 2026-10-10 10:48-11:05: worktree `llama.cpp-work/164` created (branch `164-merge`, snapshot commit feeca5c58, tag
  `pre-164-snapshot`); `git fetch --unshallow upstream master`; trial merge inventory (section 1) and abort; vehicle
  regenerated; `build-cpu` confirmed at the production tree; R2 reference leg (section 3); `llama-devcuda` started
  (it had been down since the host reboot 5 days ago). No file of the official tree changed except this document and
  the ledger.
- 2026-10-10 11:30-13:40 (route P, S4a): branch renamed `164-port`. Copied `src/models/glm5-next.cpp` (upstream aa94f2086)
  and `src/llama-memory-hybrid-idx.{h,cpp}` -> `src/llama-memory-hybrid-kpool.{h,cpp}` (classes renamed). Shared-file
  hunks exactly as 2.2 plus three the build revealed: `LLM_TYPE_320B_A18B`, two `llama_layer` members
  (`indexer_kpool_gate/ape`), `llama_kv_cache::get_n_seq_max()`; `llama-kv-cache` gained `get_stream` (upstream's) and the
  kpool copy rebuilds the ordered (pos, cell) pairs by a scan (the fork's cells keep counts only) and drops a sequence
  with `seq_rm(-1,-1)` where upstream calls `state_clear`. Adaptations in the GLM file: scalar `n_ff_exp`, no `n_kv_max`
  on `build_attn_mha`, the single-width `llm_graph_input_embd_h`, no `load_mtp` switch. Diff: 17 shared files, +246/-9
  lines (models.h 80, llama-model.cpp 68, tests 27). **R0**: `/work/164-build-cpu` all targets clean after 5 passes
  (compile errors were all mine: table commas, the two kv-cache gaps, the enum/members, the embd_h ctor). **R1**:
  `test-moe-doorbell` ALL OK incl. three GLM-type cases (q3_K/q3_K, q2_K/q2_K, q4_K/q3_K at clamp 10, V4 order; 0 to
  1.2e-7 rel; wrong-order control caught 0.27); `test-llama-archs`: every other arch unchanged (OK/SKIP as before),
  glm5-next needed the MoE-only list and now trips the model saver's clamp-array length (fix in progress). **R2**: the
  off-only loopback leg on the 164 bins = **sha 14dfebb9, stable 6/6** (7.12 t/s with the CUDA build competing) =
  byte-identical to the production tree. **Smoke**: the real GSQ GGUF loads on this box (all 1,383 tensors matched,
  64 keys read, kpool 4, KDA gate bound -5) with the CPU backend over mmap; the first run hit its 15-minute timeout
  while the loader was still streaming the 137 GB file through 78 GB of RAM, restarted with 50 minutes. The CUDA
  sm_70 build of the ported tree is compiling (`/work/164-build-cuda75`). Maya-M shard 3 at 9 GB of 20.5 downloaded
  (`/mnt/models-b/maya-m/`); `scripts/gguf-append-block.py` written for the splice (pure python, dry-run first).
- 2026-10-10 ~13:55: **R1 fully GREEN**: `test-llama-archs` passes with glm5-next in the MoE-only list (`moe_mandatory`) and
  the model saver writing the two SwiGLU clamp arrays per layer (`add_kv(..., true)`, plus the two kpool keys) - the
  saver change is tooling/test only (the inference path never calls it); every other arch's row is unchanged.
- 2026-10-10 ~15:05: **GLM smoke PASSED on the coordinator** (`llama-simple -m GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf -n 2 -ngl 0 "Hi"`
  with the 164 CPU build): load 898 s (the mmap populate of 137 GB through 78 GB of RAM, sharing the disk with the
  download), sched reserve 52 ms, 1 prompt token + 2 decoded tokens, 64 s per token (disk-bound), no crash, clean
  teardown. The tokens were `[gMASK]` twice (raw prompt without the chat template; coherence is S6's job on the X99).
  So the loader, the k-pool memory, the KDA / DSA / mHC / MoE graph and the vocab run on the fork. The MTP block goes
  the fork's own way instead of a splice: the spliced 142 GB file would not fit the X99 (50 GB free), while the fork's
  draft-mtp drafter already loads a separate head file (#143; `server-models.cpp:299` classifies it by `.nextn.`
  tensors without `blk.0.*`, `server-context.cpp:2216` creates the MTP draft context on it). `scripts/gguf-mtp-head.py`
  builds that head (~7 GB: Maya-M's `blk.45.*` + the trunk's `token_embd`, `output`, `output_norm`, all trunk keys,
  `nextn_predict_layers = 1`); the trunk stays untouched. Image `llamacpp-local-v100:feeca5c58-164p1` compiled (0 errors).
- 2026-10-10 19:45: **R6 GREEN** on the local idle K80 with `feeca5c58-164p1-kepler` (`151-kepler/164-r6.sh`, logs `leg-164-*.log`,
  `probes-164-{off,on}.json`): floor leg max KLD 0.015750 / same top 99.853 % = the September reference run 1 exactly
  (the K80 has two run-to-run states: run 2 was 0.039844 / 99.755 %); static and dyn legs equal the floor because
  since the 09-28 MAX_BATCH clamp (`max batch 31` / `8` in the create line) the 512-token perplexity batches bypass the
  cache on the production tree too (protocol note: the KL legs no longer exercise the cache on the K80, the probes do);
  **decode probes off 17/17 ok with sha identical to the reference 17/17; on 34/34 identical 34/34**, 20.6-20.8 t/s.
  Images: `feeca5c58-164p1` (sha256:49fda391, 6.79 GB) pushed via `127.0.0.1:5000` (the daemon trusts only that
  address; `10.5.6.1:5000` is the fleet-side name) and pulled on the X99; `-kepler` built (0 errors) and pushed.
  **MTP head file** `/mnt/models-b/GLM-5.3-flash/mtp-GLM-5.3-Flash-MayaM-head.gguf` (4.95 GB, 32 tensors, 65 keys,
  sha256 2ee54ddf...) = Maya-M `blk.45.*` (Q3_K gate/up, Q4_K down, Q6_K attention, Q8_0 indexer) + the trunk's
  `token_embd`, `output`, `output_norm`, `nextn_predict_layers = 1`; copied to the X99 `models/GLM-5.3-flash/` (43 GB
  left there). X99 scripts in `~/bench164/`: `164-r3.sh OLD NEW` (production config 55366197782 exactly: ncmoe 48,
  cache 12500, MTP head n-max 3 p-min 0.75, doorbell + stream ring + block QSA on, graphs on, ub/b 4096, cache-reuse 256;
  arms old/new/new/old; texts hashed and compared) and `164-s6.sh NAME IMAGE "ENVS" [args]` (GLM: ncmoe 42, cache auto,
  ub/b 4096, q8_0 KV, 40 threads, --jinja; prompts dec0-2 + req4k/req16k; counters). **Waiting for the user's X99
  window** (Strata must stop): R3 (~40 min), R4 MiMo (~15 min), R5 launcher smoke, S6 GLM (~1 h incl. the 137 GB
  load), then S6 with `--spec-type draft-mtp --model-draft /models/GLM-5.3-flash/mtp-GLM-5.3-Flash-MayaM-head.gguf
  --n-gpu-layers-draft 99 --spec-draft-n-max 3 --spec-draft-device CUDA0`.
- 2026-10-10 19:48-20:00 (the X99 window, user: "Sure go ahead"): Strata stopped (`docker stop strata`, GPU 0 MiB); the gate
  queue `~/bench164/164-queue.sh` started (R3 -> R4 -> S6 plain / cache / doorbell / doorbell+MTP). **R5 GREEN**: the
  new image as a side-port launcher (:8499, a copy of the production cache volume) answers every endpoint exactly like
  the production image on :8498 (health 200, 27 models incl. the three GLM entries, `/wizard/dirs` `/wizard/hw`
  `/wizard/configs` 200 with the same byte sizes and the 35 saved configs; `/wizard/flags` 404 and the HTML paths 415 on
  BOTH images with these probes = pre-existing behavior); both side launchers removed. R3 arm old-1 (production image):
  dec 54.52 / 45.08 / 36.77 t/s at 57.3-58.5 ms/step, prefill 323.1 (3.7k) / 335.3 t/s (15.9k) = the production numbers.
- 2026-10-10 19:50-19:57: **R3 (Flash-Next production shape, arms old/new/new/old) = speed PASS, texts = the config's own
  run-to-run variation.** ms per verify step: old 57.3/58.5/57.5 and 56.0/58.1/58.4, new 57.4/59.3/58.3 and 57.5/59.1/58.5
  (all within 56.0-59.3, no arm-wise shift); prefill 3.7k: old 323.1/328.5, new 327.4/325.7; 15.9k: old 335.3/338.4, new
  337.4/334.4 t/s. Greedy texts: the PRODUCTION image is not self-identical on this config (old-1 != old-2 on all three
  prompts; dec1 and dec2 gave four distinct hashes over four arms), while the new image's dec0 text equals old-2's exactly
  (sha 5e2c7009) and reproduces across its own two arms. Reading: with the doorbell, stream ring, block QSA and the MTP
  head on, the cache admissions are timing-dependent (#154 8.2: "texts move because different drafts change the cache's
  admissions and with them the host/GPU split") - identity is not a valid expectation for this shape; it is for the
  #154 10.1 shape (cache on, the envs off, no drafting), queued as R3b after the main queue (`164-r3b.sh`). R5 GREEN (above).
- 2026-10-10 20:02-20:10: **R4 MiMo**: production image 7.48 / 7.51 / 8.54 t/s (cold load 76 s; its decodes paid page
  faults), new image 8.86 / 8.67 / 8.68 t/s (warm, 10 s load), same text heads and the same 213-token dec2 length,
  prefill 32.3 vs 32.0 t/s, both 12,842 MiB VRAM; a warm old/new pair is queued after R3b for a like-for-like speed
  number. **S6 FIRST LIGHT - GLM-5.3-Flash runs on the fork on the V100** (`164-s6.sh glm-plain`: ncmoe 42, cache off,
  -t 40, ub 4096, q8_0 KV, 32k): load 66 s, 19,312 MiB VRAM; dec0 **8.97 t/s plain** (111.5 ms/step; the user's upstream
  run: 7.15 at -ncmoe 40 -t 14), prompt 35 tokens at 18.7 t/s (= the PCIe line of plan 3.2). The answer is COHERENT: the
  256 tokens are the model's thinking ("The user wants a Python function that parses a CSV file with quoted fields ...
  two main approaches ... the csv module handles embedded commas, escaped quotes, newlines") - GLM's template defaults
  to `Reasoning Effort: Max` and ignores Qwen's `enable_thinking` request key, so `content` is empty and the text sits
  in `reasoning_content`; the measurement is unaffected. Server notes: "chat template supports preserving reasoning,
  consider --reasoning-preserve" (the user's upstream run used it); `--moe-cache` given twice (auto then off) = the last
  wins, as intended for the plain arm.
- 2026-10-10 20:12-20:22: **S6 cache and doorbell arms (reserve 6000 MiB -> 7.6 GB of slots = 677 experts, 5.6 %, 39 of
  the 42 MoE layers cached).** Cache alone: dec 9.21 / 8.92 / 9.03 t/s (plain 8.97 / 8.59 / 8.55 = +4-6 %), hit rate 32 %
  at 677 resident (strong skew: 1 expert in 18 covers a third of the routes), fills ~ evicts (36 per step), prefill
  132.8 / 137.1 t/s (prompts bypass the cache). Doorbell + stream ring: dec 9.19 / 9.63 / 9.73 t/s = no gain. Why (the
  counters, `LLAMA_MOE_DOORBELL_STATS=128`): the executor WORKS 68-72 ms per token on 7.0-7.3 misses per layer (~2.9 GB
  of experts at ~41 GB/s) and WAITS 29-30 ms for the GPU; the step is CPU-bound, so the overlap hides nothing (on
  Flash-Next the misses were 1.2 per layer and hid under the GPU's cached chain). And the cache COLLAPSED under the
  doorbell: resident 82-304 of 677 with 410-632 uploads in flight (fills 35,540 ~ evicts 35,236 at step 1024, hit rate
  15.4-15.7 % vs 32 % without the doorbell): the executor's DRAM traffic starves the copy engine's pinned reads, uploads
  stall for many steps, slots sit in flight. Levers queued: reserve 3000 (~1,400 slots) with and without the MTP head;
  then a throttled variant (`LLAMA_MOE_CACHE_INSERTS=1 LLAMA_MOE_CACHE_STEP_MB=128 LLAMA_MOE_DOORBELL_THREADS=28`).
  The structural answer stays the plan's: VRAM slots (a second V100) and DRAM bandwidth (NUMA, M0) - the executor's
  41 GB/s is below ggml's in-graph chain (~53 GB/s on the plain arm) and both are below the box's ~84 GB/s probe.
- 2026-10-10 20:21-20:30: doorbell arm prefill 139.3 (3.6k) / 143.3 t/s (15k) with the stream ring (plain 128.9 / 137.5):
  the GLM prompt path is GPU-compute-bound at ~7 ms per token in ggml's `mul_mat_id` at this width (Maya: 1.6-3.8 ms by
  batching 8k-32k tokens per expert) - the prefill lever E.2. **The MTP arm DIED at load**: `missing tensor
  'blk.0.attn_norm.weight'` when loading the head file as the draft model. Cause (verified in the code): upstream reads
  `nextn_predict_layers` generically in `llama_model::load_hparams`; the fork reads it per arch (deepseek4, hy-v3,
  mimo2, glm-dsa ... each call `ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, ...)`), and upstream's glm5-next.cpp does not,
  so on the fork `n_layer_nextn` stayed 0, `nextn_flags()` demanded the trunk, and the head-only file failed. Fix: the
  GLM loader now reads the key first, with deepseek4's trunk-shaped-last-block clamp (glm5-next.cpp lines 8-21); image
  `feeca5c58-164p2` building; the tuned MTP arm already queued will fail the same way on p1 (expected, ignored).
- 2026-10-10 20:21-20:31: **R3b (cache 12500 on, doorbell / stream / block QSA / MTP off = the #154 10.1 shape), arms
  old/new/new/old**: ms per step old 42.5/42.6/42.0 and 41.0/41.9/41.3, new 41.3/41.6/40.9 and 41.7/42.8/41.1; prefill
  3.7k 259.2/261.7 vs 258.6/257.8, 15.9k 265.9/264.4 vs 264.3/264.2 t/s = PASS on speed. Texts: NOT self-identical on
  EITHER image (old-1 != old-2 and new-1 != new-2 on all three prompts; the cache's asynchronous fills make the GPU/CPU
  expert split timing-dependent, 4 inserts per layer per step), so identity cannot be judged on this shape today; a
  cache-OFF pair (`164-r3c.sh`, the stock path) is queued for the byte-identity proof. R4 warm: production MiMo warm
  = 9.27 t/s on dec0 (cold 7.48; the new image's 8.86 was also warm).
- 2026-10-10 20:40: **cross-image byte identity on the CPU path = PASS**: the production image 156p5 and the ported
  image 164p1, each running its own `/app/llama-server` CPU-only (`-ngl 0`, `CUDA_VISIBLE_DEVICES=-1`) on the regenerated
  loopback vehicle on the coordinator, both give sha `b5eb2d2d`, stable 2/2 each (single process, no RPC, hence a
  different hash from the three-worker harness's 14dfebb9). So the images' CPU kernels and llama code are numerically
  identical; the V100 arms' text differences are the expert cache's timing-dependent admissions (R3, R3b), on both
  images alike. The cache-OFF pair (R3c) on the V100 remains queued as the GPU-path identity proof. Image
  `feeca5c58-164p2` (the NextN-count fix) built with 0 errors, pushed; its Kepler twin building; the p2 MTP arm queued.
- 2026-10-10 20:40-20:48: **R4 warm pair** (both warm, back to back): production 9.27 / 7.52 / 8.45 t/s, prefill 31.7;
  new image 8.85 / 8.51 / 8.57 t/s, prefill 31.3; text heads and the 213-token dec2 identical: the new image is within
  noise or faster on every prompt (the spread is page-cache noise with 263 GB of model files on a 251 GB box). R4 PASS.
  **Tuned GLM doorbell arm (reserve 3000 -> 29,838 MiB in VRAM, ~950 slots)**: dec 9.38 / 9.81 t/s = no better than the
  677-slot arm; counters at step 896: hit 17.9 %, resident 70-553, in-flight 444-927, fills ~ evicts (30k each),
  executor 6.7-6.8 misses/layer, work 67 ms/job, wait 29 ms/job. So the slot count is not the limit: the uploads do not
  land while the executor streams ~2.8 GB/token, and the cache runs at a fraction of its slots. This is the first
  real finding of S6 for the plan: on 10 MB experts the fill path and the executor fight for the same DRAM/PCIe
  bandwidth; the throttled arm tests the cheap mitigation, the proper one is a fill scheduler that yields to the
  executor (or fills only between tokens) plus the NUMA split (S7).
- 2026-10-10 20:46-20:52: **throttled doorbell arm** (`INSERTS=1 STEP_MB=128 DOORBELL_THREADS=28`, reserve 3000): dec0 9.23
  t/s; counters at step 832: in-flight 12 (the pile-up is gone) but resident ~300 of ~950 slots, hit 7.7 %, misses
  7.5/layer, executor work 72-73 ms/job on 28 threads (40 threads: 67-70), wait 27.5 ms. Reading across the four
  GLM arms: the cache's EVEN per-layer split gives 17-24 slots per layer for 288 experts with 8 routed per token; an LRU
  that small cannot hold a working set however the fills are paced (32 % only when the fills land and the heat rule
  retains; 8-18 % otherwise). The stream ring's 3 x 1296 MiB and the 3000-6000 MiB reserve take the VRAM the slots
  need. S6 verdict today, one V100: **plain 8.6-9.0 t/s, cache / doorbell 9.2-9.8 t/s, prefill 129-143 t/s** (upstream's
  own run: 7.15 t/s; Maya: 17-20). To reach the plan's 15-30 band the levers are, in order: slots per layer (reserve
  ~1000 MiB, the ring's buffers only during prefill = #160's computed reserve, i.e. ~1,900-2,000 slots = ~50 per layer),
  a fill path that lands under the executor's load, the executor's DRAM rate (41 GB/s vs the box's 84 GB/s probe; NUMA),
  and the GPU floor (~30 ms per token in a 45-layer ggml graph). The MTP head's acceptance is the last S6 number (p2 arm).
- 2026-10-10 20:51-21:04: **R3c (Flash-Next STOCK path: cache off, no envs, no drafting), arms old/new/new/old = BYTE
  IDENTITY PASS on the V100**: dec0/1/2 hashes `b016699d` / `7a37c275` / `4d34eaaf` on all four arms (old-1 == new-1,
  new-2 == old-2, old-1 == old-2: True x9). Speed on this shape: production 50.2-51.3 ms/step both arms (19.5-19.9 t/s),
  new 55.9-57.2 (arm 1) and 53.7-55.7 (arm 2) = 7-13 % slower; prefill equal (256-266 t/s all arms). Library checksums
  inside the images: `libggml-cpu.so` and `libggml.so` byte-identical (md5 a7fd4247 / 5a4f75fb), `libggml-base.so` same
  size with only link-address/build-id byte differences, `libggml-cuda.so` one 4 KiB page apart with no differing code
  strings, `libllama.so` differs (the port). So the stock-path kernels are the same code; the slower steps are not
  explained by the sources - a reversed-order pair (`164-r3d.sh`, new/old/old/new) is queued to separate drift from
  a fixed offset before this counts as a regression. The MTP arm on `feeca5c58-164p2` runs in between.
- 2026-10-10 21:02-21:12: **R3d (R3c in reversed arm order, new/old/old/new)**: hashes identical on every arm again
  (`b016699d` / `7a37c275` / `4d34eaaf`), production 50.9/50.9/50.9 and 52.4/51.7/51.4 ms/step, new image 60.6/59.1/59.9
  and 55.0/55.1/54.6. Over R3c + R3d the stock-path step is 50.2-52.4 ms on all four production arms and 53.7-60.6 on all
  four new-image arms (~+10 %), prefill equal (256-266) - the effect follows the image, not the order. Not explained by
  the sources (no ggml change; `libggml-cpu.so` md5-identical; libgomp/libc/libstdc++ versions identical; same env) and
  absent on the production shape (R3: within 1-2 %) and the cache-on shape (R3b: equal). **Control queued**: the
  unchanged production tree rebuilt today as `d6c02899a-ctrl` (build running), then `164-r3e.sh` ctrl/old/old/ctrl on
  the stock shape: if ctrl is also ~56 ms the cause is the build (toolchain/base-image drift between 10-02 and today),
  not the port; if ctrl is ~51 the port has a stock-path cost to find. The p2 MTP arm retry (reserve 9000) runs first.
- 2026-10-10 21:12-21:13: **MTP arm on `feeca5c58-164p2` with reserve 9000**: the head file LOADS as the draft model (trunk
  + head + cache = 29,670 MiB, 16 s), the prompt (35 tokens) is processed, and the server ABORTS on the first drafted
  step: `/app/common/common.cpp:1561: failed to remove sequence 0 with p0=54, p1=-1` from `server_context_impl::post_decode`
  -> `common_memory::seq_rm` = the target's hybrid memory refused the partial removal that rolls the state back after a
  draft verification (the log shows the prompt cached to 31 then 35 tokens; p0 = 54 means the first decode batch covered
  19 tokens). Candidates for the next session, in the order to check: (1) the draft length - the fork's drafter stack
  may have added a second drafter (n-gram / prompt lookup) with drafts longer than the `n_rs_seq` snapshots, since
  n-max 3 cannot produce 19 tokens; (2) the KDA recurrent memory's partial-rollback branch (`llama-memory-recurrent.cpp:196`,
  `rollback <= n_rs_seq`) and whether `cparams.n_rs_seq` reached the GLM memory (`llm_arch_supports_rs_rollback` has
  GLM5_NEXT; `create_memory` passes `cparams.n_rs_seq`); (3) the k-pool indexer cache's `seq_rm` in the copied class
  (`mem_idx_stale_set`, the pooled slots) and the MLA cache; (4) the new shared-tail check (+4) - unlikely, since the
  Flash-Next MTP arms (R3) ran through the same server path. Reproduce with `-lv 4 LLAMA_SPEC_TIMING=1` and the
  `LLAMA_SPEC_DRAFT_*` knobs on the X99 in the next window. Everything else of S6 stands: plain 8.6-9.0 t/s, cache /
  doorbell 9.2-9.8, prefill 129-143; the head file is correct (32 tensors, fork layout: block_count 46, per-layer
  arrays 46, indexer.types 45).
- 2026-10-10 21:13-21:21: **R3e control (`d6c02899a-ctrl` = the unchanged production tree rebuilt today, vs the production
  image, stock shape, ctrl/old/old/ctrl)**: hashes identical on every arm (`b016699d` / `7a37c275` / `4d34eaaf`, old-1 ==
  ctrl-1, ctrl-2 == old-2, old-1 == old-2). Steps: ctrl 62.0/61.1/60.6 and 58.7/59.5/59.4 ms, production 48.9/49.1/49.5 and
  54.1/54.6/53.8 ms; prefill 257-267 t/s on all arms. So the slower stock-path steps appear WITHOUT the port: they are
  not a property of the ported sources. The port is cleared on this shape (identity + speed within what the control shows).
- 2026-10-10 21:21-21:30: **what differs between the production image and today's rebuild of the same tree** (full
  file-by-file md5 of both images, 15,701 files, 13 of 14 layers shared): only `/app` differs, and inside it only
  `libggml-cuda.so` (190 of 194 embedded sm_70 kernel binaries byte-identical; the 4 that differ - two `mul_mat_q` q4_0/q4_1
  instance files and two `flash_attn_ext_f16` instance files - have identical instruction counts, identical register /
  shared / stack usage, and differ only in ptxas register numbering; every host-side function has the same size),
  `libllama-common.so` (build number 3949 vs 11044 - the unshallowed clone counts more commits; the embedded commit is
  `d6c02899a` in BOTH, i.e. the production image was built from the d6c02899a tree despite its `1300d2bef` tag name),
  `libllama-server-impl.so` (web-UI asset blobs only) and `llama-server` (build info). `libggml-base.so`, `libggml-cpu.so`,
  `libggml.so`, `libllama.so`, every CUDA runtime library and the image config (env, entrypoint, workdir) are identical.
  Verdict: the two images run the same code. The step-time difference is a runtime effect, not a build effect.
- 2026-10-10 21:29-21:36: **swap test (`164-r3f.sh`, each image with the OTHER image's `/app` bind-mounted, plus plain
  arms, stock shape, 2 prompts each)**: old image + ctrl binaries 58.8/58.8; ctrl image + old binaries 56.3/56.5; old plain
  50.0/50.2; ctrl plain 60.6/60.4; old image + its own binaries mounted 51.4/51.5; ctrl image + its own binaries mounted
  50.8/51.0 (FAST). The last arm breaks every "content" rule: the same image with the same bytes is slow from one start
  and fast from another. The determinant is set per server start and is not the image, the binaries or the mount.
- 2026-10-10 21:36-21:42: **main-thread socket test (`164-pin.sh`, one ctrl-image server, the main thread moved between
  the two CPU sockets with `taskset` from inside the container, 256-token decode at each placement)**: unpinned 58.9,
  socket 0 cpu0 57.5, socket 1 cpu14 56.7, socket 0 cpu5 57.6, socket 1 cpu19 58.1, unpinned again 57.5 ms. The socket of
  the CUDA-driving thread does not matter; this start was a "slow" one throughout. Two more facts: the server's own
  startup CPU score (a 64 MiB matmul bench, `local device score: CPU = ... GB/s`) is noise (14-477 across arms) and does
  not track the step time; the GPU link is Gen3 x16 with persistence on and no throttle reasons.
- 2026-10-10 21:30-21:45: **MTP crash diagnosed and fixed (candidate 2 of the list above, not candidate 1)**. The crash
  log (`glm-p2-mtp-r9000.log`) shows `n_rs_seq = 3` for the target and `n_rs_seq = 0` for the draft context, whose
  recurrent memory is empty (`size = 0.00 MiB, 45 layers, 0 rs_seq`): the server always creates the MTP draft context
  with `n_rs_seq = 0` (`server-context.cpp:2218`). The GLM draft context uses the hybrid k-pool memory with every KDA
  layer filtered out (the NextN block is an attention layer), so a partial `seq_rm(0, 54, -1)` after the first rejected
  draft reaches `llama_memory_recurrent::seq_rm`, takes the rollback branch (tail cell at pos >= 54) and fails
  `rollback <= n_rs_seq` with n_rs_seq 0 -> `false` -> the abort in `common_memory::seq_rm`. Flash-Next never hits this
  because its MTP context uses a plain attention KV cache (`mtp_on_hybrid_qwen35`, `qwen4exp.cpp:1399`). Fix (worktree
  `src/llama-memory-recurrent.cpp`): a recurrent memory with no state tensors at all (every `r_l` / `s_l` / `p_l` null)
  treats the partial removal as a plain tail move (`cell.pos = p0 - 1`, return true) - nothing to roll back, no snapshot
  to pick. Production memories always hold state, so the branch is dead for them. Alternative kept in reserve: give the
  GLM MTP context a plain KV cache like Flash-Next (`build_attn_inp_kv()` in `graph_mtp`), which would also make the
  drafter attend densely instead of through the k-pool indexer. R0 (CPU build) and R1 (`test-llama-archs` all OK incl.
  glm5-next MoE, `test-moe-doorbell` ALL OK) green with the fix; image `feeca5c58-164p3` building for the MTP arm.
- 2026-10-10 21:42-21:46: **CUDA-graph test (`164-r3g.sh`, stock shape, 2 prompts)**: ctrl + `GGML_CUDA_GRAPH_TRACE=1`
  61.7/58.6 ms - the trace shows graphs fully working (37,913 graph computes, every one a replay: `en=1 compat=1
  changed=0 warm=1 inst=1 use=1 cap=0`, updates all `UID-REUSE`, 345 graph keys); production + trace 58.4/59.7 ms - the
  FIRST slow start of the production image itself (its 8 earlier plain starts were 48.9-54.6); ctrl + `GGML_CUDA_DISABLE_GRAPHS=1`
  55.2/57.7; production + `GGML_CUDA_DISABLE_GRAPHS=1` 55.2/54.8. So: graphs off = ~55 ms stable on both images; graphs on
  = either ~50 (fast start) or 58-62 (slow start) on both images. The "image effect" of R3c/R3d/R3e was a run of luck on
  a per-start lottery (9 slow starts in a row on the new/ctrl images, 8 fast ones on production, then production
  turned slow and ctrl turned fast); CUDA graphs are active in slow starts, so the graph machinery is not what differs.
  Next and last probe of the window: thread count / placement (`164-thr.sh`: `-t 40` vs `-t 28 --cpuset-cpus 0-27` vs
  `-t 28`, two starts each, with a per-thread placement sampler - a `-t 40` start shows 40 busy threads on 26-27 of the
  28 physical cores with 13-14 cores carrying two busy threads).
- 2026-10-10 21:46-21:51: **thread test (`164-thr.sh`, ctrl image, stock shape, dec0, per-thread placement sampler)**:
  `-t 40` 60.6 then 48.9 ms; `-t 28 --cpuset-cpus 0-27` (one thread per physical core, no hyper-thread sharing) 59.6
  then 51.3; `-t 28` unpinned 59.6 then 56.5. Same lottery with every thread configuration, so thread count and
  placement are not the determinant (the sampler shows the natural `-t 40` placement: 40 busy threads on 26-28 of the
  28 physical cores, 12-14 cores with two busy threads, 19-21 per socket). Also excluded in this window: the socket of
  the main thread (pin test), CUDA graphs (active and replaying in slow starts; graphs OFF = 55 ms stable), background
  CPU consumers (none; PSI 0), memory pressure (17 GB free, no reclaim stalls), thermal (package 0 runs 74-84 C vs
  package 1 56 C - a cooling asymmetry worth a look some day - but its lifetime package-throttle counter (49,477 events,
  66.5 s) did not move during the slow runs and the fast `-t 40` start happened at 82-84 C), huge pages (VmPTE ~150 MB
  in slow AND fast starts = the 76 GB of mmapped weights sit in 4 KiB pages either way; `FilePmdMapped` 0 on the GGUF
  mappings, `AnonHugePages` ~280 MB in both). Still open: what a "slow start" is. Cost-benefit says stop here for #164:
  the lottery is a property of the X99 host + this serve shape (CPU experts for all 48 layers), it hits the production
  image identically, and the production shape (R3: cache 12500 + doorbell + MTP) showed old and new within 1-2 %.
  Filed as a follow-up item for the fleet notes rather than as a #164 blocker.
- 2026-10-10 21:52-21:56: **six fresh starts of the ctrl image (`164-smaps.sh`, `-t 40`, stock shape, dec0)**: 57.7, 51.3,
  52.8, 59.7, 50.8, 59.4 ms - a clean two-mode lottery, about 50/50, decided at start and stable for the life of the
  process. Every start has the same page tables (VmPTE 150.7-150.8 MB), the same RSS (76.6 GB: the 45 GB GSQ shard plus
  the 28 GB n-gram-embeddings shard, both mmapped and populated), 100 threads, no THP fallbacks. GPU utilization during
  decode: fast start 39-40 % at 50.8 ms = ~20 ms of GPU work per token; slow start 34 % at 59.4 ms = ~20 ms. The GPU
  work per token is the same in both modes - the extra ~8-9 ms per token is spent on the CPU side (the 48 layers of
  CPU expert GEMVs or the host-side scheduling between the ~97 CPU/GPU segments). Open for a follow-up (root-only
  probes: `perf stat` cycles / LLC misses / dTLB misses per step in both modes, `GGML_CUDA_NO_PINNED` /
  `GGML_CUDA_REGISTER_HOST`, `--cpu-strict`, OpenMP vs threadpool env). Not a #164 item.
- 2026-10-10 21:56-22:00: **MTP arm on `feeca5c58-164p3` (the rollback fix): WORKS.** Same config as the p2 crash (cache
  auto, reserve 9000, doorbell + prefill stream, head file, n-max 3, draft on CUDA0): no abort; dec0/1/2 = 8.61 / 9.31 /
  9.38 t/s, drafts accepted 159/283, 162/277, 161/282 (57-58 %), 287-307 ms per verify step; prefill 134.9 / 134.8 t/s
  (3,643 / 15,226 tokens). Answers coherent (dec0's reasoning: the csv-module-vs-custom-parser discussion for the prompt;
  the `content` field is empty because 256 tokens end inside the thinking block - read `reasoning_content`). Counters:
  cache 20-24 % hits with 314 resident experts (of 12,096), fills ~2,350 per 64 steps; doorbell 25 misses = ~20 distinct
  experts per layer per 4-token verify batch (a 1-token step has at most 8), wait 51 ms + work 217-234 ms per job.
  Reading: MTP gives the SAME ~9 t/s as plain decode on this shape because a verify batch of 4 tokens streams ~2.5x the
  expert bytes of one token from CPU DRAM (the physics of plan section 3); the head and the fork's drafter stack are
  correct, the gain has to come from the expert cache holding the hot experts (S7 levers: slots per layer / reserve,
  fill path under executor load, NUMA executor). Window closed 22:00; Strata restarted.

### 5.1 S6 summary (2026-10-10, X99, one V100 32 GB, 2 x E5-2690 v4, GLM-5.3-Flash GSQ-RCO 3.5-bit, `-c 32768 -ub 4096`)

| arm (image) | decode t/s (dec0/1/2) | ms per step | prefill t/s (4k / 16k) | notes |
|---|---|---|---|---|
| plain, `--moe-cache off` (164p1) | 8.6-9.0 | ~113 | 129-143 | upstream build measured 7.15 t/s on the same file |
| cache auto (164p1) | ~9.2 | ~109 | ~135 | 20 % hits, 314 resident experts |
| cache + doorbell + prefill stream (164p1) | 9.2-9.8 | 102-109 | ~135 | cache collapses under the executor (uploads starve) |
| + MTP head, n-max 3 (164p2) | CRASH | - | - | draft-context rollback refused (fixed in p3) |
| + MTP head, n-max 3 (164p3) | 8.6 / 9.3 / 9.4 | 287-307 per verify step | 134.9 / 134.8 | accept 57-58 %; no gain: CPU experts x2.5 per batch |

Regression ladder for the window: R0 build, R1 unit tests, R2 loopback identity, R4 MiMo, R5 launcher smoke, R6 Kepler
battery all GREEN; R3 production shape old vs new within 1-2 %, texts identical on the stock shape across every pairing;
the stock-shape step-time spread (49-62 ms) is the host's per-start lottery (section 5 entries 21:13-21:56), present on
the production image with identical code, not a port regression.

## 6. S7 design: why the expert cache starves on GLM, and the fix (2026-10-11, design before code)

### 6.1 The mechanism, from the code and the X99 counters

How the cache works today (`src/llama-moe-cache.cpp`): the VRAM budget is `free - reserve`, split EVENLY over the cacheable
layers; slots per layer = share / slab (GLM slab = up + gate + down of one expert = 10.48 MB). After every decode graph the
routed ids are copied out; `step()` turns misses into upload jobs - at most `inserts` per layer per step (default 4) and at
most `step_mib` bytes per step over all layers (default 384 MiB) - evicts an LRU victim per job (slots hit this step and
slots "in flight" are protected), writes the new tables, and hands the copies to ONE worker thread, which calls
`ggml_backend_tensor_set_async` per expert and then synchronizes. A slot stays unusable (no hits, no eviction) from the
moment its upload is scheduled until the worker's copy completes and `step()` publishes it.

Where the experts live: `-ncmoe` / `--cpu-moe` map the expert tensors to the PLAIN CPU buffer type (`common/arg.cpp:3351`),
so with the default mmap they sit in the mapped GGUF file (`CPU_Mapped model buffer size = 129,898 MiB`), and with
`--no-mmap` they would sit in plain malloc memory. Either way the memory is PAGEABLE, not pinned. The CUDA host (pinned)
buffer type is in the loader's CPU list but the override bypasses it; `GGML_CUDA_REGISTER_HOST` exists in ggml-cuda but
nothing in the tree calls it. A `cudaMemcpyAsync` from pageable memory is a CPU-driven staged copy: the calling thread does
the memcpy into the driver's staging buffers, at roughly 3.5-4.5 GB/s on this box, and it competes for CPU time and DRAM
bandwidth with everything else.

What the counters say (X99, GLM-5.3-Flash, `-ncmoe 42` so 39 MoE layers cached, 1024 decode steps):

| arm | slots (per layer) | fills/step | resident at the end | in flight | hit rate | step |
|---|---|---|---|---|---|---|
| cache only, reserve 6000 | 702 (18) | 36.6 (= the 384 MiB cap) | 677 | 37 | 35.3 % | 109 ms |
| cache + doorbell, reserve 6000 | 702 (18) | 34.7 | 304 | **410** | 15.7 % | 102-109 |
| cache + doorbell, reserve 3000 | 975 (25) | 33.8 | 240 | **757** | 18.2 % | 102-107 |
| the same, throttled (1 insert, 128 MiB/step, 28 executor threads) | 975 (25) | 11.9 | 311 | 12 | 8.2 % | 105-108 |
| cache + doorbell + MTP head, reserve 9000 | 342 (9) | ~37 | 314 | 38 | 23.7 % | 290-307 per 4-row step |

Reading, in order of weight:
1. **The fill path is the bottleneck, not the budget.** 36 experts per step x 10.48 MB = 377 MB per ~109 ms step =
   3.5 GB/s: exactly the pageable-copy ceiling of one thread. The 384 MiB cap is reached every step only because the
   worker can just barely move that much; it is not a PCIe limit (PCIe 3 x16 moves ~11 GB/s from pinned memory).
2. **Under the doorbell the worker starves and slots die.** The executor adds 40 spinning threads (plus the 40 compute
   threads) on 56 logical CPUs and saturates DRAM. The worker's staged copies slow to a crawl, scheduled uploads pile
   up as "in flight" (410 then 757 of the slots), and in-flight slots count as neither hits nor victims. Resident falls
   to 240-304 experts and the hit rate to 15-18 %. Throttling the fills keeps the pile small but then the cache never
   fills (311 of 975 after 1024 steps, 8 % hits). This is the "collapse": dead capacity, not a policy problem.
3. **Churn.** Fills ~= evictions every step (36 in, 36 out) with 18-25 slots per layer for 288 experts and 8 needed per
   token: LRU with a repeat-miss gate cannot settle on a hot set at that ratio. Maya's single-GPU sweep says 21 % of the
   experts resident gives 61-84 % hits with LFU plus a popularity prior; we sit at 6-8 % resident with LRU.
4. **Capacity is spent wrong.** `-ncmoe 42` leaves 3 MoE layers' experts fully on the GPU (3 x 288 x 10.48 MB = 9 GB
   for 100 % hits on 3 of 42 layers); the reserve is 6-9 GB (3,072 default + the 5.9 GB draft head + 512); the compute
   buffer at `-ub 4096` is 2.5 GB. Even split gives every layer the same 9-25 slots regardless of its routing skew.
5. **The same pageable source caps prefill.** The prefill stream ring copies each layer's whole expert tensor per
   ubatch from the same memory with the same call: GLM 127 GB per ubatch in ~30 s = 4.2 GB/s (135 t/s at `-ub 4096`);
   Flash-Next production 15,855 tokens in 47.3 s = 12.2 s per ubatch for ~45 GB = 3.7 GB/s (330 t/s). Both are the
   pageable-copy speed, not PCIe and not GPU compute. Section 3.2 of the plan assumed 11-12 GB/s (pinned); the "19 s of
   compute per ubatch" I quoted on 2026-10-10 was derived from that assumption and is wrong - the copy takes the whole 30 s
   and the compute hides under it.

### 6.2 Levers, expected effect, cost

| # | lever | what changes | expected effect (GLM, one V100) | cost / risk |
|---|---|---|---|---|
| L1 | **pin the expert memory** so uploads are DMA (no CPU memcpy) | `cudaHostRegister` the host-resident expert tensors after load (opt-in env, unregister at free; fall back to pageable with a warning) | cache fills 11 GB/s with no CPU: in-flight returns to one step's worth under the doorbell, 36 -> 100 experts/step possible; prefill copy 30 s -> ~11.5 s per ubatch (135 -> up to ~300 t/s at `-ub 4096`, compute-bound after); Flash-Next prefill likely 330 -> 450+ | ~80 lines (loader hook + ggml call + teardown); registering 127 GB takes 30-90 s at load and pins 127 of 251 GB (no Strata alongside); byte-identical math so R2/R3 identity gates apply unchanged |
| L2 | **in-flight valve** | `step()` schedules no new upload for a layer while its in-flight count exceeds 2 x `inserts`; stats print the in-flight age | no dead capacity under any load; safety net even with L1 | ~15 lines, no semantic change |
| L3 | **fill budget sized to the expert** | default `step_mib` = `inserts` x n_layers x slab (GLM: 4 x 42 x 10.48 MB = 1.76 GB -> clamp to ~60 % of the step at 11 GB/s); env still overrides | fills follow demand instead of a Flash-Next constant | ~10 lines + env-gates row; Flash-Next default unchanged (its slab is 4x smaller: the computed value lands near today's 384) |
| L4 | **capacity config** (no code) | `-ncmoe 45` (all MoE layers cached), reserve 3,072 (+ draft), `-ub 2048` for decode-heavy configs | slots 975 -> ~1,750 (42 per layer) without the head, ~1,150 with it | the 3 GPU-resident layers' 100 % hits become 42 cached layers at a higher average; prefill at `-ub 2048` pays the PCIe line twice as often (L1 makes that cheap) |
| L5 | **routing profile + prior** | dump per-layer expert demand counts at teardown / every N steps to a file; at create, pre-fill each layer's slots from the profile and protect profile-hot experts in eviction (LFU with prior, like Maya); per-layer slot shares proportional to measured distinct-expert demand | hit rate from step 1 near steady state; Maya's curve: 16 % resident -> 55-70 %, 21 % -> 61-84 %; fewer evictions per step | ~200 lines (profile I/O, create-time shares, eviction rule) + a profile per model; opt-in file flag so production keeps today's LRU until gated |
| L6 | **thread budget** (config) | `LLAMA_MOE_DOORBELL_THREADS` 36 and `-t` 36-40 so the fill worker and the main thread keep a core | less contention; measure | none |
| L7 | GPU floor (per-layer captured graphs / fusion) | separate design (S7b) | plain-decode floor 35-50 -> ~25 ms per token | large; after L1-L5 |

Expected decode after L1-L4 on one V100 (plan 3.1 model with ~1,750 slots, 50-65 % hits): CPU bytes 1.2-1.8 GB per token
= 30-45 ms at the measured 39 GB/s executor rate, overlapped under a 35-50 ms GPU side -> 18-25 t/s plain; with L5 and the
head, MTP in the 25-33 band. Two V100s move both bands up (section 3.3 of the plan).

### 6.3 Increments and gates

- **S7.1 (L1 + L2 + L3)**: code in the worktree; gates R0, R1, R2 loopback (byte-identity; pinning changes memory type,
  not bytes), then on the X99: GLM cache-only and cache + doorbell arms (hit rate >= 50 %, in-flight <= one step's fills,
  decode t/s, prefill t/s at `-ub 4096`), and the Flash-Next production shape (R3: texts identical, prefill t/s - expected
  UP). Also the `--no-mmap` question is settled by L1: mmap stays, the pages get registered.
- **S7.2 (L4 + L6)**: config only, same window: slots and hit rate vs S7.1.
- **S7.3 (L5)**: profile format + create-time shares + LFU-with-prior, opt-in; gates: GLM hit rate vs S7.2, Flash-Next
  R3 unchanged with the flag off, identity with the flag off.
- **S7.4 (L7)**: own design document.

### 6.4 Decisions needed (gated approval)

1. L1's pinning route: (a) register the mapped file pages in place (recommended: no load-path change, mmap stays, one
   env to turn on, falls back to today's path if the driver refuses) or (b) `--no-mmap` plus routing the `-ncmoe`
   experts to the CUDA pinned host buffer type (cudaMallocHost of 127 GB at load, a different loader path, slower load).
2. Default state of L1: opt-in env for the first gate (recommended), or default-on once Flash-Next R3 proves identity.
3. L5's eviction policy (LFU with prior) as opt-in file flag (recommended) vs replacing LRU for every model.
4. The GLM serving config for S7.2: `-ncmoe 45`, reserve 3,072 (+ head), `-ub 4096` or `2048`.

### 6.5 S7.1 work log

- 2026-10-11: user: "You can stop strata when you are doing your work no problem" (window permission; the four picks of
  6.4 not answered, so S7.1 proceeds on the RECOMMENDED options only, all opt-in - nothing changes for a serve that does
  not set the new switch; L5 waits for a pick). Built in the worktree:
  - **L1** `src/llama-model.cpp` / `.h`: `llama_model::pin_host_weight_buffers()`, called at the end of `load_tensors`
    (after the data load and the `LLAMA_MMAP_RANDOM` advise) when `GGML_CUDA_REGISTER_HOST` is set: resolves
    `ggml_backend_register_host_buffer` / `..._unregister_...` from the first GPU backend's registry, page-locks every
    host weight buffer of the plain CPU buffer type (the `CPU_Mapped` GGUF regions and plain CPU buffers; CUDA_Host and
    repacked buffers skipped), 4 KiB-aligned, logs count / GiB / seconds, warns per refused buffer and leaves it pageable;
    the destructor unregisters. The ggml side already existed (upstream's `cudaHostRegister(... Portable | ReadOnly)`,
    env-gated inside ggml-cuda) and had no caller in the tree.
  - **L2** `src/llama-moe-cache.cpp` / `.h`: per-layer in-flight count; a layer with >= 2 x `inserts` uploads in flight
    gets no new upload this step (`stalled` counter in the stats line).
  - **L3** stays a config knob for now (`LLAMA_MOE_CACHE_STEP_MB=1024 LLAMA_MOE_CACHE_INSERTS=8` in the GLM arms);
    the computed default is deferred until the pinned fill rate is measured.
  - docs/env-gates.md row `GGML_CUDA_REGISTER_HOST` (section 2b), wizard gates catalog regenerated (146 gates, class tune).
  - Gates so far: R0 CPU build OK, R1 `test-moe-doorbell` ALL OK + `test-llama-archs` all OK; R2 loopback off-only leg sha `14dfebb9` = the reference (byte-identical);
    image `feeca5c58-164p4` building. X99 plan (`~/bench164/164-s71.sh`): GLM cache+doorbell `-ncmoe 45` STEP_MB 1024
    INSERTS 8 with pin ON vs OFF, GLM cache-only pin ON, then the Flash-Next production shape pin ON vs OFF
    (`164-s71fn.sh`: texts must be identical; prefill expected UP).
- 2026-10-11 21:18-21:23 X99 (Strata stopped with the user's permission): **arm 1 on `164p4` = the new cache config
  WITHOUT pinning** (the first build's buffer filter compared against the plain "CPU" buffer type, but the mapped GGUF
  lives in a separate "CPU_Mapped" type, so 0 buffers were page-locked - fixed in `164p5`, building). Config: `-ncmoe 45`
  (42 layers cached), reserve 3,072 -> 17,301 MiB of slots = 1,650 (39 per layer), `STEP_MB 1024`, `INSERTS 8`, valve on,
  doorbell + prefill stream. Decode **10.9 / 11.1 / 11.4 t/s** (87-92 ms per step; was 9.2-9.8), prefill 128.9 / 130.8
  (unchanged, as expected unpinned). Cache at step 1024: hits **34.5 %** (was 15.7-18.2 % with the doorbell), fills
  33.6 per step, resident 1,077, in flight 629 = the valve's cap (42 x ~15), `stalled` 221k layer-rounds: the unpinned
  worker still cannot keep up, the valve now stops the pile from eating the whole pool (resident + in flight = all 1,650
  slots). Doorbell misses 5.35 of 8 per layer (was 6.7-7.5), work 54 ms per job (was 67-72), wait 31 ms. So capacity +
  valve alone: +18 % decode and double the hit rate; the fill path (L1) is still the limiter - exactly what 6.1 predicted.
  The rest of the window was cut after arm 1 (the remaining arms would have run unpinned too) and Strata restarted.
- 2026-10-11 21:28-21:33 X99: **arm `glm-pin-db2` on `164p5` = the same config WITH pinning.** `pin_host_weight_buffers:
  1 host weight buffer(s) page-locked, 126.85 GiB in 4.7 s` (one `CPU_Mapped` buffer; the X99 shows 195 GB cached /
  52 GB free afterwards, no swap). Decode **10.9 / 11.5 / 11.7 t/s** (85-92 ms per step; unpinned same config 10.9 /
  11.1 / 11.4). Prefill **168.4 / 166.0 t/s** (unpinned 128.9 / 130.8: **+28-31 %**). Cache at step 1024: fills **66 per
  step** (unpinned 33.6: the DMA path doubled the fill rate, ~700 MB per 90 ms step = 7.8 GB/s), resident 1,446 of 1,612,
  in flight 219 and falling (unpinned: 629 pinned at the valve cap), cumulative hits **41.4 %** and still rising (37.6 % at
  step 640; the doorbell's last 128 jobs show 4.8 misses of 8 per layer = ~40 % instantaneous). Evictions 65 per step =
  the pool churns at the fill rate: with 38 slots per layer for 288 experts, LRU + repeat-miss admission does not settle.
  Doorbell per step: wait 34.3 ms (the GPU's per-layer work the executor idles through: 0.82 ms x 42 layers) + work
  48.5 ms (CPU misses: 4.85 x 42 x 10.48 MB = 2.1 GB at ~44 GB/s) = the 85-92 ms step. **What this says:** (1) L1 works
  as designed - the copy path is no longer the limiter for the fills, and it buys ~30 % prefill; (2) prefill is now
  compute-bound: 15,226 tokens in 91.7 s = 24.7 s per 4,096-token ubatch vs ~11.5 s for the pinned copy of 127 GB, so
  the GPU spends ~5-6 ms per prompt token in the 42 MoE layers' per-expert GEMMs (~114 rows per expert per ubatch) -
  the next prefill lever is the GPU kernel path, not PCIe; (3) decode is bounded below by the serial GPU per-layer
  floor of ~34 ms per step (0.82 ms x 42: attention / KDA / dense / norms / cached-expert GEMV / launches), so even a
  perfect cache gives ~39 ms = 25 t/s plain on one V100, and the hit rate sets how much of the remaining 48 ms of CPU
  miss work is left (60 % hits -> ~14 t/s, 80 % -> ~18, 100 % -> ~25). The 35 t/s target therefore needs the floor work
  (L7) and/or MTP amortizing the floor over ~2.6 tokens per step, on top of a settled cache (L5). Both cards do not shrink
  the floor (layers run in sequence); they raise the hit rate.
- 2026-10-11 21:33-21:38 X99: **arm `glm-pin-cache` (cache only, no doorbell, pinned, same cache config)**: decode
  **6.3 / 6.2 / 6.3 t/s** (158-161 ms per step - SLOWER than plain 113 and than the old cache-only 109), prefill 169.1 /
  166.7. Cache at step 1024: hits **53.2 %** cumulative (old cache-only 35.3 %), resident 1,617 = every slot, in flight
  48, stalled 0, fills 76 per step, evictions 74 per step (the whole pool turns over every ~22 steps). Reading: without
  the doorbell the per-layer CPU split moves its activations over the same PCIe link and copy engine as the fills, and a
  10 MB DMA takes ~1 ms, so each of the ~84 handoffs per step queues behind the fill stream: +45 ms per step. The doorbell
  path does not suffer (its handoffs go through the pinned mailbox, written by the GPU kernel directly). **L3 lesson:**
  the fill budget must depend on the path - generous with the doorbell (PCIe is otherwise idle in decode), small on the
  stock split path (it was 384 MiB there for a reason). The higher hit rate here (53 vs 41 %) comes from the longer step
  (more fills per token) and no executor contention, not from a better policy.
- 2026-10-11 21:38-21:45 X99: **Flash-Next production shape (`164-r3` config: cache 12500, MTP head n-max 3, doorbell +
  stream + block-topk) on `164p5`, pin OFF / ON / ON / OFF (`164-s71fn.sh`)**:

  | arm | MTP decode t/s (dec0/1/2) | ms per verify step | prefill 4k / 16k t/s | texts |
  |---|---|---|---|---|
  | nopin-1 | 52.9 / 46.7 / 37.6 | 57.6 / 62.3 / 59.7 | 298.1 / 333.8 | differ from nopin-2 (known cache-on run-to-run variation) |
  | pin-1 | 45.5 / 37.6 / 32.3 | 72.2 / 73.2 / 72.7 | 370.9 / 371.5 | identical to pin-2, all three prompts |
  | pin-2 | 46.0 / 37.8 / 32.4 | 71.4 / 72.9 / 72.6 | 367.4 / 372.5 | identical to pin-1 |
  | nopin-2 | 54.8 / 45.0 / 40.1 | 57.7 / 59.2 / 58.6 | 324.6 / 333.9 | differ from nopin-1 |

  Prefill: **+11 % at 16k (334 -> 372), +14-24 % at 4k** - the pinned copy of the ~45 GB of experts per ubatch is faster
  and the rest is compute, as on GLM. Decode: the verify step is **14 ms slower with pinning** (72 vs 58-59), consistent
  on 2 + 2 arms, so pinning as-is is NOT a production candidate yet. Hypothesis (to be tested by the queued `pin-lowfill`
  arm, `LLAMA_MOE_CACHE_STEP_MB=96`): with DMA fills the 384 MiB-per-step budget is actually spent every step (~35 ms of
  PCIe per 58 ms step), and the doorbell's mailbox polls and the MTP head's transfers queue behind the 2.5 MB expert
  copies; unpinned the worker never reached the budget. If the low-fill arm is back at ~58 ms with the prefill gain kept,
  L3 becomes "fill budget as a fraction of the step" and pinning can go on by default; if not, the cause is elsewhere
  (e.g. the executor reading page-locked pages) and pinning stays opt-in for prefill-heavy serves. Side finding: pinned
  runs reproduce each other byte for byte (the fill timing is stable), unpinned runs do not.
- 2026-10-11 21:45-21:50 X99: **stock-shape identity pair (`164-s71st.sh`: Flash-Next, cache OFF, no doorbell / stream /
  MTP, pin OFF / ON / ON / OFF, 2 prompts + 4k prefill)**: texts byte-identical across all four arms (`b016699d` /
  `7a37c275`; nopin-1 == pin-1, pin-2 == nopin-2, nopin-1 == nopin-2 all True) - **pinning changes no byte of the math**.
  Steps 49.4 / 56.4 / 51.3 / 48.9 ms (the host's per-start lottery, unrelated to the switch). Prefill 4k: unpinned
  262.5 / 262.1, pinned **314.5 / 312.7 t/s (+20 %)** on a shape with no stream ring - the stock per-split expert copies
  are the beneficiary here.
- 2026-10-11 21:49-21:51 X99: **`pin-lowfill` (production shape, pinned, `LLAMA_MOE_CACHE_STEP_MB=96`)**: verify step
  64.2 / 66.0 / 65.2 ms (pinned at 384: 71-73; unpinned: 58-59), decode 49.9 / 44.1 / 35.4 t/s, prefill 372.4 / 370.2.
  The fill budget explains about half of the pinned slowdown; the other ~6 ms is still open (candidates: the per-fill
  fixed costs - more fills now land every step, each dirtying a layer's two tables = ~96 small synchronous table copies
  per step - or the GPU's host-mapping walks for the mailbox polls with 127 GB of host pages mapped). One isolating arm
  for the next window: pinned with `STEP_MB=32`; if that is ~59 ms the fills are the whole story and L3 (budget as a
  fraction of the step's PCIe time) closes it. Window closed 21:51, Strata restarted and answering.

### 6.6 S7.1 result table (X99, one V100, 2026-10-11)

| shape | pin | decode t/s | ms per step | prefill 4k / 16k | cache hits (cumulative, step 1024) |
|---|---|---|---|---|---|
| GLM cache+doorbell, old config (10-10) | off | 9.2-9.8 | 102-109 | 129 / 131 | 15.7-18.2 % |
| GLM cache+doorbell, new config (ncmoe 45, 1,650 slots, 1024 MiB/step, valve) | off | 10.9 / 11.1 / 11.4 | 87-92 | 128.9 / 130.8 | 34.5 % (629 slots stuck in flight) |
| same | **on** | 10.9 / 11.5 / 11.7 | 85-92 | **168.4 / 166.0** | 41.4 % and rising (219 in flight, falling) |
| GLM cache only, new config | on | 6.3 | 158-161 | 169.1 / 166.7 | 53.2 % (fills crowd the stock split's PCIe handoffs) |
| Flash-Next production shape (MTP, cache 12500) | off | 52.9-54.8 / 45-47 / 38-40 | 58-62 | 298-325 / 334 | - |
| same | on | 45.5-46.0 / 37.6-37.8 / 32.3 | 71-73 | 367-371 / 372 | - |
| same, STEP_MB 96 | on | 49.9 / 44.1 / 35.4 | 64-66 | 372 / 370 | - |
| Flash-Next stock shape (cache off) | off / on | identical texts, 4 arms | 49-56 (lottery) | 262 -> **313-315** | - |

Verdicts: L1 (pinning) is correct and byte-identical, buys +11-31 % prefill everywhere, doubles the GLM fill rate, and
is NOT yet a decode win on the production shape (fill-stream PCIe load + an unexplained ~6 ms); it stays opt-in. L2
(valve) works. L3 must become path- and step-aware before pinning can go default. GLM decode on one V100 is now bounded
by the serial GPU per-layer floor (~34 ms) plus the miss work the churning LRU leaves (~48 ms): the next levers are L5
(settled cache: profile + frequency prior + per-layer shares) and L7 (GPU floor), with MTP to amortize the floor.

### 6.7 Decisions (2026-10-11, user: "do your best judgement based on facts") and the S7.2 design

**Facts gathered (web, 2026-10-11).** Upstream merged its own GPU expert cache on 2026-10-07 (PR #29887, am17an:
`--moe-cache-mib N`, LRU of uploaded misses per layer bank, <= 32-token batches, single device, misses copied from
pageable mmapped memory; Qwen3.8-Flash-Next Q4_0: RTX 4090 25.0 -> 39.4-40.7 t/s at 72-77 % hits, RTX 5090 30.8 ->
54.5-67.8 at 77-89 %). The earlier draft PR #27861 (per-layer LRU, 48 slots per layer +31 %) was never merged. On eviction
policy the literature says: LRU is a strong baseline (SeqMoE: LRU ~60 % at 15 % residency; one Qwen3-30B trace study
has LRU 65.9 % vs LFU 60.1 % at a 13.4 % budget); hybrids of recency + frequency (HOBBIT's composite score, the LFRU
proposals) beat single-signal policies by single digits; the large gains (SeqMoE 85 % at 15 % residency) come from
PREDICTING the next step's experts, not from eviction. Maya's own note on GLM: "the misses are capacity, not policy".
On the GPU floor: the fused hyper-connection / Sinkhorn ops (upstream #25585, 29k -> 8k graph nodes) are already in our
port (7,870 nodes at bs = 1); the glm5next indexer fix #28729 (fused score op, avoids a `gridDim.y` overflow at
n_kv >= 262,144) is NOT in our port - needed before anyone serves GLM above 256k context.

**Decisions.**
1. Pin route: (a) in-place registration - built, byte-identical, keep. (b) dropped.
2. Pin default: stays opt-in until S7.2's budget rule removes the production-shape verify-step loss; then default-on for
   serves whose device registers successfully (the loader already falls back).
3. Policy: no wholesale LRU replacement (the evidence does not support a big win, and Flash-Next production is tuned on
   LRU). S7.2 adds, opt-in: (i) a recency + frequency eviction score (`LLAMA_MOE_CACHE_POLICY=lfru`), (ii) a routing
   profile file for warm start and per-layer slot shares (`LLAMA_MOE_CACHE_PROFILE=path`: written at teardown, read at
   create), (iii) frequency-aware admission (a miss must out-demand the victim's heat) to stop the 65-per-step churn.
   Expected: +5-15 hit-rate points and far fewer fills per step; measured, not assumed.
4. GLM serving config: `-ncmoe 45`, reserve 3,072 (+ draft head when MTP), `-ub 4096`.
5. Fill budget (L3): a fraction of the step, path-aware: with the doorbell the per-step byte cap is
   `min(STEP_MB, 0.35 x last_step_ms x 11 GB/s)`; without the doorbell (stock split handoffs share the link) 0.10 x;
   `LLAMA_MOE_CACHE_STEP_MB` stays as a hard ceiling. The step time comes from the cache's own step clock.
6. The mainline question: build current upstream master (aa94f2086, includes #29887) for sm_70 and run GLM on the X99
   with `--moe-cache-mib` at the same budget, same prompts - the fork vs mainline number is measured on the same box.
7. GPU floor (L7): first measure it with `LLAMA_MOE_DOORBELL=2` (timing-only executor: the step without CPU work = the
   floor), then decide between fusion work and leaving it to MTP amortization. Port #28729 regardless.

**S7.2 increments.** (a) L3 budget rule; (b) LFRU score + frequency-aware admission (opt-in); (c) profile write/read,
warm start, per-layer shares (opt-in); (d) port #28729; (e) window: GLM lfru+profile two-run pair (cold writes the
profile, warm reads it), Flash-Next production pinned with the new budget rule (target: 58 ms step AND 372 prefill),
`DOORBELL=2` floor measurement, mainline GLM with `--moe-cache-mib`.

### 6.8 S7.2 work log

- 2026-10-11 ~22:05: built in the worktree (`src/llama-moe-cache.{h,cpp}`, `src/llama-context.cpp`, env-gates rows,
  wizard gates 150):
  - **L3** fill budget = `min(STEP_MB, share x step x PCIE_GBPS)`; the step is the cache's own clock (EMA of the interval
    between `step()` calls, gaps > 2 s ignored); share 0.35 with the doorbell (`set_doorbell_active` from the context after
    the doorbell is created), 0.10 on the stock split path; `LLAMA_MOE_CACHE_FILL_SHARE` overrides, `LLAMA_MOE_CACHE_PCIE_GBPS`
    (11) sets the rate. The stats line now prints the applied cap and the step clock.
  - **LFRU** (`LLAMA_MOE_CACHE_POLICY=lfru`): victim = least aged heat, oldest use among equals; a miss is admitted only
    when its demand count (now aged every 64 steps like the heat) exceeds the victim's heat (`admit-skipped` counter).
  - **Profile** (`LLAMA_MOE_CACHE_PROFILE=path`): per-layer per-expert use counts accumulated every step; written at
    teardown (tmp + rename); at create: slots per layer by global greedy popularity (every layer keeps `min_slots`), each
    layer pre-filled with its top experts, seeded hot (`hot_uses + 1`), counts carried over so runs accumulate.
  - Gates: R0 CPU build OK, R1 `test-moe-doorbell` ALL OK + `test-llama-archs` all OK; R2 off-only leg sha `14dfebb9` = reference; image `164p6` building;
    upstream aa94f2086 (with its `--moe-cache-mib` cache) building as `local/llama.cpp.upstream:v100-aa94f2086` for the
    same-box comparison. Window script `~/bench164/164-s72.sh` (6 arms, see its header).
- 2026-10-11 22:20-22:27 X99 (`164p6`): **GPU floor** (`LLAMA_MOE_DOORBELL=2`, the executor answers zeros at once): **43.9 /
  46.0 ms per step = 22-23 t/s** - the ceiling of plain decode on one V100 with today's graph; the executor's "wait" is
  39 ms of it. Side result: the new budget rule capped the fills at ~170 MiB per 46 ms step (17 experts) and the cache
  reached **55 % hits** - higher than the 41 % of the 66-fills-per-step run: the aggressive fills were evicting useful
  experts. **LFRU cold** (pinned, doorbell, no profile): **12.7 / 12.4 / 12.9 t/s** (78-80 ms per step; LRU pinned 10.9 /
  11.5 / 11.7), hits 47.5 % cumulative (LRU 41.4 %), fills 30 per step (LRU 66), misses 4.4 of 8 per layer (LRU 4.85),
  3,309 admissions refused, CPU work 43.6 ms, wait 31 ms; prefill 166.9 / 164.4. **Bug found:** the bench teardown used
  `docker rm -f` (SIGKILL), so the destructor never ran and NO profile was written; the "warm" arm of this window is a
  second cold LFRU run. Fixed the bench (`docker stop -t 120` first) and chained a cold + warm pair after the window.
- 2026-10-11 22:27-22:34 X99 (`164p6`, pinned, doorbell, budget rule on): **LFRU repeat** 12.9 / 12.3 / 12.7 t/s, hits
  48.0 %, fills 30 per step, misses 4.35 of 8 per layer, 3,043 admissions refused; **LRU + the budget rule** 12.6 / 12.8 /
  13.1 t/s, hits 46.5 %, fills 30 per step, misses 4.45. So against yesterday's LRU at 66 fills per step (10.9-11.7 t/s,
  41 % hits): the **budget rule is worth +14 % decode** with a third of the PCIe traffic, and the **policy adds ~1.5 hit
  points**, inside the noise of the step time - as the literature said, policy is single digits; the churn was the loss.
  The profile warm start (shares + pre-fill) is the untested part of L5; its pair runs after this window.
- 2026-10-11 22:34-22:36 X99 (`164p6`): **Flash-Next production shape, pinned, with the budget rule**: 71.3 / 72.6 /
  72.8 ms per verify step - unchanged from pinned-without-the-rule (72), texts identical to the earlier pinned runs
  (`94242638` / `d10fdc08` / `84786315` = the same admissions), prefill 369.1 / 372.1. So on this shape the fills never
  reached the budget; the 14 ms is not the fill volume. Next hypothesis (6.8): the table writes - every changed layer
  did two synchronous `ggml_backend_tensor_set` copies per step (up to 96 on GLM, ~2 x 48 on Flash-Next), and with
  pinned fills the copy engine always has 2.5-10 MB DMAs in flight for a synchronous copy to queue behind. Change:
  all id tables of a device now live in ONE device tensor (per-layer views) with a host shadow; `step()` uploads each
  dirty block once (97 KB). Image `164p7`; test chained after the profile pair (`164-s72c.sh`: Flash-Next pinned,
  GLM LRU pinned).
- 2026-10-11 22:36-22:44 X99: **mainline llama.cpp (upstream master aa94f2086, 2026-10-10, with its own expert cache
  merged 10-07) on GLM-5.3-Flash, same file, same box, same prompts, `-ngl 99 -cmoe --moe-cache-mib 16893` (= the fork's
  slot budget), `-fa on -c 32768 -t 40 -ub 4096 -ctk/-ctv q8_0`**: its cache took 16,883 MiB for 120.9 GB of host experts;
  decode **3.50 / 4.16 / 4.38 t/s** (285 / 240 / 227 ms per step, warming), prefill **132.7 / 145.8 t/s**. The fork on the
  same arms: **12.6-13.1 t/s** decode, **167-171 t/s** prefill. Reading: mainline's cache uploads every missed 10.48 MB
  expert over PCIe from pageable memory on the compute stream before it can run it, so at GLM's miss volume the step is
  a PCIe wait; the fork computes the misses on the CPU under the doorbell and fills the cache by DMA in the background.
  The user's 2026-09-25 mainline run without the cache was 7.15 t/s: on this box and model, mainline's new cache is a
  regression, and the fork is 1.8x mainline-without-cache and 3x mainline-with-cache on decode, 1.15-1.3x on prefill.
- 2026-10-11 22:45-22:55 X99 (`164p6`, graceful stop fixed): **profile pair.** Cold (writes): 13.1 / 12.4 / 12.8 t/s,
  hits 48.1 %, profile written (33 KB, 42 x 288 counts). Warm (reads): the profile applied (`slots per layer 8-49`,
  1,345 experts pre-filled), decode 12.6 / 12.1 / 12.5 t/s, prefill 180.3 (4k). Ramp: warm **42.0 % at step 64** vs cold
  36.2 %, but warm plateaus at 44.5 % with only ~1,314 resident vs cold's 1,590 and 48 %: the slot plan LOST ~250 slots.
  Cause: the plan counted slots with the FIRST layer's slab, and the GSQ file quantizes the early MoE layers wider
  (layer 3's slab is ~12.4 MiB vs ~10.5 for the rest), so the byte budget was under-spent. Fixed: the greedy walk now
  budgets bytes with each layer's own slab. **The bigger finding, from the profile itself:** GLM's routing is only
  mildly skewed - per layer the top 38 experts (13 %) cover a median **45 %** of uses (range 23-56 %), the top 80 (28 %)
  69 %, half the experts 90 %. A 1,600-slot cache therefore caps near **~48 % hits even with perfect foresight**, which
  is where LRU, LFRU and the warm start all land. On one V100 the cache is at its ceiling; a second card (29 % of the
  experts) would put the ceiling near 70 %, a third near 87 %. This is Maya's "misses are capacity, not policy" measured
  on our file. What is left on one card: the GPU floor (44-46 ms per step) and MTP amortizing it.
- 2026-10-11 22:53-22:55 X99 (`164p7`, coalesced id tables): Flash-Next production shape pinned **72.2 / 73.2 / 73.0 ms**
  per verify step, same texts (`94242638` / `d10fdc08` / `84786315`), prefill 371.8 / 373.0. Unchanged: the per-layer table
  copies were not the cause either (the coalescing stays - one copy per step is right regardless). Remaining hypothesis:
  copy-engine head-of-line blocking - with page-locked sources every fill is a DMA on the H2D engine, and the step's own
  small host->device transfers (batch inputs, masks, the draft head's exchange) wait behind the 2.5-10 MB copy in flight;
  the earlier `STEP_MB 96` arm (fewer fills) recovered half of the 14 ms, consistent with "proportional to fill volume".
  Change (`164p8`): uploads issued in 512 KiB chunks (`LLAMA_MOE_CACHE_FILL_CHUNK_KB`, 0 = whole), so the longest wait
  drops from ~230 us (Flash-Next expert) / ~1 ms (GLM) to ~50 us. Test chained: pinned default chunks, pinned with fills
  off (`STEP_MB=1`: the control that must show ~58 ms if DMA volume is the cause), pinned 128 KiB chunks.
- 2026-10-11 23:05-23:12 X99 (`164p8`, chunked uploads): Flash-Next production shape pinned: 512 KiB chunks **72.0 /
  73.5 / 73.5 ms**, 128 KiB chunks 73.7 / 74.8 / 75.3 (more calls, slightly worse), same texts; prefill 370-376. The
  "fills off" control (`STEP_MB=1`) is not a control: with no fills the cache stays empty and the step is ~100 ms (the
  no-cache cost). So three mechanisms are now excluded for the 14 ms: fill volume at the budget, the per-layer table
  copies, and copy-engine head-of-line blocking. The chunking stays (harmless, prefill a touch better) at 512 KiB.
  Next: the production shape pin OFF vs ON with the cache and doorbell counters visible (`-lv 4`) - whether the
  executor's wait (GPU side) or its work (CPU side) carries the 14 ms (`164-s72e.sh`, chained after the graph dump).
- 2026-10-11 23:12 X99 (`164p8`, `GGML_SCHED_DEBUG=2 --verbose`, one decode with cache + doorbell): **the GLM decode graph
  is 5,073 nodes in 3 splits** (~113 per layer). By op: MUL_MAT 684, ADD 639, MUL 470, SCALE 438, SIGMOID 324, GET_ROWS
  319, RMS_NORM 305, CPY 248, CLAMP 216, CONT 154, CONCAT 135, MUL_MAT_ID 126, SSM_CONV 102, SILU 102, the fused
  hyper-connection ops 3 x 90, SWIGLU 87, SUM_ROWS 53, ARGSORT 53, SET_ROWS 44, DIV 42, MOE_RING 42, MOE_JOIN 42,
  GATED_DELTA_NET 34, FILL 33, REPEAT 23, NORM 11, SOFT_MAX 11, the indexer op 11. About 2,900 of the 5,073 nodes are
  element-wise glue (ADD / MUL / SCALE / SIGMOID / CLAMP / CPY / CONT / CONCAT / RMS_NORM / SILU), i.e. ~65 tiny kernels
  per layer; at ~3-4 us each inside a CUDA graph replay on the V100 that is ~10-12 ms of the 44-46 ms floor, before any
  real compute. The KDA gate arithmetic is the largest single source (SIGMOID 324 = ~9 per KDA layer, with the SCALE /
  CLAMP / MUL around them), then layout copies (CPY + CONT 402) and CONCAT (135, 3 per layer). This is the L7 input:
  a fused KDA-gate kernel and conv-state concat would remove ~1,500 nodes; the dump is in `X99:~/bench164/glm-graph-dump.txt`
  (23 graphs, the last one is the decode graph).
- 2026-10-11 23:13-23:19 X99 (`164p8`, production shape with counters, `-lv 4`): **pin OFF**: 57.5 / 59.5 / 58.4 ms, cache
  hits 82.7 %, fills ~105 per step at the budget cap (199-206 MiB), doorbell misses 8.15 per layer (6.4 distinct),
  **wait 33.2 ms + work 17.7 ms** per verify step. **pin ON**: 71.6 / 73.0 / 73.1 ms, hits 82.4 %, fills ~110 per step,
  misses 7.97 per layer, **wait 49.4 ms + work 17.1 ms**. Same cache behaviour, same CPU work: the whole 16 ms is on the
  GPU side between the layers' rings - the GPU takes longer to reach each layer's ring kernel when the expert memory is
  page-locked and fills are DMA. GLM does not show it because its step is CPU-bound (the executor's work hides the GPU
  side). Two isolating pairs chained (`164-s72f.sh`): MTP shape with the cache OFF (pin off / on: pinning alone?), and
  the cache + a timing-only executor (`DOORBELL=2`, pin off / on: the GPU side with fills but no CPU work).

### 6.9 L7 design: the GPU floor of the GLM decode step (2026-10-11, design before code)

**What the floor is.** With the executor answering at once (`DOORBELL=2`) a GLM decode step takes 44-46 ms on the V100,
of which the executor-visible per-layer serial part is 39 ms. The decode graph has **5,073 nodes in 3 splits** (one GPU
split carrying all 45 layers; ~113 nodes per layer). 3,269 of them (64 %) are element-wise glue: ADD 639, MUL 470,
SCALE 438, SIGMOID 324, RMS_NORM 305, CPY 248, CLAMP 216, CONT 154, CONCAT 135, SILU 102, SWIGLU 87, SUM_ROWS 53, DIV 42,
FILL 33, REPEAT 23. The real work is MUL_MAT 684 (the dense GEMVs: ~10 GB of weights per token = ~11 ms of HBM time),
MUL_MAT_ID 126 (cached experts), SSM_CONV 102 + GATED_DELTA_NET 34 (KDA), the fused hyper-connection ops 270, the
indexer 11 + ARGSORT 53, and MOE_RING / MOE_JOIN 42 each. Inside a CUDA-graph replay each node still costs the GPU
front end ~2-3 us plus the kernel's own minimum (~2-3 us for a tiny element-wise kernel), so the glue alone is
~10-15 ms of the 44, and the MUL_MAT GEMVs on 1 row are latency-bound launches too (684 x ~15 us = ~10 ms, above their
HBM time). Budget of the floor, estimated: GEMV weight reads 11 + GEMV launch overhead ~5 + glue 10-15 + KDA / hc /
indexer kernels ~6 + ring / join handoffs 42 x ~0.1 = ~4 -> 36-41 ms; measured 44-46.

**Where it can go (targets, estimated savings on the V100).**
| # | target | nodes removed | est. ms per step | how |
|---|---|---|---|---|
| F1 | the KDA gate chain: SIGMOID / SCALE / CLAMP / MUL / ADD around `GATED_DELTA_NET` (~9 sigmoids + ~20 glue per KDA layer x 34) | ~900 | 3-4 | one fused `kda_gate` CUDA kernel (inputs: the projected gates; outputs: beta, alpha / decay, the clamped gate) - math from `glm5-next.cpp` `build_layer_kda`, bit-identity gate on the CPU path |
| F2 | conv-state CONCAT + CPY/CONT around `SSM_CONV` (3 per KDA layer) | ~300 | 1-1.5 | let `SSM_CONV` read the state and the new tokens from two sources (a strided-source variant), drop the concat |
| F3 | RMS_NORM + MUL (+ ADD) pairs not caught by the CUDA fusion today (305 norms vs ~45 x 4 expected fusions) | ~150 | 0.5-1 | check which pairs miss `ggml_cuda_can_fuse` (non-contiguous or a CPY in between) and reorder the graph build |
| F4 | the routing chain per MoE layer: SOFT_MAX / SUM_ROWS / DIV / ARGSORT / GET_ROWS / the two cache-table GET_ROWS | ~250 | 1-1.5 | a fused top-k-with-tables kernel (ids -> gpu/cpu slot ids in one pass) |
| F5 | 1-row GEMV launch overhead: the per-layer attention / indexer projections (q_a, q_b, kv_a, k, indexer q/k/gate: ~8 separate small GEMVs) | - | 2-3 | concatenate the weight matrices at load into one GEMV per group where shapes allow (the usual "fused qkv" trick), or MMQ batching |
| F6 | ring / join handoff: the join kernel's poll loop and the ring's copies | - | 1-2 | poll with a bounded back-off; one ring op per layer pair where the executor can batch two layers (design question) |

Order: F1 + F2 (biggest, local to the KDA layer, measurable per layer with the floor arm), then F3 (cheap), then F4 / F5.
Expected: 44-46 -> ~34-36 ms per step = ~28 t/s plain ceiling on one V100; with MTP (2.6 tokens per 4-row step whose
GPU side grows little) and the cache at its 48 % ceiling, the MTP step would be ~35 + CPU misses for 4 rows (~20
distinct experts x 52 % x 42 x 10.48 MB = 4.6 GB -> ~105 ms) - CPU-bound again. So on ONE card, F1-F6 move plain decode
from 12.8 toward ~16-18 t/s (the CPU miss work of ~43 ms stays the long pole), and the second V100 (70 % hits -> ~25 ms
of CPU work) plus the floor work is what reaches the 35 band with MTP. The floor work pays on every model that shares
the ops (Flash-Next's KDA layers, MiMo, DeepSeek-V4's hc), which is why it is worth doing regardless of GLM.

**Gates for the floor work:** byte-identity of the fused ops against the unfused graph on the CPU build (R2 style, the
trunc vehicle has KDA layers), the Flash-Next R3 identity + speed, the `DOORBELL=2` floor arm on GLM before / after each
increment, and the Kepler battery (sm_37 builds of any new kernel).

**Pinning decision, pending `164-s72f.sh`:** the +16 ms is on the GPU side between rings with identical fills and CPU
work. If the MTP shape without the cache shows it too -> the registration itself (GPU-side host mapping of 127 GB) slows
the GPU's host accesses (ring / join / inputs) and pinning should register ONLY the expert tensors' ranges actually used
by the fills (a per-slab registration list instead of the whole mapped file) or stay prefill-only; if only the
cache + doorbell shape shows it -> the DMA stream vs the GPU's host accesses on the link, and the fix is scheduling the
fills into the CPU-work phase of each step (issue copies when the executor is busy, pause them while the GPU runs).
- 2026-10-11 23:18-23:25 X99 (`164p8`, isolating pairs): **MTP shape, cache OFF**: pin off 110.8 / 108.4 / 108.5 ms, pin
  on 112.1 / 111.4 / 112.0, identical texts (`5e2c7009` / `2274242e` / `419fbac3`) - **pinning alone changes nothing**.
  **Cache + doorbell in timing-only mode (zero CPU work)**: pin off **49.5 / 51.0 ms** (executor wait 41.3 ms), pin on
  **59.2 / 64.3 / 64.8 ms** (wait 54.6 ms) - **the DMA fill stream slows the GPU's own progress by 10-13 ms per step
  with no CPU involved.** Mechanism (fits every observation): unpinned, each `cudaMemcpyAsync` from pageable memory
  blocks the worker until it is staged, so at most one copy is ever queued; pinned, the worker enqueues a whole step's
  batch (~110 experts, 1,650 chunk commands) on the copy engine at once, and the compute stream's own small
  host->device copies (the step's inputs between graph launches) wait behind that queue whenever the two streams share
  a hardware channel (CUDA maps streams onto 8 connections by default). Chunk size does not matter (same bytes queued),
  table coalescing does not matter, the fill BUDGET does (fewer bytes queued -> `STEP_MB 96` recovered half). Two fixes
  queued: (1) no code - `CUDA_DEVICE_MAX_CONNECTIONS=32` (own channels; control `=1`), `164-s72g.sh`; (2) code, `164p9`:
  the worker bounds the uploads in flight (`LLAMA_MOE_CACHE_FILL_DEPTH`, default 1 expert) by synchronizing after each,
  keeping DMA (no CPU memcpy) but never more than one expert ahead of the compute stream's copies.
- 2026-10-11 23:25-23:29 X99 (`164p8`, pinned production shape): `CUDA_DEVICE_MAX_CONNECTIONS=32` 72.2 / 73.5 / 73.5 ms
  (wait 49.1) = no change; `=1` **64.0 / 64.6 / 63.5 ms (wait 39.7)** = 8 of the 14 ms back, texts changed (admission
  timing). So the GPU-side stall depends on how the fill commands and the compute stream's commands are ordered on the
  device's queues: with one connection they interleave in issue order, with separate channels the fill batch gets ahead.
  The bounded-depth worker (`164p9`, one expert queued at a time) is the proper fix; its test is chained.
- 2026-10-11 23:35-23:38 X99 (`164p9`, fill depth 1): **Flash-Next production shape, pinned: 56.7 / 57.6 / 56.4 ms per
  verify step, decode 55.1 / 49.9 / 39.1 t/s, prefill 377.0 / 377.2; executor wait 33.5 ms + work 15.7.** Unpinned on the
  same image: 56.8 / 57.6 / 57.2 ms, 56.3 / 49.4 / 38.6 t/s, prefill 325.9 / 335.1, wait 32.8 + work 16.9. **The pinned
  GPU-side stall is gone** (wait 49 -> 33.5 ms), the depth bound costs the unpinned path nothing, and pinning now gives
  the production shape +13 % prefill (334 -> 377) at an equal or slightly better verify step. The mechanism was the fill
  batch queued ahead of the compute stream's own host->device copies; one expert in flight at a time keeps the DMA
  path and removes the wait. **Decision: pinning can go default-on** once the GLM arm confirms its fills still land
  (chained) and the Kepler build is checked; the roll itself is the user's call (S8).
- 2026-10-11 23:38-23:42 X99 (`164p9`): GLM pinned LRU with fill depth 1: **12.5 / 12.7 / 12.9 t/s**, prefill 168.4 -
  unchanged: the depth bound does not throttle GLM's fills (the budget rule already caps them at ~25 experts per step).
- 2026-10-11 23:40: **pinning default rule built (`164p10`)**: the loader page-locks the host weights unless an explicit
  `GGML_CUDA_REGISTER_HOST=0`, and by default only when they take at most HALF of the machine's RAM (page-locked memory
  is not reclaimable; the page cache and other tenants need the rest); `=1` forces it. The ggml-side function now refuses
  only an explicit `0`. Consequences on this fleet: Flash-Next on the X99 (45 GB of 251) pins by default; GLM on the X99
  (126.85 GiB vs a 125.5 GiB half) does NOT - its configs set `GGML_CUDA_REGISTER_HOST=1` explicitly; Flash-Next on the
  K80 box (45 of 78 GB) does not, so the Kepler battery sees no change from pinning. Validation chained (`164-s72j.sh`):
  production default vs `=0`, stock-shape identity default vs `=0`, GLM default (expect "not page-locked" + the hint).
- 2026-10-11 23:43-23:47 X99 (`164p9`): **GLM + MTP head on the settled cache** (pinned, depth 1, budget rule, LRU; the
  head takes 5.9 GB so the cache gets 11,262 MiB = ~1,070 slots): **11.8 / 12.2 / 11.9 t/s**, 223-243 ms per 4-row verify
  step, 2.9 tokens per step (drafts accepted 64 %, 167/261), hits 41 %, doorbell misses **20.2 per layer** (16.6 distinct
  experts per layer per step), work **168 ms** + wait 48 ms; prefill 166.4 / 162.6. Plain decode on the same stack is
  12.5-12.9. So on one V100 MTP is CPU-bound as the model said (section 6.9): a 4-row step touches ~16-20 distinct
  experts per layer and the cache covers 41 % of them; the 168 ms of miss work is the step. MTP pays when the miss work
  per step falls below the GPU side (~50 ms): that is the second V100 (hits ~70 % and no head on the main card) or a
  smaller draft width. With the head on card 2 and 70 % hits: ~8 distinct misses per layer -> 3.5 GB -> ~80 ms CPU vs
  ~50 ms GPU -> ~2.9 tokens per 85 ms = ~34 t/s - the 35 target, on two cards, with today's code plus the floor work.

### 6.10 S7.2 result table (X99, one V100, 2026-10-11 evening; fork images 164p6-p9, upstream aa94f2086)

| arm | decode t/s | ms per step | prefill 4k / 16k | notes |
|---|---|---|---|---|
| GLM, GPU floor (`DOORBELL=2`, zero CPU work) | (22-23 ceiling) | 43.9 / 46.0 | 170.6 / 166.5 | the serial GPU side of the step; 5,073 nodes, 64 % glue |
| GLM, LRU, pinned, big fills (10-10 config) | 10.9 / 11.5 / 11.7 | 85-92 | 168 / 166 | hits 41 %, 66 fills per step, churn |
| GLM, LRU + budget rule (0.35 x step) | 12.6 / 12.8 / 13.1 | 70-79 | 169 / 166 | hits 46.5 %, 30 fills per step |
| GLM, LFRU (x3 runs) | 12.3-13.1 | 70-81 | 164-167 | hits 47.5-48.1 %, 30 fills, ~3,300 admissions refused |
| GLM, LFRU + profile warm start | 12.1-12.6 | 74-83 | 180 / 177 | ramp 42 % at step 64 (cold 36 %); plateau limited by a slot-plan bug (fixed in p8) and by the skew ceiling |
| GLM, LRU, pinned, fill depth 1 (p9) | 12.5 / 12.7 / 12.9 | 71-80 | 168 / 166 | hits 46.5 %; the depth bound costs nothing |
| GLM + MTP head (p9) | 11.8 / 12.2 / 11.9 | 223-243 per 4-row step | 166 / 163 | 64 % accepted, 20 misses per layer per step, work 168 ms: CPU-bound |
| **mainline llama.cpp, same file, `--moe-cache-mib 16893`** | **3.5 / 4.2 / 4.4** | 285 / 240 / 227 | **133 / 146** | its misses upload synchronously over PCIe |
| Flash-Next production, unpinned | 53-56 / 45-49 / 37-40 | 57-59 | 298-326 / 334-337 | the production baseline |
| Flash-Next production, pinned, full batch queued (p5-p8) | 45-46 / 37-38 / 32 | 71-75 | 367-376 / 371-375 | the DMA batch ahead of the compute stream's copies |
| Flash-Next production, pinned, fill depth 1 (p9) | **55.1 / 49.9 / 39.1** | **56.4-57.6** | **377 / 377** | fixed: equal step, +13 % prefill |
| Flash-Next stock shape, pin off / on | identical texts | 49-56 (host lottery) | 262 -> 313-315 | byte-identity of pinning |
- 2026-10-11 23:56 - 2026-10-12 00:06 X99 (`164p10`, pinning default-on rule): **production shape, no switch set: the loader
  page-locked 71.37 GiB (the two Flash-Next shards) in 2.7 s + the draft head's 0.63 GiB; 56.2 / 59.4 / 58.1 ms per verify
  step, decode 53.5 / 46.4 / 36.4 t/s, prefill 376.0 / 376.0.** Explicit `=0`: 57.6 / 58.2 / 57.0 ms, 56.3 / 49.4 / 38.4
  t/s, prefill 325.4 / 334.8. **Stock shape** default vs `=0`, four arms: texts identical (`b016699d` / `7a37c275`, all
  True), prefill 315 / 316 vs 256 / 262. **GLM default**: `host weights 126.9 GiB exceed half of the 251.6 GiB RAM - not
  page-locked (GGML_CUDA_REGISTER_HOST=1 forces it)`, 11.7 t/s / 130 prefill = the unpinned numbers, as designed (GLM
  configs set `=1`). Strata restarted 00:06.
- 2026-10-11 23:55 - 2026-10-12 09:22 coordinator: the Kepler battery (`151-kepler/164-r6-p10.sh`, image
  `164p10-kepler`) ran its three KL legs (floor / static / dyn: mean KLD 0.000097 +- 0.000009, max 0.0158 - the
  reference class) and pass 1 of the "off" probe arm (17/17 correct, 15.4-32 t/s), then the coordinator froze at ~23:57
  with EXT4 warnings on `nvme0n1p4` in the kernel log (`mpage_prepare_extent_to_map`, the docker / work partition) and
  was rebooted at 09:22. The battery was cut; rerun started 09:35 on the rebooted box. Not a code event.
- 2026-10-12 09:35-10:05: **Kepler battery rerun on `164p10-kepler`** (K80, Qwen3.6-35B-A3B vehicle, `-ncmoe 40`): KL legs
  floor / static / dyn mean KLD 0.000097 +- 0.000009 (reference class); cache-off probes 17/17 ok, 17/17 sha-identical
  to the 2026-09-27 reference; cache-on probes 33/34 ok then 34/34 in three more runs (the one miss = the known #16
  keyword flake), sha-identical 28/34 against the reference AND between any two runs (A==B 28/34, unpinned C==ref
  29/34): the three longest probes (#14 binary search, #15 planets, #16 the Elias story; 320-400 tokens) diverge after
  their first ~100 tokens because the fill budget is now a share of the measured step time, which moves cache
  admissions (GPU vs CPU expert placement, different rounding) between runs - on 10-10 with the fixed 384 MiB cap the
  K80's fills were regular enough for 34/34. Texts coherent and correct. Verdict: green on quality and correctness; the
  cache-on sha identity sub-gate is retired (the X99 cache-on shapes never had it). **ROLLED** at 10:05 with the user's
  go: `:latest` = 164p10, `:kepler` = 164p10-kepler, launchers recreated and verified, old tags removed (deploy skill).

## 7. L7: the GPU floor, implementation plan (2026-10-12, design before code)

The user's go (2026-10-12 ~14:20): "Then do the gpu floor work". This section turns the 6.9 design into a plan built on
measured facts, then logs the increments. Contract unchanged: no regression on the production shapes, byte identity where
the ops allow it, every increment gated before any roll.

### 7.1 Facts measured today (X99, one V100, GLM-5.3-Flash GSQ-RCO 3.5-bit, `-ncmoe 45`, pinned, cache, `LLAMA_MOE_DOORBELL=2`)

- **The floor arm**: 43.5 / 44.9 / 44.0 ms per step (22.3-22.9 t/s) in three runs today - the number 6.9 starts from.
- **Upstream's multi-stream optimizer (`GGML_CUDA_GRAPH_OPT=1`)**: 45.2 / 44.1 / 44.6 ms - no change. It only forks on an
  `attn_norm` tensor used exactly 3 times (q/k/v of a plain attention layer); GLM's `attn_norm` feeds 6 consumers
  (q/k/v projections, f_a, beta, g_a), so it never triggers. Lever closed.
- **The dense weight traffic per step is 9.0 GB over 684 `MUL_MAT` launches** (from the decode graph dump, src0 bytes
  summed): attn_q / k / v 1.16 GB each (34 KDA layers), attn_output 1.9 GB, the shared expert 3 x 0.28 GB, `output`
  0.64 GB, the indexer 0.23 GB, q_b / k_b / v_b 0.5 GB (11 attention layers), ssm f_b / g_b 0.1 GB. At the V100's
  ~800-900 GB/s that is **10-11 ms of unavoidable HBM time** per token; the cached experts add ~1.7 GB (48 % of
  8 x 42 x 10.48 MB) = ~2 ms. So ~13 ms of the 44 is memory traffic; the other ~31 ms is launch latency, tiny kernels
  and handoffs - the part the floor work can take.
- **The fork already fuses at run time** (so the 5,073 graph nodes overstate the launches): rms_norm + mul (+ add),
  chains of up to 8 adds / muls (the expert sum), the top-k routing block (sigmoid + bias + argsort + get_rows + sum /
  clamp / div + scale -> one `topk_moe` kernel), gated_delta_net + the state cpy, ssm_conv + silu, unary + mul
  (silu / sigmoid / softplus), gate + up GEMV + GLU (mmvq / mmvf), GEMV + bias, rope + set_rows. The kernel-level
  count is therefore the only honest inventory; it comes from Nsight (below).
- **Nsight on this fleet**: the container needs `--cap-add=SYS_PTRACE` (without it the report has no CUDA data), and
  the CUDA-12-era build (`nsight-systems-2025.1.3`): 2025.3.2 bundles CUPTI 13.1, which rejects Volta
  (`CUPTI_ERROR_INVALID_DEVICE`; CUDA 13 dropped sm_70). Runner: X99 `~/bench164/164-nsys.sh`, image
  `llamacpp-prof:164p10-nsys` (the rolled server image + nsys, deletable).
- **Per-layer node inventory** (decode graph, one token): a KDA + MoE layer has 108-112 nodes, an attention + MoE layer
  118-122. In a KDA layer: hyper-connection pre / post gate glue 16 (4 chains of MUL, ADD, SIGMOID, SCALE around the
  fused `DSV4_HC_*` ops) + 4 norms, recurrent-state bookkeeping 8 (two of each: scale-to-zero, gather, gather-extra,
  cpy - the empty ones are skipped by the backend), conv state 6 (3 CONCAT + 3 CPY), KDA gate glue 19 (g1: ADD, MUL,
  SCALE, SIGMOID, SCALE; beta: SIGMOID; q / k L2 norm: RMS_NORM + SCALE x 2; 3 SILU; g2: SIGMOID, MUL, CONT; out:
  CONT, RMS_NORM, MUL), routing 13, cached experts 7 (3 MUL_MAT_ID, 2 CLAMP, SWIGLU, MUL), expert sum 7 ADD + join,
  shared expert 7 (MUL_MAT, CLAMP, MUL_MAT, CLAMP, SWIGLU, MUL_MAT, ADD). An attention layer adds ~40 indexer / k-pool
  nodes (NORM, FILL, CONCAT, SET_ROWS, SOFT_MAX, SUM_ROWS, LIGHTNING_INDEXER, TOP_K, ARGSORT, ARANGE, SUB, EXP, REPEAT).
- **Host note**: the coordinator's root disk is write-throttled today (`/proc/meminfo` reports 148 GB dirty on an 82 GB
  box, writers sit in `balance_dirty_pages`, ~1 MB/s) - the same device as last night's freeze. The L7 build tree lives
  on the X99 (`~/l7/src` = the `164-l7` worktree rsynced, `~/l7/build` in the `llama-devl7` container, CUDA 12.8,
  arch 70); the edits stay in the coordinator worktree `llama.cpp-work/164-l7` (branch `164-l7`, identical to the
  rolled `164-port` tree at its start) for the user's commit.

### 7.2 The kernel-level inventory (Nsight 2025.1.3, floor arm, 406 decode steps, 2026-10-12 14:52)

**4,251 kernel launches per token; 38.4 ms of GPU-busy time per step** against a 44-45 ms step (the ~6 ms difference is
the gap between kernels inside the CUDA graph: ~1.4 us per launch on the V100's front end). By kernel:

| kernel | ms/step | launches/step | us each | what it is |
|---|---|---|---|---|
| `mul_mat_vec_q` Q8_0, 1 row | 9.7 | 261 | 37 (10-737) | the dense GEMVs: attn q/k/v/output, shexp, q_a/q_b, `output` - **9.0 GB/step at ~930 GB/s: at the HBM ceiling, nothing to win here** |
| `mul_mat_vec_q` Q3_K / Q2_K / Q4_K with ids | 8.4 | 125 | 71 / 48 / 42 | the **cached experts** (8 of 288 per layer, 3 matrices x 42 layers): ~28 MB per launch at **~400 GB/s** - the k-quant dot products run at half the bandwidth of Q8_0 |
| `mul_mat_vec_f` F32 + BF16 | 4.8 | 377 | 9-57 | the small projections: hc_fn (F32 1.6 MB x 90), ssm f_a/f_b/g_a/g_b/beta (BF16 0.5-2 MB x 170), gate_inp (F32 4.7 MB x 42), indexer q_b (F32 25 MB x 11), kv_a / k_b / v_b (BF16): 1.3 GB/step at ~270 GB/s - **launch-bound** |
| `quantize_q8_1` | 1.1 | 429 | 2.6 | one activation quantization per quantized GEMV, even when several GEMVs share the input (q/k/v; expert gate/up) |
| `k_bin_bcast` (ADD / MUL) | 1.7 | 593 | 2.9 | the hc gate chains (8 per layer), the KDA g1 chain (2), the expert sum (1, fused), ffn_out adds, weights mul |
| `rms_norm_f32` | 1.7 | 305 | 5.5 | every norm (the hc flat norm x 90, attn / ffn norm x 90, q / k L2 x 68, ssm_o x 34, ...) |
| `k_moe_join` + `k_moe_ring` | 1.7 | 42 + 42 | 29.6 + 11.1 | the doorbell handoff: the join polls the executor's flag and pulls the CPU rows |
| `scale_f32` | 0.8 | 328 | 2.5 | hc chains (4 per layer), g1 (2), the q / k L2 norm (2 per KDA layer: **gone with L7.1**) |
| `unary_op_kernel` (sigmoid, ...) | 0.8 | 361 | 2.2 | hc chains (4 per layer), g1, beta, misc |
| `dsv4_hc_comb` / `_post` / `_pre` | 0.72 + 0.47 + 0.37 | 90 each | 8.0 / 5.2 / 4.1 | the fused hyper-connection ops (comb: one thread per token runs the sinkhorn loop) |
| `k_get_rows_float` (+ `_vec`) | 0.55 + 0.36 | 150 + 36 | 3.7 / 10.1 | the recurrent-state gathers (2 per KDA layer, the 4 MB state copy x 34) and the two cache-table lookups per MoE layer (84) |
| `concat_cont` | 0.46 | 134 | 3.5 | the conv-state concats (3 per KDA layer) + indexer concats |
| `op_clamp_kernel` | 0.40 | 174 | 2.3 | the swiglu limits: gate / up of the cached experts and of the shared expert (4 per MoE layer) |
| `flash_attn_tile`, `gated_delta_net`, `ssm_conv` (+silu), `topk_moe`, `lightning_indexer`, `argsort`, `unary_gated` (GLU) | 0.47 / 0.43 / 0.34 / 0.34 / 0.22 / 0.20 / 0.33 | 11 / 34 / 102 / 42 / 11 / 22 / 121 | | the real work of attention, KDA, routing - fine |
| the rest (set_rows, cpy, fill, soft_max, norm, arange, magma gemm, ...) | ~1.0 | ~250 | | |

The budget the floor work can attack, in order of size: the **expert GEMV kernel efficiency** (8.4 ms at ~400 GB/s;
~4 ms if the k-quant GEMV reached Q8_0's bandwidth), the **small-GEMV launch overhead** (4.8 + 1.1 ms; ~3 ms by
grouping GEMVs that share an input and quantizing once), the **element-wise glue** (bcast + scale + unary + clamp +
concat + get_rows = ~4.8 ms over ~1,800 launches; ~3 ms by chain fusion), the **gaps** (~6 ms, shrinking with the
launch count), the hc comb kernel (0.7 ms single-threaded per token) and the ring / join handshake (1.7 ms). The
dense Q8_0 GEMVs (9.7 ms), the norms (1.7) and the attention / KDA / routing kernels (~2.3) stay. Realistic target:
**44 -> ~30-32 ms per step** on one V100 (plain-decode ceiling ~31-33 t/s; GLM plain with the CPU misses ~15-16 t/s).

### 7.3 Increments and gates (the plan; details per increment are added as each lands)

Method: CUDA-backend run-time fusions first (pattern-match in `ggml_cuda_try_fuse`, one kernel per matched run), no new
ggml ops and no model-graph change unless a fusion cannot reach the pattern - that keeps the CPU path untouched by
construction, and `GGML_CUDA_DISABLE_FUSION=1` gives the unfused CUDA arm for the A/B on the same binary. Build tree:
X99 `llama-devl7` (`~/l7/build`, 3.5 min full CUDA build, incremental in seconds); the serve for gates runs the dev
binaries inside the rolled image (`-v ~/l7/build/bin:/devbins -e LD_LIBRARY_PATH=/devbins --entrypoint /devbins/llama-server`).

| inc | what | pattern -> kernel | expected | gate |
|---|---|---|---|---|
| L7.1 | the q / k L2 norm (ported from upstream) | RMS_NORM + SCALE -> `rms_norm_f32<do_scale>` | 68 launches / step (2 per KDA layer) | test-backend-ops `RMS_NORM_SCALE`, floor arm, fused vs unfused byte identity |
| L7.2 | element-wise chain fusion (generic) | a run of 2-8 nodes of ADD / SUB / MUL / DIV (F32, broadcast src1) / SCALE / CLAMP / UNARY linked through src0, single-use intermediates -> one `k_ew_chain` kernel | the hc pre / post gate chains (4 per layer, 4 nodes each: -540 launches), the KDA g1 chain (5 nodes: -136), the indexer's sub / mul / add (-22): ~-700 launches, ~-2.5 ms with the gaps | test-backend-ops `EW_CHAIN` (hc-like and g1-like shapes), identity with `GGML_CUDA_L7_FUSION=0`, floor arm |
| L7.3 | clamp-aware gate / up GEMV + GLU | `{MUL_MAT, CLAMP, MUL_MAT, CLAMP, GLU}` and the `MUL_MAT_ID` form -> the existing fused mmvq gate / up kernel with the two limits applied in its epilogue | shexp (42) and cached experts (42): -84 GEMV launches, -84 quantizations, -168 clamps: ~-1.5 ms | test-backend-ops (new fusion case), identity, floor arm, Flash-Next R3 |
| L7.4 | shared-input GEMV groups | consecutive `MUL_MAT`s on the same src1 (q / k / v Q8_0; ssm f_a / g_a / beta BF16; the indexer's F32 set) -> one multi-output GEMV launch, one quantization; needs the GLM builder to emit them adjacently (order only, math unchanged) | -170 GEMV launches, -68 quantizations: ~-1 ms, plus better streaming of the three 35 MB matrices | identity (CPU byte-identical by construction), floor arm |
| L7.5 | expert GEMV kernel (k-quant with ids) | **measured (perf3, 8 experts, n_ff 2048 x n_embd 4096): Q8_0 820 / 608 GB/s (gate-up / down), Q4_K 609 / 535, Q2_K 322 / 289, Q3_K 283 / 255** - the k-quant dot products are compute-bound on Volta; the fork already routes sm_70 to the nwarps=2 k-quant table (#153, = upstream's later Turing routing), upstream's newer mmvq work (branchless Q4_K / Q5_K unpack, DGX-Spark prefetch) does not touch Q3_K; a Q8_0 or Q4_K slab copy would move more bytes than it saves (71 / 38 MB vs 28 MB per launch) | a Q3_K / Q2_K kernel rewrite: parked | - |
| L7.4a | merge the three small KDA projections that share `attn_norm` (ssm f_a 128 + g_a 128 + beta 64 rows, BF16) into one [4096 x 320] tensor at load (88 MB) and one GEMV + 3 views in the builder (decode only; n_tokens > 1 keeps the separate GEMVs) | bit-identical by construction (each output row is the same dot product) | -68 launches, ~-0.4 ms | identity on / off, floor arm |
| L7.6 | the float GEMV for small k: `mul_mat_vec_f` maps one row per block, so `ssm_f_b` / `g_b` (k = 128, 8192 rows, BF16, 2 MB) take 16.6 us = 126 GB/s (68 per step = 1.1 ms); `hc_fn` (24 rows x k 16384, F32) 6.9 us = 228 GB/s (90 per step); `f_a` / `g_a` / `beta` (k 4096) 4.4-4.8 us = 220 GB/s | a rows-per-block variant for small k (several rows per 256-thread block) and a split-k for very few rows; changes the summation order (not bit-exact vs today's kernel) -> KL battery decides | ~-1.2 ms | op tests, KL battery, floor arm |
| L7.7 | ring / join handshake, routing table lookups into the ring op, conv concat + state copy, folding the hc gate chains into the comb kernel | later | ~-2 ms | |

Gates for every increment, in order: (1) `test-backend-ops` on the V100 for the new pattern (fused CUDA vs CPU);
(2) **byte identity fused vs unfused on CUDA**: the GLM floor arm (`LLAMA_MOE_DOORBELL=2` = zero expert outputs, so
the step is deterministic) with and without `GGML_CUDA_DISABLE_FUSION=1`, sha256 of the three prompts' texts, and the
same pair on the real path with the cache off; (3) the floor arm time before / after; (4) Flash-Next R3 (production
shape, the pattern fires there too for the GDN q / k norm); (5) the Kepler build + battery before any roll.

### 7.4 L7.2 design: the element-wise chain kernel (design before code)

The matcher runs last in `ggml_cuda_try_fuse` (so every existing fusion keeps priority) and only behind
`GGML_CUDA_L7_FUSION`. From node i it extends while: the op is ADD / SUB / MUL / DIV (F32, src1 broadcastable), SCALE,
CLAMP or a UNARY from the supported list (abs, sgn, neg, step, tanh, elu, relu, sigmoid, gelu, gelu_quick, gelu_erf,
silu, hardswish, hardsigmoid, exp, softplus); the node reads the previous node through src0 (or src1 for ADD / MUL when
the other operand has the chain's shape); every intermediate has exactly one use, is no view and no graph output
(`ggml_node_has_n_uses`), and has the head's shape; the last node is contiguous and no view. 2 to 8 nodes. The head's
src0 may be strided (the hc mixes view), read through its own strides; each binary operand is read with its own strides
and a modulo per dimension (ggml's broadcast rule). One thread per output element walks the op list.

**Bit identity with the separate kernels** is by construction and by two rules: (1) the unary ops reuse the very same
`op_*` device functions as `unary_op_kernel` (the kernel lives in `unary.cu`); (2) nvcc may contract a MUL followed by an
ADD into one FMA inside a fused loop but cannot inside two separate kernels, so the chain uses `__fmul_rn` / `__fadd_rn`
/ `__fsub_rn` for the binary ops (never contracted), the same `a / b` as `op_div` (both files build with
`-use_fast_math`), and `__fmaf_rn(scale, x, bias)` for SCALE, which is exactly the FMA the stand-alone `scale_f32`
kernel compiles to. CLAMP keeps `fminf(fmaxf(x, min), max)`. The gate: identity on the cache-off shape with the
switch on / off, and the op test against the CPU.


### 7.4b L7.6 design: the float GEMV for small k (design before code; not started)

`mul_mat_vec_f` maps **one row per block** (`block_nums = nrows`, block size chosen from k: 64 threads for k = 128),
so `ssm_f_b` / `ssm_g_b` ([128 x 8192] BF16, 2 MB) launch 8,192 blocks of 64 threads that each do a 2-element product
and a block reduction: 16.6 us = 126 GB/s, 68 times per step = 1.1 ms. A small-k path would give a 256-thread block
8 rows (one warp per row, 32 lanes x 4 elements, warp-shuffle reduction only): ~1,024 blocks, ~4-5 us expected,
~-0.8 ms per step; the same path helps `f_a` / `g_a` / `beta` (k 4096, 64-128 rows: too few blocks today) only
through the opposite trick (split-k), ~-0.2 ms. The summation order changes (32 x 4 per warp instead of 64 x 2 plus
a block reduce), so this is NOT bit-exact against today's kernel: the gate is the KL battery (the Qwen GDN vehicles
hit the same shapes) plus the op test, and it stays behind `GGML_CUDA_L7_FUSION`. Decision after gate 5.

### 7.4c L7.7a design: the hyper-connection gates inside the comb kernel (design before code)

Per hc sublayer the graph runs: the comb kernel (sinkhorn on the 16 comb mixes) and two gate chains (pre: mul, add,
sigmoid, scale_bias; post: mul, add, sigmoid, scale) - with L7.2 those are 3 launches per sublayer, 6 per layer,
270 per step. The comb kernel already reads the same `mixes` / `scale` / `base` tensors, so a variant that also
writes the pre and post gates removes the two chain launches: result [hc, hc + 2, n_tokens] (slices 0..hc-1 = comb
as before, slice hc = pre, slice hc + 1 = post); the builder takes three views (hc_pre / hc_post already read their
operands through strides). Bit identity: the CPU variant evaluates `x * scale`, `+ base`, `1 / (1 + expf(-v))`,
`v * 1 + eps` (pre) / `v * 2` (post) as separate statements with a contraction barrier (`volatile`) between the
multiply and the add, exactly as the four separate CPU ops do; the CUDA variant uses `__fmul_rn` / `__fadd_rn` /
`op_sigmoid` / `__fmaf_rn` like the chain kernel. `LLAMA_HC_GATES_FUSED=0` keeps the old graph (the A/B switch; this
is a graph-level change, so it is not under `GGML_CUDA_L7_FUSION`). GLM only (the DeepSeek-V4 builder keeps its path
until the same gate has run there). Expected: -180 launches, ~-0.8 ms per step.

### 7.4d L7.5b design: one GEMV over the adjacent q | k | v weights (design before code; supersedes "quantize once")

The first idea here was to quantize the shared activation once for a run of GEMVs (saving the 2 extra `quantize_q8_1`
launches per KDA layer). A better one came from reading the loader: `create_tensor_qkv` creates attn_q, attn_k, attn_v
one after the other, the loader allocates a context's tensors sequentially in that order, and each [4096 x 8192] Q8_0
tensor is 35,651,584 bytes = a multiple of the buffer alignment, so the three sit back to back in the CUDA buffer. A
tensor object of [4096 x 24576] whose `data` points at attn_q (no copy, no extra VRAM, created in a small context of
its own so the loader never sees it) covers all three; decode runs one `mul_mat` over it and views the q / k / v
slices (one column, contiguous). The mmvq kernel maps one block per output row, so row r of the big GEMV is computed by
the same code on the same bytes as before: **bit-identical**. Prefill (n_tokens > 1) keeps the three GEMVs (the slices
would be strided). Saves 2 GEMV launches + 2 quantizations per KDA layer = 136 launches, ~-0.4 ms per step. The alias
is only made when the adjacency, type, shape, stride and buffer checks all hold (`alias_kda_qkv_projections`);
`LLAMA_KDA_FUSED_QKV=0` disables. Gate: the cache-off identity pair.

Every quantized GEMV (`mul_mat_vec_q`) first quantizes its activation column to q8_1 (`quantize_q8_1`, 2.6 us, 384
launches per step). Where several GEMVs read the same activation - the KDA q / k / v projections (Q8_0, 3 per layer),
the attention layers' q_a / kv_a and the shared expert's gate / up (already one launch through L7.3) - the quantized
column could be made once. Two conditions: (1) the GEMVs must be consecutive graph nodes (the GLM builder today
interleaves q / k / v with the conv-state concat + copy: `glm5_conv1d` computes the projection inside; the builder
would compute the three projections first, then the three conv paths - order only, the math and the CPU path are
unchanged); (2) the backend matches a run of `MUL_MAT` nodes sharing src1 (same tensor pointer, F32, one column),
all quantized weights of the same block layout, and launches one `quantize_q8_1` + N GEMVs (N launches, as today, but
N-1 fewer quantizations). Gain: 2 x 34 (q/k/v) + 11 x 2 (attention) = ~90 launches, ~-0.3 ms per step. Bit-exact: the
quantized column is the same bytes, so every GEMV reads what it read before. Behind `GGML_CUDA_L7_FUSION`; gate: the
cache-off identity pair. Lower value than the items above it; last in the queue.

### 7.5 L7 work log

- 2026-10-12 14:20-14:50 (X99 + coordinator): worktree `164-l7` created from the rolled tree (verified identical);
  floor arms re-measured (43.5 / 44.9 / 44.0 ms; `GGML_CUDA_GRAPH_OPT=1` 45.2 / 44.1 / 44.6 = no lever). Nsight: two
  empty captures (no `SYS_PTRACE`; then nsys 2025.3.2 whose CUPTI 13.1 answers `CUPTI_ERROR_INVALID_DEVICE` on Volta),
  the third with 2025.1.3 gave the table in 7.2. Coordinator disk found write-throttled (7.1) -> the build moved to the
  X99 dev container (first full build 3.5 min).
- 14:50-15:03 **L7.1** ported (norm.cu `rms_norm_f32<do_scale>`, `ggml_cuda_op_rms_norm_scale_fused`, the can_fuse
  rule, the dispatch, `test_norm_scale`): op tests `RMS_NORM_SCALE` / `NORM_SCALE` / `RMS_NORM_MUL_ADD` / `RMS_NORM`
  all OK on the V100. **Gate lesson**: the first identity pair used `GGML_CUDA_DISABLE_FUSION=1` as the "off" arm and
  differed on all three prompts - that switch also turns off the backend's older fusions (topk-moe, norm + mul, gdn +
  cpy, GEMV + GLU), which are not bit-exact against their separate ops. Hence the new switch `GGML_CUDA_L7_FUSION`
  (default on; `0` = only the L7 fusions off; env-gates.md + wizard gates 153) and the rule that every L7 increment
  is gated on/off through it. Second lesson: the floor arm (`DOORBELL=2`) is NOT deterministic across runs (the cache
  admissions move with the time-based fill budget: different experts resident = different zeros), so byte identity is
  measured on the cache-off shape (`--moe-cache off`, 8 t/s, deterministic). The first floor arm with L7.1 ran at
  `-ncmoe 42` by a script default (42.8-43.3 ms, not comparable); gate 2 reruns at 45 on / off.
- 15:05-15:15 **L7.2** written (chain kernel `k_ew_chain` + `ggml_cuda_try_ew_chain`, `test_ew_chain` x 3 shapes) and
  **L7.3** written (clamp fields in `ggml_cuda_mm_fusion_args_*`, the mmvq epilogue applies them before the GLU, the
  5-node patterns in `ggml_cuda_can_fuse` + the dispatch branch, `test_mul_mat_clamp_glu` for MUL_MAT and MUL_MAT_ID
  in Q8_0 / Q3_K / Q4_K). Both compile (build2). Gate 3 queued: op tests, cache-off identity on / off, floor on / off.
- 15:10-15:20 X99 **gate 2, L7.1**: cache-off shape, switch on vs `GGML_CUDA_L7_FUSION=0`: texts byte-identical on all
  three prompts (`dee70a72` / `d7162666` / `3008be2b`, both arms, and equal to the default build's run at 14:56).
  **L7.1 identity: PASS.** Floor pair (-ncmoe 45, on / off) running.
- 15:20-15:22 X99 gate 2 floor pair (-ncmoe 45, 42 cached layers): L7.1 on 44.4 / 45.4 / 43.8 ms, off 43.8 / 44.7 /
  43.9 ms - no measurable change on its own (68 launches of ~2.5 us each = ~0.2 ms, inside the noise), as expected.
  Its value is the launch count; the gains come with L7.2 / L7.3 (gate 3).
- 15:22-15:28 X99 perf3 (test-backend-ops perf, dev build, the GLM decode shapes): see the L7.5 / L7.6 rows of 7.3.
  Dense Q8_0 `attn_q` 44.1 us = 808 GB/s (at the HBM ceiling), shexp Q8_0 16.8 us = 530 GB/s, indexer q_b F32 32.3 us
  = 779 GB/s, gate_inp F32 6.3 us = 750 GB/s. Gate 3 op tests: EW_CHAIN 6/6 OK; MUL_MAT_CLAMP_GLU Q8_0 OK, Q3_K / Q4_K
  at NMSE 5-8e-4 against the 5e-4 bar WITH AND WITHOUT the fusion (same band on the unfused CUDA path: the test's
  [-4, 4] data on k-quants, not the fusion) -> test recalibrated ([-1, 1], limits +-8, bar 1e-3); full MUL_MAT_ID
  suite OK on the modified mmvq.
- 15:25-15:30 X99 **gate 3 identity, L7.1 + L7.2 + L7.3** (build2 snapshot, cache-off shape): switch on vs off, texts
  byte-identical on all three prompts (`dee70a72` / `d7162666` / `3008be2b` = the default build's). **PASS** - the
  fused gate / up GEMV with the limits in its epilogue is bit-exact on the real model (the op test's k-quant NMSE was
  random-data noise, present without the fusion too). Floor pair running.
- 15:30-15:33 X99 **gate 3 floor pair, L7.1 + L7.2 + L7.3** (same binary, same window, -ncmoe 45): on 43.2 / 44.0 /
  42.5 ms, off 45.1 / 45.3 / 45.1 ms -> **-2.0 ms per step (-4.4 %)**, i.e. 23.1 vs 22.1 t/s at the floor. Below the
  2.5-4 ms estimate; the re-profile (queue 5, after gate 4) tells which chains / GEMV pairs the matchers caught.
- 15:25-15:36 **L7.4a** written: `llama_model::merge_kda_gate_projections()` (after load; stacks ssm_f_a | ssm_g_a |
  ssm_beta per KDA layer into `layer.ssm_fgb` on the same buffer type, rows copied; `LLAMA_KDA_FUSED_GATE_PROJ=0`
  disables; env-gates.md + wizard gates 154), the GLM builder runs one GEMV + three views when n_tokens == 1.
  Built in build2 (bins-g4 snapshot at gate 4b). Note for the record: a second interactive session (`llama-cpp-9b`,
  resumed from this transcript at ~15:25) ran in parallel for ~10 min and overwrote `~/bench164/l7-gate4.sh` with its
  own Nsight run of bins-g3 ("l7-fused", useful: it shows whether the chain kernel fires); both sessions agreed by
  message that this one owns L7, the duplicate work-log bullets were removed, my L7.4a gate was re-queued as
  `l7-g4b.sh` and the re-profile as `l7-queue5.sh`. The user was told by push.
- 15:36-15:41 X99 **gate 4b identity, L7.1-L7.4a** (bins-g4, cache-off): the loader stacked the KDA gate projections
  of 34 layers (85 MiB); all L7 on vs all off: texts byte-identical (`dee70a72` / `d7162666` / `3008be2b` = the default
  build). **PASS.** Recalibrated `MUL_MAT_CLAMP_GLU` test: 6/6 OK, `EW_CHAIN` 6/6 OK. Floor pair running.
- 15:36 Nsight of bins-g3 (the peer session's run, L7.1-L7.3): **3,462 launches / step (from 4,251), GPU-busy
  38.6 ms (unchanged) - the -2.0 ms is the launch gaps.** Per kernel: `k_ew_chain` 237 / step at **5.9 us** (the
  kernels it replaced cost 2.2-2.9 us each: 64-bit div / mod per dimension and dynamic indexing of the 500-byte
  parameter struct), scale 328 -> 11, unary 361 -> 136, bin_bcast 593 -> 334, clamp 174 -> 84, GLU 121 -> 76.
  The clamp-aware GEMV fusion fired for the **cached experts** (`mul_mat_vec_q<Q3_K, 1, fusion>` 34.7 / step at
  145 us vs 2 x 71 us before: launch-neutral in kernel time) and the 3 dense layers, but **not for the shared expert**
  (its 42 gate / up pairs still separate) - a trace switch (`GGML_CUDA_L7_TRACE=1`) now reports which check refuses
  it (gate 5). Chain kernel rewritten: 32-bit index math, unrolled static op indexing, scalar / same-shape fast paths.
- 15:41-15:44 X99 gate 4b floor pair (L7.1-L7.4a, bins-g4): on 43.7 / 43.5 / 42.6 ms, off 44.6 / 45.1 / 45.6 ms
  (-1.8 ms; the off arm overlapped the build-5 compile on the host). L7.4a itself is inside the noise (68 fewer
  launches of 4-5 us). Running: Nsight of bins-g4 (queue 5), then gate 5 (leaner chain kernel + the clamp-glu trace).
- 15:47 **GPU handoff**: the user (through the second session) asked for a GLM serve on the X99 production launcher
  with Strata kept stopped, right after the running Nsight capture. My queued gate 5 (leaner chain kernel + trace,
  identity, floor, profile; bins-g5 built, log `l7-b5-build.log` clean) was cancelled; nothing of this session runs
  on the X99 GPU until the user frees it. The serve settings sent to the peer are the ones measured in 6.10 / S8
  (rolled 164p10, no L7 fusions). L7 continues off-GPU: code + CPU-side builds; gate 5 re-queues on the user's go.
- 15:44-15:48 X99 Nsight of bins-g4 (L7.1-L7.4a, floor arm): **3,395 launches / step (from 4,251, -20 %), GPU-busy
  36.3 ms (from 38.4)**; `mul_mat_vec_f` 376.6 -> 309.1 launches (L7.4a's 68), 4.89 -> 4.58 ms; the Q3_K expert
  GEMVs this run 107 / 79 us (gate-up fused / down) vs 145 / 92 in the previous capture and 71 avg in the first:
  **the expert GEMVs swing 10-20 % between runs** (which slots are hit), which is most of the floor pair's noise.
  Still there: ring + join 1.9 ms, hc ops 1.55, `k_ew_chain` 1.39 (237 x 5.9 us; the leaner kernel is built, gate
  pending), quantize 1.0, rms_norm 1.7, bin_bcast 0.95 (334: ffn_out adds, expert-weight muls, the g1 ADD cut off
  from its chain by a RESHAPE, hc_mean), get_rows 0.9, concat 0.45.
  **Revised budget for one V100** after this round: the leaner chain (~-0.7 ms), folding the hc gates into the comb
  kernel (~-0.8), the small-k float GEMV (~-0.8, not bit-exact), a quantized-activation reuse for q/k/v (~-0.35):
  floor ~44 -> ~40 ms = ~25 t/s plain ceiling; the expert GEMVs (7-9 ms, compute-bound k-quant dot products) and the
  dense Q8_0 GEMVs (9.4 ms, at the HBM ceiling) do not move without a kernel rewrite or a second card. For the real
  GLM serve (CPU-miss bound at 12.5-13 t/s) the whole round is worth ~+0.5-1 t/s; the 35 band stays a two-card goal.
- 15:50-16:05 **L7.7a** written (design 7.4c): `ggml_dsv4_hc_comb_gates` (ggml.h / ggml.c, op param 2 = with_gates,
  result [hc, hc + 2, nt]), the CPU op writes the two gates with a `volatile` contraction barrier between the multiply
  and the add, the CUDA comb kernel writes them with `__fmul_rn` / `__fadd_rn` / `expf` / `__fmaf_rn`; the GLM builder
  takes three views (`LLAMA_HC_GATES_FUSED=0` keeps the chains; env-gates.md, wizard gates 155). Building on the X99
  CPU (build 6); the identity / floor gates wait for the user's GPU window (the leaner chain kernel from build 5 is
  in the same binaries and also ungated).
- 16:15 **HANDOFF of L7 to the second session** (the user told that session to continue the GPU-floor work; this
  session stops editing). Exact state:
  - **Code** (worktree `llama.cpp-work/164-l7`, branch `164-l7`, nothing committed; diff = the rolled 164p10 tree +
    L7): `ggml/src/ggml-cuda/norm.cu{,h}` (L7.1), `ggml/src/ggml-cuda/unary.cu{,h}` (L7.2 chain kernel, leaner
    version), `ggml/src/ggml-cuda/ggml-cuda.cu` (L7 switch `ggml_cuda_l7_fusion_enabled`, trace helpers
    `ggml_cuda_l7_trace*` + `GGML_CUDA_L7_TRACE`, `ggml_cuda_try_ew_chain`, the RMS_NORM+SCALE rule / dispatch, the
    clamp-glu pattern in `ggml_cuda_can_fuse` + `ggml_cuda_should_fuse_mul_mat_clamp_glu` + the dispatcher branch),
    `ggml/src/ggml-cuda/common.cuh` + `mmvq.cu` (clamp fields in the fusion args, applied in the epilogue; L7.3),
    `src/llama-model.{h,cpp}` (`merge_kda_gate_projections`, `layer.ssm_fgb`; L7.4a), `src/models/glm5-next.cpp`
    (L7.4a one GEMV + views at n_tokens == 1; L7.7a `ggml_dsv4_hc_comb_gates` + views), `ggml/include/ggml.h`,
    `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/dsv4-hc.cu` (L7.7a), `tests/test-backend-ops.cpp`
    (`test_norm_scale`, `test_ew_chain`, `test_mul_mat_clamp_glu`, `test_dsv4_hc_comb(with_gates)`, GLM perf shapes),
    `docs/env-gates.md` + `scripts/gen-wizard-gates.py` + wizard.html (155 gates: `GGML_CUDA_L7_FUSION`,
    `LLAMA_KDA_FUSED_GATE_PROJ`, `LLAMA_HC_GATES_FUSED`).
  - **Switches** (all default on): `GGML_CUDA_L7_FUSION=0` (L7.1 / L7.2 / L7.3 off), `LLAMA_KDA_FUSED_GATE_PROJ=0`
    (L7.4a off), `LLAMA_HC_GATES_FUSED=0` (L7.7a off), `GGML_CUDA_L7_TRACE=1` (why a clamp-glu pattern is refused).
  - **Gated**: L7.1-L7.4a byte-identical on the cache-off shape (gate 2 / 3 / 4b), floor -1.8 / -2.0 ms (3,395
    launches / step, GPU-busy 36.3 ms). **Not gated**: the leaner chain kernel (build 5) and L7.7a (build 6).
  - **X99 build trees**: `~/l7/src` = the rolled 164 tree + L7.1 + the switch (stale, used by gate 2, build in
    `~/l7/build`); `~/l7/src2` = mirror of the `164-l7` worktree (rsync; its last sync lacks the `test_dsv4_hc_comb`
    with_gates variant - re-sync before the next test build), build in `~/l7/build2` (container `llama-devl7`,
    `cmake --build /work/build2 --target llama-server test-backend-ops`; build 6 = L7.7a was still compiling at the
    handoff, log `~/bench164/l7-b6-build.log`, marker `L7B6: done` / `L7B6: FAILED`). Snapshots `~/l7/bins-g3`
    (L7.1-L7.3), `~/l7/bins-g4` (+ L7.4a) are the gated binaries.
  - **Scripts** (`~/bench164`): `l7-arm.sh NAME "ENVS"` (DEVBINS=<bins dir>, BASEARGS; default -ncmoe 42: pass 45),
    `l7-sha.sh` (text hashes), `164-nsys.sh` (DEVBINS=<dir> supported), `l7-g6.sh` STAGED, not started: op tests
    (DSV4_HC_COMB / EW_CHAIN / MUL_MAT_CLAMP_GLU / RMS_NORM_SCALE), the trace run, identity all-on vs all-off,
    floor pair, Nsight. The X99 GPU is on the user's GLM serve: no gate without the user's go.
  - **Open**: why the shared expert's clamp-glu pair is refused (trace), the floor after the leaner chain kernel +
    L7.7a (expect ~41 ms), L7.6 small-k mmvf (7.4b, not bit-exact), then Kepler build + battery, Flash-Next R3,
    image build, roll = user. Coordinator disk still write-throttled.
  - 16:00 (X99 clock) build 6 done, final rebuild clean: `~/l7/build2/bin/{llama-server,test-backend-ops,libggml-cuda,libllama}`
    carry every edit above (verified by strings: `with_gates`, `LLAMA_HC_GATES_FUSED`, `l7-trace`). **TRAP**: a
    source synced (`rsync -a`, mtimes kept) while a ninja build is already running can be skipped by the next
    incremental build (ninja had recorded the file as built) - `touch` the synced sources before rebuilding.
- 16:20 **takeover**: the user told the resumed session (`llama-cpp-9b`) "continue with the gpu floor until you
  complete them"; `llama-cpp-93` handed back at 16:18 (its HANDOFF entry above is the state). Op tests of build2 next
  to the user's GLM serve (2.8 GB free): `EW_CHAIN` 7/7, `DSV4_HC_COMB` 6/6 (incl. with_gates), `MUL_MAT_CLAMP_GLU`
  7/7, `RMS_NORM_SCALE` 11/11, `DSV4_HC_PRE` 5/5, `DSV4_HC_POST` 4/4 - all OK. The GPU gates (l7-g6: trace, identity,
  floor, Nsight) wait for the user's window; meanwhile L7.6 (small-k float GEMV, design 7.4b) is written off-GPU.
- 16:25-16:35 **L7.6** written (design 7.4b): `mul_mat_vec_f_smallk<T, 8>` in mmvf.cu (one warp per row, 8 rows per
  256-thread block, float2 loads + `ggml_cuda_mad` like the general kernel, warp-shuffle reduction), tried first in
  `mul_mat_vec_f_cuda` for F32 / BF16, one column, no ids, no fusion, one sample, k % 64 == 0 and k <= 512, behind
  `GGML_CUDA_L7_FUSION`; eval tests at [128 x 8192] BF16 / F32, odd row counts (1021, 13) and a channel broadcast.
  Not bit-exact (summation order) - its gate is the op test + the KL battery on the V100 kit in the user's window.
- 16:40-16:50 **L7.6 built and tested** (build2 next to the serve): the new MUL_MAT cases all OK (Backend CUDA0: OK);
  perf at [128 x 8192] BF16: **17.0 us -> 5.2-5.7 us** (switch off / on). Quality gate (greedy decode probes on vs off,
  GLM) waits for the window. **L7.5b written** (design 7.4d): `llama_model::alias_kda_qkv_projections()`,
  `layer.wqkv_alias`, the GLM builder's one-GEMV decode path (`glm5_conv1d` takes the precomputed projection),
  `LLAMA_KDA_FUSED_QKV` (env-gates.md, wizard gates 156). Building in build2.

- 16:50-17:05 **L7.8** written: the doorbell handoff kernels move the FFN rows across PCIe with 4-byte accesses (ring:
  one block of 256 threads storing 16 KB per token; join: `__ldcv` scalar loads of the host partial). Now 16-byte
  accesses (`float4`, ring block 1024 threads) with the scalar fallback when the row length or pointers are not
  16-byte aligned - a pure copy, bit-identical; expected ~-8 us per ring and a few us per join, x 42 per step.
  **L7.6 switch split**: the small-k GEMV is not bit-exact, so it moved to its own `GGML_CUDA_L7_SMALLK` (default on,
  also off under `GGML_CUDA_L7_FUSION=0`; env-gates.md, wizard gates 157) so the byte-identity gate stays clean.
  Gate 7 (prepared, needs the GPU window): op tests, the trace of the shared-expert refusal, identity all-on
  (SMALLK off) vs all-off, decode texts with SMALLK on (coherence + divergence check), floor pair, Nsight.
- 16:19-16:25 X99 **gate 7 started** (user's go; snapshot bins-g7 = build2 16:14; the user's GLM serve unloaded, reloaded at
  the end). **Trace answer**: the shared expert's clamp-glu pair is refused by the **memory-range check** (`ffn_gate-N:
  memory-range check failed`, every MoE layer): the GLU output reuses the activation's memory (dead after the two GEMVs);
  for the quantized GEMV path that is harmless (the activation is copied into the q8_1 buffer before the fused kernel
  writes) -> the check now exempts the GEMVs' activation on that path (build 8, after the gate). The trace mode itself
  crashed the server at warm-up (no message; the arm reported DIED) - diagnostic only, left as is, noted. The 86 graph
  splits of the cache-off shape are normal (CPU experts: two per MoE layer); the identity arm loads and serves.
- 16:19-16:34 X99 **gate 7 (bins-g7)**: identity all-on (small-k off) vs all-off **FAILED** (`64bb7dc9` / `2a5d2498` /
  `5aa8984f` vs the reference `dee70a72` / `d7162666` / `3008be2b`). **Bisect** (cache-off shape, same snapshot):
  A = hc gates in the comb kernel OFF, rest on -> **reference hashes (PASS)**; B = q/k/v alias OFF, comb gates on ->
  the wrong hashes; C = all CUDA fusions off, model-side on (comb gates on) -> the wrong hashes. **Verdict: L7.7a
  (`ggml_dsv4_hc_comb_gates`) is not bit-identical to the separate gate ops; L7.5b (q/k/v alias), the leaner chain
  kernel, L7.1-L7.4a and L7.8 are.** Its gate expressions read as equivalent (`__fmul_rn`, `__fadd_rn`,
  `1/(1+expf(-v))`, `__fmaf_rn`), so the difference is somewhere subtler (the comb slice's own values in the wider
  layout, or a compiler contraction decision inside that kernel body) - not found by reading. Decision: **default
  off** (`LLAMA_HC_GATES_FUSED=1` opts in) until it is found; ~0.8 ms of the budget parked. Small-k texts (L7.6 on)
  hash differently as designed (`eb02e1fb` / `f84b9a09` / `24409e4d`) - coherence read pending. The user's serve stays
  unloaded through gate 8 (identity + floor + Nsight on build 9 = exemption + comb gates off), then reloads.
- 16:36 **L7.6 decision**: the small-k texts (gate 7 arm, L7.6 on) are coherent and diverge from the bit-exact arm after
  230-340 characters (similarity 0.31-0.77 over 1,000-1,200 chars; greedy decoding amplifies one rounding flip) - as
  expected for a different summation order, and that arm also carried the comb-gates variant, so it is not a clean
  measurement of L7.6 alone. Decision: **default off (opt-in, `GGML_CUDA_L7_SMALLK=1`)** - ~0.8 ms is not worth a
  quality question until the KL battery has run with it (the Kepler battery can gate it once an image exists). The
  default build therefore keeps byte identity end to end: L7.1-L7.4a, the leaner chain kernel, L7.5b, L7.8, and the
  clamp-glu overlap exemption (gate 8 running on build 9).
- 16:35-16:43 X99 **gate 8 identity (build 9: exemption on, comb gates off, small-k off), bins-g8**: all on vs all off ->
  `dee70a72` / `d7162666` / `3008be2b` on both arms = the reference. **PASS for the whole default-on set**: L7.1, L7.2
  (leaner chain), L7.3 + the activation exemption, L7.4a, L7.5b (q/k/v alias), L7.8 (vectorized ring / join). On the
  cache-off shape the on-arm steps 113-117 ms vs 119-122 off (-5 %: the GPU part of a CPU-bound step). Floor pair +
  Nsight running, then the user's serve reloads.
- 16:43-16:50 X99 gate 8 floor pair (-ncmoe 45, bins-g8: everything on incl. small-k, comb gates off): **on 39.9 / 40.9 /
  42.6 ms, off 44.5 / 44.9 / 43.9 ms = -3.3 ms (-7 %)**, plain-decode ceiling ~24-25 t/s on one V100 (was 22-23).
  Nsight of the on-arm running.
- 16:50-16:56 X99 gate 8 **Nsight, everything on (bins-g8)**: **3,058 launches / step (from 4,251, -28 %), GPU-busy
  35.6 ms (from 38.4)**; steps 40.0 / 43.8 / 45.1 ms under the profiler. `mul_mat_vec_q` 429 -> 275 launches (the
  q / k / v alias -68, the fused shared-expert and cached-expert gate / up pairs -84), `quantize_q8_1` 429 -> 275,
  `op_clamp` gone, `unary_gated` 121 -> 35, `mul_mat_vec_f` 377 -> 254 + `mul_mat_vec_f_smallk` 56 (13.4 us each in
  the graph vs 16.6 before - less than the 5 us of the perf test), `k_ew_chain` 237 x 6.15 us (the leaner kernel is
  no faster: the cost is launch latency, not code), ring 11.2 us / join 30.4 us unchanged (**L7.8 gives nothing
  measurable**: PCIe latency, not access width; kept, harmless). Unchanged blocks: dense + expert GEMVs 18.7 ms,
  rms_norm 1.7, bin_bcast 1.0, hc ops 1.6, get_rows 0.9, concat 0.44. **Floor: 44-45 -> 40-41 ms on one V100.**
- 16:47-16:52 X99 **R3 Flash-Next stock shape (cache off, MTP head n3), rolled 164p10 binaries vs the candidate (build2
  snapshot bins-g9, defaults: comb gates off, small-k off)**: texts byte-identical (`10159580` / `4bb545a3` / `02a3393f`),
  acceptance identical (178/229, 162/276, 137/351), verify step 115.3 / 112.2 / 111.9 ms vs 116.3 / 114.9 / 114.0
  (-1 to -3 %). **PASS.** Production-shape speed pair (cache 12500 + doorbell + MTP, prefill req4k) running.
- 16:52-16:56 X99 **R3 Flash-Next production shape** (cache 12500 + doorbell + MTP n3, prefill req4k): candidate 57.0 /
  57.5 / 58.1 ms per verify step, 56.2 / 50.1 / 40.8 t/s, prefill 366.5 t/s, hits 83.0 % vs rolled 164p10 binaries
  57.5 / 58.7 / 58.7 ms, 55.6 / 49.6 / 38.3 t/s, prefill 364.7, hits 82.5 %. **PASS (no regression, slightly better).**
  The user's GLM serve reloaded at 16:51; the roll-candidate image build (`llamacpp-local-v100:feeca5c58-l7p1`, built
  on the X99 from the worktree mirror) started behind it.
- 16:51-17:00 X99 **image `llamacpp-local-v100:feeca5c58-l7p1` built** (cuda.Dockerfile, server target, from the worktree
  mirror `~/l7/src2`; 8.5 min on the X99; 6.79 GB; the tree is uncommitted so the tag carries the base sha + `l7p1`).
  Local to the X99 only: the registry and the `:kepler` twin wait for the coordinator's disk; the X99 launcher can run
  the local tag directly (`COORD_IMAGE=llamacpp-local-v100:feeca5c58-l7p1`). Smoke test + roll = the user's go.
