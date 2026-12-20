# A. Inventory for porting deepseek41 (V4.1-Flash-1214) from mainline into the fork

Status: research only, 2026-12-18. Nothing was edited, built or committed.
- Fork = /home/anyei/server/git-projects/llama.cpp, master 966de1022.
- Mainline = upstream/master 80ca635e1. Merge base = 9b2a08881.
- "up X:N" = line N of `git show upstream/master:X`. "fork X:N" = line N at HEAD.
- UNVERIFIED = I did not check it.
- Sections 1.7 and 3 came from two parallel read-only sub-inventories. I spot-checked their key claims; the rest is
  marked as theirs.

## 0. Short answer

**deepseek41 is not a drop-in file.**
- Mainline's `llama_model_deepseek41` inherits from mainline's `llama_model_deepseek4` (up src/models/models.h:1548).
- Its graph inherits from mainline's `deepseek4::graph` (up models.h:1559). It reuses these helpers from there:
  `build_hc_mixes`, `build_hc_mean`, `build_hc_pre`/`build_hc_post` (struct-returning versions),
  `build_raw_attention`, the CSA/HCA helpers, and a `graph(params, no_build)` constructor.
- Its `load_arch_hparams` first calls mainline's deepseek4 loader (up deepseek41.cpp:24).

**The fork's `deepseek4` is a different class tree.**
- `graph : llm_graph_context_dsv4_mla`, constructor `(model, params)` (fork models.h:1206-1287).
- Mainline has since moved `model` into `llm_graph_context` (e0f96a1a1, #31733) and replaced `ggml_tensor**`
  out-parameters with structs (4b851fbee, #31142). The fork has neither.

**So the port is the #164 pattern** (docs/glm53-flash-implementation.md sections 0 and 2.3): new files, plus a copied
memory class, plus small guarded hunks. Concretely:
- a new model file;
- a private copy of mainline's deepseek4 graph helpers and hparams loader;
- a private, renamed copy of mainline's dsv4 KV cache (the `is_v41` branches live inside that cache);
- about 20 arch-guarded hunks in shared files.

The fork's `deepseek4.cpp` and `llama-kv-cache-dsv4.*` stay untouched, so V4-0731 keeps its bits.

**"Stock" = upstream/master.**
- The 10.5.6.2 build has a deepseek41.cpp byte-identical to upstream/master (md5 8be4f5e7…).
- The same holds for llama-kv-cache-dsv4.cpp and ggml-cuda/unary.cu.
- Its llama-moe-cache.cpp differs from upstream/master.
- Its git HEAD 6ffc54b77 sits on an old commit with many staged file changes. So which exact upstream commit it matches
  is UNVERIFIED; the file hashes are what count.
- **Port from upstream/master, not from 74bca3950.**

**Honest size:** about 5.2k lines for text-only. About 7.5-8.5k with chat, DSpark and vision. More with optional loader
pieces. This is larger than the plan's 5-7k (section 5).

## 1. What deepseek41 needs from mainline

### 1.1 Commits

| commit | what | size |
|---|---|---|
| 74bca3950 #31086 | the model | 39 files, +2,798/-104 |
| a07421535 #31137 | review fixes (`comp_il_src`, `engram_pad_id` moved to hparams, token map moved to llama_model) | 12 files, +59/-93 |
| 5f490d7bf #31185 | `--ple/--shard` external shards | 16 files, +313/-93 (loader +188) |
| 32bdc3a89 #32016 | DFlash/DSpark refactor (`dspark.cpp`) | 15 files, +2,267/-1,727 |
| efa8709c5 #33578 | prompt prune past the last KV-source layer; DSpark stale-KV fix | 8 files, +440/-20 (deepseek41.cpp +337) |
| 51ab45e3c #32943 | CUDA top-k MoE fusion with an additive-bias denominator | 3 files, +43/-23 |
| b3f8560b5 #34173 | CUDA MUL_MAT_ID tiling for the MoE cache | 9 files, +237/-21 |
| 42db93ea2 #34316 | Spark2.5 drafter (not needed) | 8 files, +112/-8 |

After 74bca3950, 14 more upstream commits changed `src/models/deepseek41.cpp`.

Refactors:
- e0f96a1a1: model as a class member
- 4b851fbee: output structs
- 1b6935b22: `flash_attn_ext_rows`
- aa631e031: FA bias API
- a38695013: quant scales
- 19bc41dbb: `.scale` tensors
- e86f02bcd: no explicit in-place ops
- ca8daad19: attention-mask "cnv" removal
- fb5997274: rotation constants kept on the GPU

Model fixes, which must be kept:
- 445d5f041: indexer candidate-mask memory (+20/-6)
- 522d6fdd4: quantized indexer K read in place
- e412c6f46: fused indexer gating removed
- d6be06557: router accumulates in F32, as the reference does

### 1.2 Model file and its base

- **`src/models/deepseek41.cpp`, new, 1,247 lines (upstream/master).** Its pieces:

  | function | up deepseek41.cpp |
  |---|---|
  | `load_arch_hparams` | :23 |
  | `load_arch_tensors` | :130 |
  | `engram_index` | :231 |
  | `engram_hash` (n-gram hash on the host) | :242 |
  | `pruning_helper` | :282 |
  | `llm_graph_input_dsv41::set_input` / `can_reuse` | :363 / :496 |
  | `build_engram` | :540 |
  | `build_attention41` | :577 |
  | graph constructor | :949-1247 |

- **Declarations:** up models.h:1548-1600, about 55 lines.
- **Base class.** The base is mainline's `deepseek4::graph` helpers (up models.h:1346-1500; up deepseek4.cpp:184-860).
  - The fork has helpers with the same names but other signatures. Example: fork `build_hc_pre(..., **post, **comb)`
    against upstream's `hc_pre`/`hc_mixes` structs.
  - The fork has no `build_hc_mixes` and no `no_build` constructor.
  - Proposal: a private helper base (about 700-800 lines) copied from up deepseek4.cpp and adapted to the fork's
    `(model, params)` style. No edits to the fork's deepseek4.cpp.
- **hparams.** Copy up deepseek4.cpp:11-73 into the deepseek41 loader. Differences from the fork's loader (fork
  deepseek4.cpp:18-95):
  - Upstream reads `n_ff_exp` with `get_key_or_arr` into `n_ff_exp_arr`; the fork reads a scalar. deepseek41.cpp uses
    the scalar once. Whether the 1214 GGUF stores a scalar or an array is UNVERIFIED.
  - Upstream has `n_embd_out_impl`; the fork does not. deepseek41 sets it to `n_embd` (up deepseek41.cpp:26).
  - Upstream sets `non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_FULL`, so image spans attend in both directions (up
    deepseek4.cpp:51-53). This matters for vision only.
  - The nextn handling differs: upstream probes the tensor (up :2-9); the fork checks whether the last block is a trunk
    block. Also, `compress_ratios` has 43 entries (40 trunk + 3 drafter), and upstream asserts
    `n_compress_ratios <= LLAMA_MAX_LAYERS` (up :42).
- **Router precision.**
  - Upstream marks the router matmul for F32 accumulation with `prec_policy.set_acc(ffn_gate_inp, GGML_PREC_F32)` (up
    deepseek41.cpp:207). `prec_policy` comes from e9f824d8c, which the fork lacks.
  - The fork already does `ggml_mul_mat_set_prec(logits, GGML_PREC_F32)` for SQRT_SOFTPLUS gating (fork
    llama-graph.cpp:1862-1863). That has the same effect, as long as the 1214 GGUF's gating function is SQRT_SOFTPLUS.
    Mainline's deepseek4 loader requires that (up deepseek4.cpp:55-56).

### 1.3 Keys, hparams and tensors (74bca3950 + a07421535)

- **`llama-arch.h/.cpp` (+12/+17):**
  - arch `LLM_ARCH_DEEPSEEK41` = "deepseek41";
  - keys `%s.attention.indexer.source_layers`, `.candidate_source_layer`, `.candidate_top_k_blocks`,
    `.candidate_block_size`, `%s.attention.kv_source_layers`, `%s.hyper_connection.single_pass`,
    `%s.engram.pad_token_id`, `%s.engram.token_map`;
  - tensors `blk.%d.engram_kv` (MUL_MAT) and `blk.%d.engram_gate` (MUL);
  - three `case LLM_ARCH_DEEPSEEK41:` lines (up llama-arch.cpp:1538/1571/1592).
  - `LLM_TENSOR_FFN_EXP_PROBS_B_VL` comes from 9400c8946 (#28154), which is not in the fork. It is only needed for
    vision; text could skip the optional tensor.
- **`llama-hparams.h` (+18 lines):** `dsv41_kv_src[]`, `dsv41_topk_src[]`, `dsv41_cand_src`,
  `dsv41_cand_topk_blocks`, `dsv41_cand_block_size`, `dsv4_hc_single_pass`, `ple_embd_token`, `ple_n_modules`,
  `engram_pad_id`. The fork already has the `ple_*` hash fields from its qwen4exp port.
- **`llama-model.h`:**
  - `engram_kv` and `engram_gate` in `llama_layer`;
  - `ffn_exp_probs_b_vl`;
  - `engram_token_map`;
  - `can_prefetch` (from 185103dcf);
  - the virtual `lid_k_hdmd()` (up llama-model.h:1089).
- **`llama-model-loader.cpp` (+2):** template instances `get_arr<std::vector<uint64_t>>` and `get_key<int32_t>`.
- **Saver (+34) and quant (+3).** Needed only for llama-quantize and tests.
- **`qwen4exp.cpp` (+3) and `llama-kv-cache.cpp:1168`, the `ple_embd_token` change.** Fork qwen4exp.cpp is the
  protected Flash-Next graph, and the matching fork site is kv-cache.cpp:1262. Two safe ways:
  - keep the fork's inline ternary and set `ple_embd_token` only for deepseek41; or
  - set it in both places with identical values, then run the Flash-Next R2 identity gate.

### 1.4 KV cache (`llama-kv-cache-dsv4.*`)

- The fork has not changed these files since the base (`git diff --stat 9b2a08881 HEAD` does not list them). Fork cpp is
  1,978 lines; upstream is 2,473. Fork→upstream: +839 changed lines in the cpp, +100 in the header, about 20 commits.
- Those commits:
  - 596a5795b, MTP + DSpark rollback snapshots (`n_rs_seq`)
  - b0539c43e, bf0a29cc1
  - fa3645feb and a4699400e, `no_alloc`
  - 7a2e5aba9, 838093f19
  - ab3768cdc, snapshot rollbacks
  - fb5997274, `get_k_rot()`
  - 1b6935b22
  - 0f663d247, 2cbca389f, bafa0420c, 08dc1cea9
  - 571cefad8, disk cache
  - the three deepseek41 commits
- **The deepseek41-specific parts:**
  - 74bca3950, +279 lines in 28 hunks:
    - `comp_read` / `comp_il_src` tables, which map each layer to its KV source layer or a mirror;
    - `get_comp_read_layer`, `is_overlap`;
    - `get_prev_tokens`, for the Engram hash;
    - mirror refill;
    - the V4.1 slot layout at up :1280 (`is_v41`): CSA ratio 2, HCA ratio 1, index K stored next to the compressed KV.
  - efa8709c5:
    - `get_output_pos`, `get_p_min`, `get_n_seq_max`;
    - `get_cells_in_pos_range`, also +21 in `llama-kv-cache.cpp/.h`. Additive, no conflict.
- **What the V4.1 parts sit on:** mainline's `n_rs_seq` constructor and state API, `no_alloc`, `llama_memory_bufs`,
  `get_k_rot()`, and `set_input_attn_mask(const llm_attn_mask &)`.
- **Proposal:** a renamed copy, `llama_kv_cache_dsv41` in `src/llama-kv-cache-dsv41.*` (about 2,600 lines), used only by
  `LLM_ARCH_DEEPSEEK41`. Adaptations:
  - the fork's iswa constructor (no `no_alloc`);
  - the fork's `self_kq_mask`/`self_kq_mask_cnv` (fork llama-graph.h:508-513) instead of `llm_attn_mask` (up
    llama-graph.h:394);
  - the fork's `build_input_k_rot`/`set_input_k_rot`;
  - `n_rs_seq` = 0 until DSpark.
- This is the long pole of the port.

### 1.5 Graph-side dependencies

**`ggml_rope_set_offset`**
- Upstream: fe8156f78 #27120, 19 files +272/-116, including CUDA rope.cu +152. Used at up deepseek41.cpp:610 and :935.
- Not in the fork.
- **Do not port.** Rewrite each "rope_ext + set_offset(n_nope)" as the fork's view + rope + concat (fork
  deepseek4.cpp:881-917). Each element gets the same math, and rope.cu stays untouched (safe for Kepler).
- A cherry-pick would conflict anyway: fe8156f78 sits on 687e77892, which the fork also lacks.

**`ggml_rope_ext_back`**
- In the fork already; the fork's deepseek4.cpp:1074 uses it. Use it with the same view split.

**`llama_prefetch_rows`**
- Upstream: 185103dcf #29599 — llama-mmap +79, llama-impl +24, llama-model +10. Used at up deepseek41.cpp:375-376.
- Not in the fork.
- Port later (about 110 lines). This is speed only: without it, Engram rows fault in from mmap on demand.

**`TENSOR_READ_LAZY` / `--lazy-mode`**
- Upstream: fac889fb3, 257813839, bebc9350e. Upstream creates `per_layer_tok_embd` with `TENSOR_READ_LAZY` (up
  deepseek41.cpp:163).
- Not in the fork. The fork does have `load_mode` and mmap advice (fork llama-mmap.cpp:540-566).
- First step: load the table as a normal mmap tensor. Port lazy mode (about 300 lines) only if mmap paging measures badly.
  The loader has 33 upstream commits since the base.

**`--ple/--shard`**
- Upstream: 5f490d7bf (loader +188).
- Not in the fork.
- Not needed while the Engram table ships as one of the 1214 file's own split shards (plan sections 11/12). That it is a
  numbered split is UNVERIFIED. It is needed only to swap in a different table (plan F-C).

**`n_kv_max` in `build_attn_mha` (sparse FA)**
- Upstream: 8e93a9773 #27970 (CUDA fattn about +390). Used at up :924.
- Not in the fork; the fork's signature (fork llama-graph.h:1131) has no `n_kv_max`, `kv_rows` or `bias_idxs`.
- Drop the bound, as #164 did (fork glm5-next.cpp:1152). Masked entries are exact zeros, but the FA tile order can
  change. So expect KL-level differences, not bit identity, and slower long contexts.

**`kv_rows` argument (`flash_attn_ext_rows`)**
- Upstream: 1b6935b22.
- Not in the fork.
- deepseek41 passes nullptr for it, so just drop the argument.

**Other ggml ops**
- `ggml_lightning_indexer`, `llama_mul_mat_hadamard`, `ggml_fill`, `ggml_step`, `ggml_pool_1d`, `ggml_pad_ext`,
  `ggml_top_k`, `ggml_scale_bias`, `ggml_repeat_4d`, `ggml_set_rows`: all exist in the fork. I checked that the ggml.h
  signatures are the same.
- The CUDA indexer had about 10 upstream kernel commits the fork lacks. That costs speed only.

**`ggml_swiglu_clamp`**
- Upstream: 0190529ec.
- Not in the fork.
- Not needed. The fork's clamp(gate, -inf, limit) + clamp(up) + `swiglu_split` is the same math as upstream's CPU
  swiglu_clamp (`min(gate, limit)`, clamp(up), silu·up). It still needs the arch gate (section 2).

**Attention mask struct**
- Upstream uses `llm_attn_mask` (`self_attn_mask.raw`).
- The fork has `self_kq_mask_cnv` instead.
- Rename about 12 sites (up :826, :965-1110).

**`lid_k_hdmd()`**
- Upstream returns **false** for deepseek41 (up models.h:1552).
- The fork has no such virtual; it tests the arch at kv-cache.cpp:367.
- Do not add deepseek41 there (section 2, site 8).

### 1.6 Hunks in shared core files (74bca3950)

- **`llama-graph.cpp` (+13):**
  - deepseek41 joins the clamp-before-SiLU gates for the shared expert and the routed experts (up :2273, :2692);
  - the MoE weight-sum denominator for deepseek41 becomes `scale_bias(sum, 1, 1e-20)` instead of the F16 clamp at 6.1e-5
    (up :2586). The fork's matching site is llama-graph.cpp:2032.
- **`llama-context.cpp` (+8):**
  - `graph_max_nodes` (fork :2932);
  - the K==V cache-type check (up :4888). The fork's line for this is UNVERIFIED.
- **`llama-model.cpp` (+8):**
  - model mapping;
  - split state `is_dsv4`;
  - `create_memory`;
  - `n_swa` = 0;
  - rope type;
  - `llama_model_n_layer_swa`, from efa8709c5 and used by the speculative prune.

### 1.7 Chat/DSML, DSpark and vision

**A. Chat template, thinking modes and DSML tool calls: about 160 lines of C++ and 176 of tests, ported by hand.**
- The fork has no `common/parsers/`; it was created by 895c045fd (#27764), which the fork lacks. The fork's V3.2/V4 DSML
  parser is inline in common/chat.cpp:
  - `common_chat_params_init_deepseek_v3_2` at :1931;
  - `is_v4` at :1939;
  - DSML constants at :1963-1972;
  - detection at :2979-2987.
- The fork already uses the PEG builder, so the parser framework is not a blocker.
- The fork has zero local changes in chat.cpp, chat.h and test-chat.cpp. But mainline moved far (chat.cpp: 50 commits,
  +1,023/-2,098), so a cherry-pick will not apply. Port the hunks by hand.
- What is needed:
  - **`chat.h`:** a `std::string extra_json` field in `common_chat_msg`.
  - **`chat.cpp`:**
    - collect extra message keys and per-tool-call extras (+35);
    - `render_message_to_json_deepseek_v4_1` (up chat.cpp:623, about 45 lines). It ends with
      `messages_inp_normalizer`, which the fork lacks, so adapt it;
    - detection of `"｜DSML｜ calls>"` (up :1597) and the routing to that renderer (up :1701-1702).
  - **Parser (up common/parsers/deepseek.cpp):**
    - `is_v41` (:80);
    - tools declared in the system message (:89);
    - `reasoning_effort` remap: minimal→low, xhigh→max, medium→unset (:112-129);
    - tag spacing `TAG_SP=" "`, `TC_BLOCK="calls"` (:136-143);
    - a bare `</think>` ends reasoning (:268);
    - later fix 3b4d6ab3f: `grammar_lazy = !has_response_format && has_tools && !require_tools` (:303).
- Mainline ships no V4.1 jinja file; the template comes from the GGUF. Whether the fork's jinja engine renders the real
  19 kB template correctly is UNVERIFIED.
- The fork's server forwards only `reasoning_effort: "none"` (fork tools/server/server-common.cpp:1089-1094).
  `chat_template_kwargs` does reach `extra_context` (fork chat.cpp:3080-3082). End-to-end behaviour is UNVERIFIED.

**B. DSpark drafter: about 300-400 lines of model code plus about 40 lines of spec code (estimate UNVERIFIED), on top of
the main model.**
- The fork already has `draft-dspark` for V4:
  - common.h:176;
  - speculative.cpp:163 and :1171-1200, folded into `impl_draft_dflash`;
  - the V4 backbone is a fork-local port of #25683, detected via `ATTN_Q_A` (fork dflash.cpp:47), with
    `graph<false>::build_dsv4` (:413).
- The fork has no `dsv4_hc_single_pass` and no SWA replay.
- Mainline's post-refactor code is not a drop-in. `dspark.cpp` at upstream is 1,058 lines, with `graph_dsv41` at
  :692-~890 and `common/speculative.cpp` `impl_draft_dspark` at :1419-1688. It uses APIs the fork lacks:
  - `llama_process`;
  - `llama_batch_ext_select_n_embd_state` (fc343a84b);
  - `llama_set_embeddings_layer_inp_dev` (2cbca389f);
  - mixed embd+token batches (0bb496dbd).
- The fork's `common/speculative.cpp` carries about +865 fork lines (3,593 total). It is a known hotspot.
- **Minimum slice:**
  1. Take the 74bca3950 version of the dflash.cpp hunk (+261, pre-refactor layout: `graph_dsv41`, the `single_pass`
     key, tensor skip, dispatch) plus a07421535's 4-line fix. Translate it to the fork's `graph<false>` style.
  2. Add the efa8709c5 SWA-bounded replay to the fork's existing dspark impl (about 30 lines):
     `swa_bound = n_swa_dft - 1 + llama_n_rs_seq` (up speculative.cpp:1015-1095).
  3. Add `llama_model_n_layer_swa`.
- It needs the main model's helpers and the rope rewrite from 1.5.

**C. mtmd vision: about 700 lines plus about 15 on the model side, plus convert scripts for the mmproj.**
- The fork has no `tools/mtmd/models/deepseek4v.cpp` and no local mtmd changes.
- Prerequisite chain:
  1. 7798007a2 (#28133, +504, V4 vision).
  2. 9400c8946 (#28154, +34: `exp_probs_b_vl`, non-causal image spans).
  3. The 74bca3950 mtmd hunks (about +200):
     - `PROJECTOR_TYPE_DEEPSEEK41V`;
     - `dsv41_n_block_tokens`;
     - bicubic resize, pad 127, at most 1024 tokens;
     - `image_newline`, `token_embd_img_start/end`;
     - `mtmd_image_preprocessor_deepseek41v`.
- #31865 (removing clip.h) is not needed if we port against the 74bca3950-era layout.
- Model side:
  - image tokens are flagged by `ubatch.embd != nullptr`, which selects the `exp_probs_b_vl` router bias (up
    deepseek41.cpp:1193-1197);
  - Engram skips embedding input (:999-1002, :385);
  - `engram_keep` (:341) expects mixed embd+token ubatches (0bb496dbd, missing in the fork). In the fork, image ubatches
    are embd-only, so the plain check should suffice. UNVERIFIED.

### 1.8 Softplus (`log1pf`)

- 74bca3950 changes `logf(1+expf(x))` to `log1pf(expf(x))` at three places: CPU unary-ops.cpp:81, CUDA unary.cu:96 and
  topk-moe.cu:86 (up line numbers).
- The fork still has the old form: unary-ops.cpp:81, unary.cu:94, topk-moe.cu:77.
- b12f22d2f (#32655) changed only metal/opencl/vulkan. Mainline CPU/CUDA = `log1pf(expf(x))`.
- The op is shared by both models:
  - If we port it, V4-0731's sqrt-softplus routing moves in the last bits, and its identity gate fails.
  - If we do not, deepseek41's routing scores differ from stock by about 1 ulp. That can flip a near-tie expert choice
    (rare; it shows in KL).
- **User decision.** Options:
  - **(a)** Port it everywhere and re-baseline V4-0731's identity reference.
  - **(b)** Add a fork-only per-op mode that only the deepseek41 graph sets. About 40 lines across the CPU/CUDA unary op
    and the topk-moe fusion. Keeps V4-0731's bits and matches stock.
  - **(c)** Leave it as is.
- My pick: (b) if token identity with stock is a gate; otherwise (a).

## 2. Fork sites that test `LLM_ARCH_DEEPSEEK4` (`git grep`, HEAD)

**SILENT-WRONG** = missing deepseek41 at this site gives wrong numbers with no error.

| # | site | role | deepseek41 decision | if missed |
|---|---|---|---|---|
| 1 | llama-arch.cpp:82, llama-arch.h:86 | name/enum | add arch + keys/tensors | loud |
| 2 | **llama-graph.cpp:1673** | shared expert: clamp gate BEFORE SiLU | add | **SILENT-WRONG**: the else branch does SiLU then clamp |
| 3 | **llama-graph.cpp:2116** | MoE-cache GPU chain, clamp order | add | **SILENT-WRONG** on cached experts (cache on ≠ off) |
| 4 | **llama-graph.cpp:2225** | routed experts, clamp order | add | **SILENT-WRONG** on every routed expert |
| 5 | **llama-graph.cpp:2300** | second MoE-cache chain | add | **SILENT-WRONG** on cached experts |
| 6 | **llama-moe-doorbell.cpp:124** `gate_clamp_first` | doorbell (CPU misses) clamp order | add | **SILENT-WRONG** on doorbell misses only (doorbell on ≠ off) |
| 7 | llama-graph.cpp:2032 (no arch test today) | weight-sum F16 clamp 6.1e-5 | add the DS41 branch `scale_bias(sum, 1, 1e-20)` (up :2586) | silent; differs from stock only when the sum < 6e-5 (very rare) |
| 8 | **llama-kv-cache.cpp:367** | always-on Hadamard rotation of indexer K for DS32/DS4/GLM_DSA | **do NOT add** (mainline `lid_k_hdmd()` = false for deepseek41) | **SILENT-WRONG if added** |
| 9 | llama-context.cpp:2932 | `graph_max_nodes` budget | add | loud (assert) |
| 10 | llama-model.cpp:195 | class mapping | add | loud |
| 11 | llama-model.cpp:543 `dsa_arch` | split-state attention owner (meta/EP) | add (mainline counts it as dsv4, up :455) | EP / `-sm tensor` only |
| 12 | llama-model.cpp:640 `mirror_attn` | split mirroring | add | EP / `-sm tensor` only |
| 13 | llama-model.cpp:3082 | nextn layer filter for the KV | add | wrong KV layer set if the GGUF carries nextn blocks (1214 main file: UNVERIFIED) |
| 14 | llama-model.cpp:3091 | `create_memory` → dsv4 cache | route to the new dsv41 cache | loud / garbage |
| 15 | llama-model.cpp:3282 | `llama_model_n_swa` = 0 | add | semi-silent: the server would try an SWA rollback / context reuse it cannot do |
| 16 | llama-model.cpp:3367 | rope type (DS family case) | add | likely **SILENT-WRONG** or abort; the default branch was not checked (UNVERIFIED) |
| 17 | llama-model-saver.cpp:301 | write compress ratios | add | quantize/save only |
| 18 | tests/test-llama-archs.cpp:453 | skip list | port upstream's cases (up tests :364, :515-584, :809, :951, :1322) | tests |
| 19 | K/V type check (up llama-context.cpp:4888) | refuse type_k ≠ type_v | add | UNVERIFIED |
| 20 | `dsv4_hc_mult > 0` (fork llama-hparams.cpp:254), DFLASH gates (fork llama-context.cpp:2938) | hyper-connections, drafter | DSpark step | - |

Checks that are not arch tests:
- **Fork CUDA top-k MoE fusion** (fork ggml-cuda.cu:2914-3040). With deepseek41's SCALE denominator, the matcher misses
  CLAMP and fuses without the norm, which then runs unfused. That is correct. #32943 would also fuse the norm (speed).
- **Fork MoE cache and doorbell.**
  - deepseek41's MoE is plain up/gate/down + SiLU with no biases (up :1200-1215), so the cache and the doorbell engage
    once sites 3/5/6 are added.
  - On AVX2, repacked MXFP4 experts skip the cache unless `--moe-cache` sets `no_extra_bufts` (fork common/arg.cpp:3335).
    Check the load log.
- **rms eps 1e-20.** Fused fp16 norms would turn it into 0 (plan 8.7).

## 3. MoE caches: mainline vs the fork

**Mainline** (src/llama-moe-cache.cpp, 3,244 lines, 23 commits since the base; line numbers from the sub-inventory):
- **Slot pool:** `--moe-cache-mib`, split per GPU like the layers.
- **Eviction:** ClassLRU. Each expert's use count decays with a half-life of 128 tokens; experts are grouped into 8 log2
  classes, with one LRU per class (:48-60).
- **Misses:** uploaded synchronously before the matmul. With `--moe-cache-cpu-share F`, a share F of the misses (once the
  cache is full) runs on the CPU instead:
  - host path :2497-2502;
  - in-graph since #34267, via CUDA internal-ops.cu:227/306-309 and `host_call`/`host_add`.
- **`--moe-cache-fit` (#34318):** picks the cache size, threads and ubatch.
- **Graph hook:** no model code at all.
  - `build_moe_ffn` → `build_lookup` (up llama-graph.cpp:2627-2629) → `build_experts` (:2793).
  - `ggml_mul_mat_id_ext` runs on the slot banks.
  - Separate passes (cached, miss, host, cpu) are joined with adds of exact zeros (:3082-3127).
  - A sched copy callback handles large batches (up llama-context.cpp:852, 3471-3554).
- **Determinism:**
  - The sum order is unchanged, but each lane's kernel changes: CPU q8_K against CUDA MMQ q8_1. That explains the S4a
    observation that 15000 MiB with share 0 gave different text.
  - Share 0.9 changing text from run to run likely comes from cache state carried across requests. UNVERIFIED.
- **#34173:** a CUDA MMID tiling. It does not touch the cache code, but it needs mmq-few.cu (0fb8f1577) and the tile_spec
  rework (#31047, #34805). The fork has neither, so it cannot be ported alone.

**Fork** (cache .cpp 769 + .h 181 lines; doorbell .cpp 380 + .h 124; doorbell-compute .cpp 133 + .h 56; plus
ggml-cuda/moe-doorbell.cu):
- **Tables:** per-layer slot pools plus `gpu_table`/`cpu_table` (h:62-90).
- **Dual chain:** the CPU `MUL_MAT_ID` uses `ids_cpu` and the GPU chain uses `ids_gpu`; they are joined with an add
  (llama-graph.cpp:2064-2087, 2289-2318). This engages only for n_tokens ≤ 8 and the plain FFN shape.
- **Misses:** never fetched for the current token; they run on the CPU. Residency changes between decodes in `step()` via
  an async worker (cpp:522), with LRU (:633) or LFRU (:587/644).
- **Doorbell:** `MOE_RING`/`MOE_JOIN` ops with a pinned mailbox. The decode stays one GPU split. It reorders the expert
  sum.
- **Requirements:** plain host experts (cpp:15-16, :87; doorbell.cpp:47-51, :85).
- **Related pieces:**
  - pinning (fork llama-model.cpp:2123-2150);
  - routing profiles;
  - prefill stream ring (ggml-backend.cpp:1610-2192).

**Overlap and conflicts:**
- **Names:** the same file names, the same class names (`llama_moe_cache`, `llama_moe_cache_layer`), and the same
  `llm_graph_params::moe_cache` and `llama_context::moe_cache`.
- **Params:** different `llama_context_params` fields — upstream has `moe_cache_size` and `moe_cache_cpu_share` (up
  llama.h:410-411); the fork has `moe_cache_mib` and `moe_cache_reserve_mib` (fork llama.h:358-359).
- **Flags:** the fork uses `--moe-cache off|N|auto`; mainline uses `--moe-cache-mib`/`-cpu-share`/`-fit`. No exact
  clash.
- **CUDA:** the fork's sentinel patches in mmid.cu (+4/-2), mmq.cu (+13) and quantize.cu (+12) sit on files mainline
  rewrote (mmid.cu 374, mmq.cuh 1,474, quantize.cu 1,168 changed lines). Mainline has its own -1 skip (d27064223).
- **Missing in the fork:** `ggml_mul_mat_id_ext`, `ggml_backend_sched_set_copy_callback`, internal-ops.cu, and the
  direct-I/O APIs.

**Recommendation: port neither mainline's cache nor #34173.**
- Neither cache is bit-identical to running with no cache, so quality is judged by KL either way.
- Mainline's cache is about 3.2k lines on infrastructure the fork lacks, and it would replace the fork's tuned design.
- deepseek41 fits the fork's cache once sites 3/5/6 are added.
- Run the quality gates with the doorbell off and on.
- The number to beat on one V100 is from the S4a stock log: `-ncmoe 39` + DSpark n-max 1 = 13.0-13.1 t/s; cache 15000 +
  cpu-share 1.0 = 11.7-12.0 t/s.

## 4. Port order (each step builds and is gated)

Reference for every gate:
- The stock build on 10.5.6.2, same file, same flags where they exist.
- KL per the quality-battery protocol.
- Read the greedy text every time.

- **P0 Worktree and trial.**
  - Branch `llama.cpp-work/165` from 966de1022.
  - Drop up deepseek41.cpp into it.
  - The compile errors are the real adaptation list.
  - Gate: that list matches sections 1-2.
- **P1 Registry, hparams and tensors, with a stub graph.**
  - Engram table as a normal mmap tensor.
  - Gate:
    - the CPU build passes;
    - the real 1214 GGUF loads to "tensors loaded";
    - `print_info` matches the stock load log key by key;
    - test-llama-archs is green for the other archs.
- **P2 dsv41 KV cache copy plus model.cpp routing.** Sites 9, 10, 14, 15, 16.
  - Port the upstream test cases (up tests/test-llama-archs.cpp :364/:809/:1322).
  - Gate: the synthetic deepseek41 model decodes on the CPU.
- **P3 Graph, dense path (`LLAMA_DSV41_SPARSE=0`), CPU.**
  - The helper base.
  - The rope rewrite.
  - No `n_kv_max`.
  - Sites 2-8.
  - Gate:
    - on the real file, CPU only, 32 tokens: per-token KL against the stock CPU logits (`--kl-divergence-base` from
      stock) is at the battery's noise floor;
    - top-1 agreement is 100 %.
- **P4 Sparse path, CUDA, one V100, experts on the CPU (`-cmoe`).**
  - Gate:
    - KL against stock with the same flags;
    - 4 texts read;
    - the #164 R-ladder is unchanged (V4-0731, GLM-5.3, Flash-Next byte identity).
- **P5 `llama_prefetch_rows`; lazy mode optional.**
  - Gate: logits identical to P4 (I/O-only change), plus t/s.
- **P6 Prompt prune (efa8709c5).**
  - Gate: the last-token logits with prune on vs off, at 2k and 16k, are identical or at KL noise. Mainline claims it is
    exact.
- **P7 Fork MoE cache and doorbell on deepseek41.** Includes the L0 repack check.
  - Gate:
    - cache on vs off at KL noise;
    - doorbell on vs off at KL noise;
    - texts read.
- **P8 Chat, DSML and thinking.**
  - Gate:
    - the ported test-chat cases pass;
    - a live tool call parses;
    - thinking works on and off.
- **P9 DSpark.**
  - Gate:
    - with greedy decoding, text with spec on is identical to spec off;
    - acceptance is close to stock's (0.67 at n-max 1).
- **P10 Vision.**
  - Gate: one image prompt, text read, KL against stock.
- **P11 Softplus decision (1.8), then the plan's section-5 speed levers.**

## 5. Size estimate (honest)

| piece | lines | basis |
|---|---|---|
| deepseek41.cpp adapted | ~1,250 | up 1,247 |
| private helper base + hparams loader | ~700-800 | up deepseek4.cpp :11-73, :184-860 |
| models.h | ~120 | up :1548-1600 + base |
| dsv41 KV cache copy | ~2,700 | up cpp 2,473 + h |
| shared guarded hunks | ~200 | 1.3, 1.6, section 2 |
| tests | ~150 | upstream test hunks |
| **text-only core** | **~5.1-5.3k** | |
| prefetch rows / lazy mode / `--ple` (optional) | ~110 / ~300 / ~250 | 185103dcf / 3 commits / 5f490d7bf |
| softplus option (b) | ~40 | 1.8 |
| chat/DSML + tests | ~340 | 1.7 A |
| DSpark | ~350-450 | 1.7 B |
| vision | ~700 + convert | 1.7 C |
| **everything** | **~7.5-8.5k (+0.7k optional loader)** | |

Effort (my estimate, on the #164 scale):
- P0-P4: 2-3 sessions. The KV cache copy is the long pole.
- P5-P7: about 1 session.
- P8-P10: 2-3 sessions. DSpark lands in the fork's hottest file.
- Total: about 5-7 sessions before speed work.

Biggest uncertainties:
- How much of mainline's dsv4-cache infrastructure (`n_rs_seq` snapshots, mask struct) can be stubbed rather than ported.
- Whether the fork's FA without `n_kv_max` is fast enough at long context.
