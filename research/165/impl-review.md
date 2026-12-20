# Independent review: docs/deepseek41-1214-impl.md (#165)

Reviewer: independent agent, 2026-12-18. I read only; I edited nothing and ran no GPU work.
What I checked against:
- the doc, the plan, research A/B/C/D, and s1-results;
- the fork at 966de1022;
- `git show upstream/master:` (80ca635e1);
- file hashes and diffs of the stock tree on 10.5.6.2, and the model directory listing there.

Totals: 2 BLOCKER, 13 MAJOR, 11 MINOR. Each finding gives its evidence. "Doc §N" means a section of the doc under review.

---

## BLOCKERS

### B1. Section 3 and L3 assume the GPU work can hide behind the CPU work. For one decoded token, it cannot.

What the doc says:
- Doc §3 sketch: "GPU 25 -> ~15-18 ms after fusions, partly hidden behind the CPU".
- Doc L3: "Hides most of the 25 ms GPU time. Expected -8 to -15 ms."

Why that cannot hold:
- Inside a layer the order is fixed: attention → HC → norm → router → routed experts.
- Layer l+1's attention needs layer l's MoE output.
- D:28 describes this chain: "GPU segment (0.59 ms) → D2H 20 KB → CPU experts → H2D 120 KB → next GPU segment".
- The doorbell does not break the chain. It overlaps only the GPU **hits** with the CPU misses (llama-graph.cpp:2091-2093, comment "the GPU runs the cache hits meanwhile").
- So the only GPU work that can overlap the CPU is:
  - the shared expert, about 2.5 ms (D §6: shexp gate/up 1.65 ms, plus part of the 3.30 ms "out_b + shexp down");
  - the routed hits, about 1-2 ms.
- Everything else stays serial: attention, about 12.9 ms; HC, 2.1; norms and quantize, about 2.0; router and top-k; the head. That is about 20-22 ms today, or about 13-17 ms if L4 lands in full.

Corrected estimate for 1 V100, using the doc's own inputs (CPU bytes 3.56 GB):

| part | ms |
|---|---|
| CPU at node-1 speed (~102 GB/s) | ~35 |
| CPU at ~130-140 GB/s (needs B2's row split) | ~26 |
| serial GPU after fusions | ~13-17 |
| handshakes (40 per token) | ~2-4 |
| **token** | **~41-56 ms = 18-24 t/s** |
| with DSpark n1 (+10 %) | ~20-26 t/s |

- The doc's figure is 25-31 t/s. Lapilli's short-chat bar is 23-30.
- So on 1 V100 we probably lose the short-chat race, unless the dynamic cache's hit rate is far above Strata's static curve (see M6).
- For 2 V100s, the same correction gives ~21-28 t/s, or ~23-31 with DSpark. The doc says 30-35.
- R4 ("may land at 22-28") should say plainly: on short chats, 1 V100 most likely does not beat the 1017 IQ2_XXS bar.
- The realistic wins are:
  - decode after long prompts (Lapilli drops to 10.6-22);
  - short-prompt prefill;
  - the same-file race (#166).
- The user should hear this before choosing D4.

### B2. L1 places whole experts on a node. With node 0 at 37 GB/s, that adds almost no bandwidth, so the "both nodes ~130 GB/s" term in §3 is not reachable.

The doc's design (L1) is: "node 1 gets as many as fit (hottest first...), node 0 the rest; two thread pools ... each computing the experts of its own node".

Problem 1: hottest-first placement sends almost no picks to node 0.
- Node 0 then holds only the coldest ~15-30 GiB, a few % of picks.
- Node 0's bandwidth sits nearly idle. The CPU phase runs at node-1 speed, not ~130 GB/s.

Problem 2: balancing by pick share does not fix it either, because the work per layer comes in whole experts.
- About 4.7 CPU experts per layer per token (6 × 0.79).
- Per-expert time: node 1 is 18.8 MB / 102 GB/s ≈ 0.18 ms; node 0 is 18.8 MB / 37 GB/s ≈ 0.51 ms.
- Layer time is max(node-1 work, node-0 work).
- With node 0 holding 27 % of the pick mass, k ~ Bin(5, 0.27) experts land on node 0. The expected layer time is **0.96 ms**, against 0.92 ms on node 1 alone.
- At the best share (~10 %) the gain is only ~5 %.

What does work:
- Strata's layout: split **every expert by rows** across the nodes, in proportion to bandwidth (~73/27 here). C idea 3 and C:61-62, `ds4_os.hpp:498-513`.
- Each output row is still a single vec_dot over the full K, so this stays exact.
- It needs a per-layer join of the two node pools, but no cross-socket barrier spin.
- It also fixes R2: node 1 then needs only ~73 % of the CPU expert bytes.

Correct L1 and the §3 arithmetic before the user picks D3.

---

## MAJOR

### M1. G-exact says the L3 doorbell must give byte-identical text against the same build without it. It cannot.

- The doorbell executor computes the **weighted sum of the misses on the host**, and MOE_JOIN adds that partial to the GPU result:
  - llama-moe-doorbell.h:7-10 ("writes their weighted sum into the slot ... adds that partial");
  - llama-moe-doorbell-compute.h:5-6 ("returns the gating-weighted sum per row").
- Without the doorbell, every lane goes through one weighted sum (`moe_weighted_reduction` on the GPU, D §3). The cache's dual chain without the doorbell adds exact zeros (llama-graph.cpp:2058-2061), so it does not move the sum order. The doorbell does.
- A §3 says the same thing: "Doorbell ... It reorders the expert sum."
- Fix: move L3 (doorbell part) to G-ref. Or define G-exact as "doorbell on vs a doorbell-on build with the lever off".

The same problem hits L1:
- If L1 lives in the doorbell executor (it has to: ggml-cpu runs one threadpool per graph), the per-node partials must be summed in a fixed order to stay byte-identical.
- L1's "the cross-expert add order is fixed by the graph" is true only on the plain ggml CPU path. L1 cannot live there without ggml-cpu changes.

### M2. The G-ref KL harness does not reach the code the speed levers change.

- `--kl-divergence-base` runs llama-perplexity: teacher-forced, batched prefill.
- The fork's cache and doorbell engage only when n_tokens ≤ `max_batch` = 8:
  - llama-moe-cache.h:39 ("nodes wider than this stay on the stock path");
  - llama-graph.cpp:2073, :2090.
- So a default-ubatch KL leg runs the stock split path and measures none of L2/L3/L1.
- The quality-battery skill already says this:
  - "KL and PPL are teacher-forced prefill ... CANNOT see decode-only damage";
  - the #151 cache batteries ran at widths ≤ 16 against a cache-off base.
- Doc §7 must state:
  - a KL ubatch ≤ 8 for every decode-path lever;
  - Level-3 exact-answer decode probes (10-15 greedy prompts through /v1/chat/completions).
- G-text ("read the text") is a coherence check, not a quality gate.

### M3. The noise floor in D1 ("`-cmoe` vs `-ncmoe 36`") is the wrong size, and it ignores the fork's known drift from upstream.

The floor is too small for the cache:
- `-ncmoe 36` puts 4 of 40 layers' lanes on the GPU (10 %).
- L2 puts 21-37 % of all lanes on the GPU, in every layer.
- The GPU-vs-CPU rounding effect grows with that share. A correct L2 can fail a 10 % floor.
- Better floor: stock `--moe-cache-mib N --moe-cache-cpu-share 1.0`, which is deterministic and coherent (plan §11). Size it to the same GPU lane share, at the same ubatch.

The fork's own drift may already exceed the floor:
- Quality-battery skill, reference table: "fork classic layer+ncmoe 0.0176 [KLD vs upstream], 95.8 % top-1 ... kernel-level, V100 FA path prime suspect".
- That drift exists with no speed lever at all. It may already be above a stock-vs-stock placement floor at P4.
- The gate needs a "fork port vs stock, no levers" baseline leg. Each lever is then judged against that baseline. Otherwise P4 fails for reasons unrelated to the port.

### M4. The levers make output depend on history (dynamic cache). The gate never says whether that is allowed.

- Plan §11, S4a: stock's `cpu-share 0.9` was REJECTED because "text changes run to run". Stock's cache with share 1.0 was kept because it is "deterministic".
- The fork's cache changes residency between steps, by LRU/LFRU (A §3; llama-moe-cache.h:49). So the text depends on earlier requests, and DSpark changes the step count.
- Then G-exact "DSpark spec-on == spec-off" (P7) holds only with the cache **frozen**. B §8.1 proposes "a frozen mode".

D1 must add three things:
1. Must the same request after a restart give the same text?
2. A frozen-cache mode for the gates.
3. G-exact legs run with residency frozen.

### M5. The VRAM budget double-counts: the 14 GB cache and the 8 GB DSpark drafter cannot both be on one card.

- §3 sizes L2 at "one V100's spare ~14 GB → 745 experts → 21 %". It then adds "+ DSpark n1 (~+10 %)".
- The drafter file is 7.98 GB (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` on 10.5.6.2). Stock runs it whole on the GPU.
- With the drafter on the card, ~7 GB is left → ~370 experts → roughly 13 % coverage on Strata's curve.
- Lapilli keeps only 32 of 128 drafter experts per stage on the GPU (2.44 GiB; B §5) and still loses 73→66 slots.
- L7 must say where the drafter's experts live. §3 must budget VRAM with a measured dense + KV + compute size. "~14 GB spare" is Strata's figure for Strata's engine (C:87).

### M6. The hit-rate inputs come from Strata's static profile, from an older checkpoint. The PCIe cost of a dynamic cache is not modelled.

The profile is from the wrong checkpoint:
- Strata deleted its DeepSeek engine on 2026-11-11 (C:5, :22), before 1214 existed.
- So `profile-2.00.bin` is a 1017-or-earlier routing profile.
- 1214's router frequencies may differ. Mark this UNVERIFIED, and add a step: record a 1214 profile. The fork writes one at teardown (llama-moe-cache.h:54).

Static vs dynamic:
- Lapilli reaches 80 % VRAM hits with 17 % of slots (B §0). That is far above a static curve.
- Lapilli pays for it with 5.8 % promotions per lookup: ≈14 experts per token.
- At 18.8 MB each, that is ≈263 MB per token ≈ 39 ms of PCIe per token. That cannot be sustained at 25-30 t/s.
- The fork already has fill budgets (`fill_share_db 0.35`, `pcie_gbps 11.0`; llama-moe-cache.h:51-53).
- The doc should:
  - model a fill budget (≈ 0.35 × 6.7 GB/s × 35 ms ≈ 80 MB, about 4 experts per token);
  - set `pcie_gbps` to the measured 6.7, not the default 11.
- The upside B1 depends on (dynamic hits well above the static ~21 %) is the largest unknown in the plan. Name it as such.

### M7. L6 and section 2 rely on "PINNED memory" for prefill, but S1 measured pinned at no faster than pageable here.

- S1 (b): pinned 6.70 GB/s against pageable 6.57-6.58 GB/s for 2 GiB copies. "Pageable is within 2 % of pinned for big copies here."
- D §8: stock op-offload prefill already runs at a 6.92 GB/s median from pageable mmap.
- So pinning is not a prefill lever on this box. The levers are bytes and overlap:
  - prompt prune: with layers 21-39 skipped for far rows, ≈ 21/40 of the expert bytes;
  - ub 8192 (VRAM at ub 4096 peaked at 13 GB, D §8);
  - keeping GPU-resident experts out of the stream;
  - a cross-layer read-ahead (Lapilli "ahead" mode, B §3);
  - on 2 GPUs, both links (≈9.3 GB/s together; S1: 4.67 per GPU when they share the uplink).
- Rough check (DERIVED): with the prune, a ub 4096 pass moves ≈ 21/40 × ~200 GB → ≈16 s → ≈250 t/s on long prompts. So Lapilli's 240-280 is reachable without pinning.

Pinning also has a cost:
- The fork's pinning registers whole mapped GGUF buffers (llama-model.cpp:2123-2150).
- The auto rule (host weights ≤ RAM/2) is false here. Forced `=1` would also try to pin the 195 GiB Engram shard (shard 00008, 208.9 GB).
- Registered pages cannot be migrated, which conflicts with L1's `move_pages`.

### M8. Port dependency missing: the Engram table must be marked as a gather table, or MAP_POPULATE reads all 195 GiB at load.

- The fork maps every shard with prefetch = MAP_POPULATE plus WILLNEED (llama-mmap.cpp:532-541; llama-model.cpp:1965 `init_mappings(true, ...)`).
- Only tensors listed by `gather_tables()` are left out, and only when `LLAMA_MMAP_RANDOM` is set (llama-model.cpp:1951-1958; llama-mmap.cpp:444-452). That setting is off by default.
- P1 says "Engram table as a normal mmap tensor". As written, a load would page in shard 00008 (208.9 GB) on a box whose page cache is already full of experts. Experts would be evicted, and the load would take a long time.
- The fork **already has** the equivalent of mainline's `llama_prefetch_rows`:
  - `llama_model::prefetch_rows` and `gather_tables()` (llama-model.h:742-756);
  - `prefetch_rows` in llama-mmap.cpp:616.
- So doc §4 ("llama_prefetch_rows ... NOT ported / optional later") and A §1.5 ("Not in the fork") are both wrong. Add to P1:
  - `gather_tables()` returns `per_layer_tok_embd`;
  - `LLAMA_MMAP_RANDOM=1` in the serve shape;
  - a `prefetch_rows` call in the Engram gather.

### M9. Silent-wrong site missing from the list: the token stored for embedding (image) rows feeds the Engram hash.

- Fork llama-kv-cache.cpp:1258-1264: for an embd ubatch, the fork stores `ple_image_token_id` if it is non-zero, else `ple_eos_token_id`.
- Mainline stores `hparams.ple_embd_token` (up llama-kv-cache.cpp:1204). That defaults to `LLAMA_TOKEN_NULL` for deepseek41; only qwen4exp sets it (up qwen4exp.cpp:117).
- `get_prev_tokens` (the Engram hash input) reads these values through the SWA cache (up llama-kv-cache-dsv4.cpp:2104-2106).
- So with vision on, every n-gram that spans image positions hashes differently from stock. There is no error.
- A §1.3 lists this. The doc's site list in §4 dropped it. Vision is in scope.

### M10. Prompt prune is in G-exact (byte-identical), but its own gate (P5) and Lapilli's numbers say rounding moves.

- §7 G-exact lists "prompt prune" as byte-identical. P5 says "identical or KL noise".
- Lapilli's prompt skip is "exact math, rounding only (KL 2.4e-6 to 1.2e-3 on the last prompt row)" (B §3).
- Pruning changes ubatch row counts at layers > last source, so MMQ tiling and stream-k change the rounding of the rows that remain.
- Move the prune to G-ref, with P5's wording.

### M11. The success bar is ambiguous. That is a missing decision.

- §1 states two bars:
  - "The bar (Lapilli v0.12 ... 1017 GSQ-RCO IQ2_XXS)": 23-30 t/s short chat;
  - "#166 ... the fair bar".
- These are very different targets, given B1:
  - Lapilli's file moves 2.2× fewer bytes per expert (B §0);
  - its pack is far lower quality (KLD 0.43).
- The user should pick which one "beat Lapilli" means, and which legs must be won (short decode, long-context decode, short and long prefill). Add a D0.

### M12. Sequencing: D2 (softplus) is at P9, but the P3/P4 gates compare against stock, which already uses `log1pf`.

- P3 asks for "top-1 100 %" against stock CPU logits. Without D2, the routing scores differ by about 1 ulp, and near-ties can flip (A §1.8).
- D2 is ~40 lines. Do it before P3.
- Then P3, which is CPU only and uses the same ggml-cpu kernels, can aim for **bitwise identical logits** to stock CPU on the dense path. That catches port mistakes far better than a KL floor.
- Hashes I checked: stock `unary-ops.cpp`, `quants.c`, `unary.cu`, `topk-moe.cu` and `deepseek41.cpp` are identical to upstream/master.

### M13. D3(a) "page cache + engine-driven `mbind`" will not place page-cache pages.

- Linux applies a VMA mempolicy (mbind) to anonymous and shmem memory. **Page-cache pages of a regular file are allocated by the faulting task's policy, not the VMA's.**
- So mbind on the GGUF mapping does nothing for experts. The options that do work:
  - set the task policy while pre-faulting, which is what the `numactl --preferred=1 cat` preload already does;
  - `move_pages()` / `migrate_pages()`. Without CAP_SYS_NICE, `MPOL_MF_MOVE` moves only pages that no other process maps. A second container mapping the same file blocks migration.
- Registered (pinned) pages cannot migrate (see M7).
- B2's row split needs placement at sub-tensor granularity: rows of 2,720 B for gate/up and 1,224 B for down, inside a 4 KiB page cache. Page-aligned slices are needed.
- Option (b) anonymous per-node buffers avoids all of this, but costs 269 GiB of anon RAM.
- Add these facts to D3.

---

## MINOR

### m1. L0 is mostly already done.

- `--moe-cache` already sets `no_extra_bufts = true` (common/arg.cpp:3335-3337, "the slot copies need the canonical expert layout").
- The doorbell refuses extra-buft experts (llama-moe-doorbell.cpp:47-51, :85-88). The plan already noted this.
- Also: D's stock profile shows `ggml_vec_dot_mxfp4_q8_0` at 63 % of CPU samples (D §3), not a repack gemv. So stock's `-cmoe` decode does not seem to run repacked experts either.
- L0 is a check, not a lever. Its "Exact" label only means "same as stock", if stock is not repacked. Confirm with stock's load log (CPU_REPACK buffer size).

### m2. Section 2 mixes units.

- "experts 289 GB > node 1's 258 GB": 289 is decimal GB (269 GiB); 258 is numastat MiB/1000 (252 GiB = 270.6 GB).
- The conclusion holds. Use GiB on both sides: 269 vs 252.

### m3. The router precision claim depends on how logits reach the MoE function.

- The deepseek41 graph computes the router logits itself and passes them in as `probs_in` (up deepseek41.cpp:1189-1209).
- The fork's `set_prec(F32)` fires only when `build_moe_ffn` computes the logits itself (fork llama-graph.cpp:1861-1864).
- No effect for this file: `ffn_gate_inp` is F32 (D §6). But A's "same effect" is only true by luck. Set the precision in the deepseek41 graph.

### m4. Silent and semi-silent sites that §4 drops (they are in A §2).

- Site 13: llama-model.cpp:3082 nextn KV layer filter. `compress_ratios` has 43 entries.
- Site 15: llama-model.cpp:3282, `llama_model_n_swa` = 0. Without it the server attempts SWA rollback or context reuse it cannot do.
- Site 19: the K==V type check.
- Rope type at :3367 should not stay "to check". The switch's fallthrough returns `LLAMA_ROPE_TYPE_NONE` (llama-model.cpp:3494). Only a -Wswitch warning flags it. Add the case and treat a -Wswitch warning as an error in P1.

### m5. Weight-sum site (:2032), a speed note.

- Using mainline's `scale_bias(sum, 1, 1e-20)` makes the fork's CUDA top-k MoE fusion fail to match the norm (A §2, "fuses without the norm, which then runs unfused").
- For sums ≥ 6.1e-5 both forms give the same f32 value. So keeping the fork's clamp form for deepseek41 is the same numbers in practice and keeps the fusion.
- Worth a line in D2 or L4.

### m6. `n_kv_max` matters for prefill only, not for decode.

- Decode (nt ≤ 32, FA on, F16 masks) takes the gather path, which does not use `n_kv_max` (up deepseek41.cpp:832-896).
- Only the dense masked path (prefill) loses it (:917-923).
- So "slower long context" means slower **long-prompt prefill attention**. That is one of the race legs; its size is unmeasured.
- The ~10 missing upstream CUDA indexer commits (A §1.5, "speed only", not listed) affect long-context **decode**, which is our best race leg (B1). List and classify them.

### m7. The view + rope + concat rewrite adds concat kernels.

- Roughly 80-120 extra small kernels per token (q, kv, out, compressor uses).
- L4 is trying to remove tiny kernels. Note the cost, or port `ggml_rope_set_offset` later as a speed item.

### m8. L5 (tail stalls) should come first, not after L4.

- Stalls are ~10 % of mean t/s and appear in random layers (D §7).
- They add noise to every lever's A/B. At minimum, fix the measurement rule now: median and mean ms/token, plus a stall count.
- D §5 names a likely cause the doc leaves out: Engram rows fault onto node 1 at ~200 KB per token, pressuring node-1 page cache.
- Add the lever: Engram reads with pread/O_DIRECT, or Engram page cache on node 0.

### m9. The node-0 DIMM question is a precondition for L1, not only risk R3.

- L1's value (B2) depends almost entirely on node-0 bandwidth.
- Ask the user to check the DIMM (S1 (a)) before building L1.

### m10. The "stock = upstream/master" claim checks out for the relevant files.

I hashed 13 files.
- Identical: deepseek41.cpp, llama-kv-cache-dsv4.cpp, llama-kv-cache.cpp, deepseek4.cpp, dspark.cpp, parsers/deepseek.cpp, unary.cu, topk-moe.cu, unary-ops.cpp, x86 quants.c.
- Different:
  - llama-graph.cpp (stock lacks upstream's `build_relu_clamp`, `router_bias_on_logits` and an attention-mask argument);
  - speculative.cpp (one `moe_cache_fit` line);
  - mmvq.cu (one cast).
- None of these touch deepseek41. Worth one line in §4 so P3's bitwise goal (M12) has a basis.

### m11. Lapilli P2P caveat for L8.

- L8 lists "Lapilli-style 'peer' expert reads over NVLink".
- Lapilli itself keeps P2P off on Volta ("wrong data on the test machine", B §9, `docs/v100.md:141`).
- Name that risk in L8.

---

## Checked and correct (no finding)

- Clamp-site line numbers: llama-graph.cpp 1673 / 2116 / 2225 / 2300, and doorbell.cpp:124 `gate_clamp_first`.
- llama-kv-cache.cpp:367: the always-on indexer Hadamard. Mainline's `lid_k_hdmd()` returns false for deepseek41 (up models.h:1552).
- Softplus forms: fork unary-ops.cpp:81, unary.cu:94, topk-moe.cu:77.
- repack.cpp:4695-4699 (MXFP4 → `mxfp4_8x8_q8_0` on AVX2).
- The rope view + rope + concat in deepseek4.cpp:881-917.
- The prefill stream ring exists (ggml-backend.cpp:1847, :2180).
- The fork's cache already has profiles and LFRU.
- The Engram table is its own numbered shard (00008, 208.9 GB). A marked this UNVERIFIED; it is now verified.
- Section 2 numbers match the plan log and D: 7.1-7.3, 10.1-11.2, 13.0-13.1, 15.7-15.9, 12.8-14.8, and 43 / 98-102 / 134-135.
- D's per-layer 23.0 ms for layers 36-39 and 41.7 ms for layers 0-35 sum correctly.
- The L2 arithmetic (-9 ms at 21 % of 44 ms) is internally consistent, given its inputs (M5, M6).

## Suggested changes to the doc, in short

1. Rewrite §3 with the serial-GPU model (B1) and the row-split L1 (B2). State the 1-V100 short-chat verdict plainly, and add D0 (M11).
2. §7: add a KL ubatch ≤ 8, decode probes, a no-lever port baseline, a floor sized to the cache's GPU lane share, and a frozen-cache mode. Move the doorbell and prompt prune from G-exact to G-ref. Add the reproducibility decision (M1-M4, M10).
3. §4/§5: add `gather_tables` + `LLAMA_MMAP_RANDOM` to P1 (M8); the embd-token site (M9); sites 13/15/19 and the rope case (m4); D2 before P3, with a bitwise P3 goal (M12); a "record a 1214 profile" step (M6); a VRAM budget step (M5).
4. §6: L0 becomes a check (m1); L6 drops "pinned" and adds bytes/overlap levers (M7); L7 places the drafter (M5); L5 moves first and gains the Engram O_DIRECT lever (m8); L2 gains a fill budget (M6).
5. §9 D3: add the page-cache mempolicy facts (M13), and make the node-0 DIMM a precondition (m9).
