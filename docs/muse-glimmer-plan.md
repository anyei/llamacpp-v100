# #167 - Muse Glimmer 1.5 30B on the fork: plan

State: 2026-12-20. User: "full support"; go for the whole plan given the same night, code review at the end. Branch `167` from master
3e96523a6. Nothing is pushed, merged or rolled by this task.

## Goal and bar

Text, chat (thinking, tool calls, JSON schema), the DFlash drafter, images and video of `Muse-Glimmer-1.5-30B` in our llama-server, with
stock's answers and at least stock's speed. Reference 1 (speed, 2026-12-19): stock 6ffc54b77 on one V100, 131,072 context: 37.9 t/s plain,
51.0 greedy / 48.8 at temperature 1 with DFlash `--spec-draft-n-max 2`, prompt ~710 t/s. Reference 2 (answers, images, video): a build of
upstream/master 3e09b6332 (2026-12-19), the first with 1.5's vision.

## What exists

Mainline added the model in #26841 (62bf73d25, 2026-08-10), 11 days after our merge base (9b2a08881, 2026-07-30), in the file layout the fork
still has (`common/chat.cpp`, `tools/mtmd/clip.cpp`). A trial pick of it onto 3e96523a6: 22 files, 3 small conflicts. Everything later
is in mainline's new layout and is ported by hand.

| Piece | Source | In the fork |
|---|---|---|
| Arch, graph, hparams | 62bf73d25; SWA pattern and rope as today in `muse-glimmer.cpp` | pick |
| Token crop before gate and output projection in the last layer | 3bf411934 | small edit; speed only |
| Tokenizer `inkling2` (1.5 only; 1.0 has another name) | `llama-vocab.cpp:3004` | `GPT4O` split, no BOS, no space cleaning, `ignore_merges` |
| Chat parser | 62bf73d25 + 0b1bad14f, 7ab4ee7ba, 139997d8e | in `chat.cpp`, with the fork's parser API and the mainline test cases |
| DFlash target side | `res->t_layer_inp[il]` in the graph | in the pick |
| DFlash: embeddings batches feed the drafter | 62bf73d25 `speculative.cpp` | in the pick; touches every DFlash target with images |
| Vision 1.0 | 62bf73d25 | pick |
| Vision 1.5: projector `muse-glimmer-1.5`, position grid order, two-slab patch embedding | 9581154a2, b4db4ebf8 | by hand in `clip.cpp`, `muse-glimmer.cpp` |
| BF16 accumulation in the vision graph | d01252fb5 | `GGML_PREC_BF16` does not exist in the fork: F32 accumulation or the default, decided by the comparison with stock |
| Video | b4db4ebf8, 998b40928 | by hand, see below |
| Converter | 62bf73d25 + b4db4ebf8 | pick + the 1.5 projector |
| Model saver | 542348a35 | optional; the pick lists the arch as not savable |

## Design points that are not a copy

**Video.** The fork's reader (`mtmd_helper_video`) resamples with ffmpeg's fps filter, starts with the text "Video:" and stamps `[0m5.00s]` every
5 s. Muse Glimmer 1.5 wants: at most 600 frames at 2 fps, an even number of them, picked by index from the source frames; `<|vid_start|>`,
`Time: X.Xs` before each pair, `<|vid_frame_separator|>` between pairs, `<|vid_end|>`; each pair encoded as one, pooled 2x2, at most 256 tokens.
- `mtmd_bitmap` gets `is_video`. The reader sets it on frames, the lazy bitmap of a video carries it too.
- The reader asks mtmd for the model's video format. For every other model it is the present one: no change in their prompts.
- The index list is applied while reading: ffmpeg delivers all frames, the reader drops those not listed.
- The tokenizer wraps a video in the model's begin/end tokens, parses the separators as special tokens, and leaves out the image markers
  around the pairs.
- **Pairing.** The fork joins any two neighbouring images of one size for models that merge frames (Qwen-VL). For Muse Glimmer only two video
  frames may be joined: two still photos of the same size stay two images.
- `clip_n_output_tokens` and the encoder must know that an input is video (pool factor 2): the flag goes on `clip_image_f32_batch`, and the
  token counts take it as a parameter.

**A single frame or still image with the two-slab patch embedding.** The still image goes through both slabs (the same picture twice), as Qwen-VL's
`build_inp_with_temporal_merge` does.

**Fork features.** The model is dense: MoE cache, doorbell, NUMA split and SSD streaming do not apply. It must work with one card, two cards by
layer, quantized KV, context shift off/on as stock, and prompt caching over images. `-sm tensor` uses an arch list: Muse Glimmer is
checked there and refused cleanly if it does not work.

## Steps and gates

| Step | Gate |
|---|---|
| M0 stock reference build | runs 1.5 text, DFlash, image |
| M1 arch + tokenizer | token ids equal to stock on mixed text (code, Spanish, emoji, CJK, special tokens); KL against stock's logits at its own noise floor; greedy texts read |
| M2 chat | mainline's Muse cases in `test-chat`; the rest of `test-chat` unchanged; live: thinking split, tool call round trip, JSON schema |
| M3 DFlash | greedy text equal to no drafter (up to batch rounding, judged against stock doing the same); acceptance and speed at or above the bar; acceptance of an older DFlash target unchanged |
| M4 images | token count per image equal to stock; embeddings against stock (cosine, max error); answers on photos, text in images, two images of one size, very wide and tiny images; with DFlash |
| M5 video | chunk list (texts, token counts) equal to stock on clips with odd/even frames and other fps; answers; Qwen-VL style models: prompt unchanged |
| M6 two V100s, quantized KV, long prompt, cache reuse | no crash, texts read, speed |
| M7 no regression | `test-llama-archs`, `test-chat`, existing models on the X99: one run before and after, texts identical |
| M8 code review of the whole branch, fixes, then the brief | findings listed |

## Risks

- R1 Silent vision errors (wrong position grid or slab order give plausible but poor answers): hence embeddings against stock, not only answers.
- R2 Shared code: `speculative.cpp`, mtmd's tokenizer and bitmap are used by every model. Each change keyed to this model or proved neutral.
- R3 1.0 files: kept working as in mainline (position grid swapped), but no 1.0 file is here to test; said so in the brief.
- R4 The Lapilli service holds card 1 and 284 GB RAM during the tests: cards 0 and 2 only, and no speed runs while it answers.
- R5 ffmpeg must exist where the server runs: the fork's image may lack it. Checked at M5.

## Review (2026-12-20, separate pass against the code)

| # | Finding | Change |
|---|---|---|
| 1 | `llm_arch_supports_sm_tensor` is a deny list: a new arch is let through without being tested. With 2 KV heads a split over 3 cards cannot divide them | M6 tests `-sm tensor` on two cards; denied if it fails |
| 2 | `GGML_PREC_BF16` is only about the accumulator of the vision products; mainline added it on 12-19, after the first 1.5 support | Not a blocker. M4 decides between default and F32 by the embeddings |
| 3 | `clip_image_f32_batch::clone()` lists its fields by hand | `is_video` goes there too, else a copied batch loses the pooling |
| 4 | The tokenizer pairs frames before it wraps a video; the wrap must not sit between two frames, and a placeholder bitmap (token counting in the server) must carry `is_video` too, or counts and encoding differ | M5 checks counts through the server's token counting as well |
| 5 | `inkling2` clears the BOS id BEFORE the GGUF's own ids are read; the order matters | Same place as mainline |
| 6 | The sliding pattern may be a number (1.0) or an array (1.5 file: booleans) | M1 prints the pattern: every 4th layer full |
| 7 | The plan had no check that the drafter change for embeddings batches leaves DeepSeek 4.1 (DSpark shares the class) alone | M7: `test-llama-archs`; a DSpark run with an image is listed as not tested in #165 and stays so unless it fits the night |

## Results (2026-12-20)

Branch `167`, seven commits, not pushed or merged, no image built. X99, V100 32 GB, UD-Q4_K_XL; stock = mainline 3e09b6332.

| Check | Result |
|---|---|
| Quality against stock (KL) | 0.000004 on one GPU, 0.000037 with `-sm tensor` on two; stock's own noise is 0.000005 |
| Token ids, chat prompts | Equal to stock, except: typed text parts are joined with a newline (older engine), `none` = low, `max` = xhigh |
| Speed, one GPU | plain 36.8 t/s (stock 37.9); DFlash n-max 2: 47.0 at temp 0, 48.3 at temp 1 (stock 50.6 / 48.8) |
| Speed, two GPUs `-sm tensor` | plain 52.2; DFlash 62.6 / 60.9 (measured before the review fixes) |
| Prompt, one GPU with the drafter | 15k tokens: 627 t/s (stock 701) |
| Images | PNG input equal, all 1,269 compared graph nodes match up to rounding; JPEG differs slightly (mainline moved to another decoder) |
| Video | Same token counts and time stamps as stock on 4 clips (3 of them re-read after the review fixes) |
| Other uses | 2 slots, q8_0 cache, `-sm layer`, `-sm tensor` also with `-ts 2,1`, cache reuse, context shift (needs `--swa-full`) |
| Other models | Qwen3.8 27B: 5 of 5 texts identical to master without a drafter; its DFlash 76.2 -> 79.8 t/s, same text |

Code review: 9 findings, all fixed (commit 7): `$ref` in JSON schemas, tool call after a second round of thinking, thinking budget, effort for the
1.0 template, uneven-rate and endless videos, tokenizer hash in the converter, gate slices under an uneven `-sm tensor`, fixed order of the GPU top-k.

Not tested: Muse Glimmer 1.0 with a real model, the converter on the original checkpoint, three GPUs, RPC, the Kepler build.

Left, found on the way and older than this branch:
- Qwen with a DFlash drafter fails on every image or video (error 500): M-RoPE positions jump, the drafter's cache wants them consecutive.
- Two photos of one size reach Qwen as one image (the video frame pairing).
- `test-llama-archs` dies at random with "CUDA error: invalid argument"; not with `GGML_CUDA_REGISTER_HOST=0`. Suspect: copies that cross the edge of a page-locked region (not proven).
- `test-llama-archs`: `deepseek32` asserts in the meta backend.
- Speed still open: stock quantizes a matmul input once for several readers (141 against 464 quantize calls per DFlash round).
