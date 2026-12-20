#include "models.h"

// MuseGlimmer vision encoder: 50-layer ViT with 2D RoPE, sparse block-diagonal
// window attention (every 4th + last layer global), pixel-shuffle downsample, then
// adapter MLP + LLM's vision_projection.
//
// Several quantities are precomputed on host and fed as named graph inputs (filled in
// clip.cpp set_input, PROJECTOR_TYPE_MUSE_GLIMMER branch):
//   muse_glimmer_pos_w/_h [n_tok] i32         : 1-indexed RoPE positions (sparse-permuted order)
//   muse_glimmer_sp_perm  [n_tok] i32         : window grouping permutation (applied after ln_pre)
//   muse_glimmer_inv_perm [n_tok] i32         : inverse of sp_perm (applied after blocks)
//   muse_glimmer_ds_perm  [n_pooled] i32      : pixel-shuffle gather (original order, after the pooling of video frames)
//   muse_glimmer_sp_mask  [n_tok, n_tok] f32  : block-diagonal window mask (sparse layers)
ggml_cgraph * clip_graph_muse_glimmer::build() {
    GGML_ASSERT(n_batch == 1 || n_batch == 2); // an image, or a pair of video frames

    const int ds = hparams.n_merge;              // downsample factor (2)
    const int sf = hparams.muse_glimmer_sparse_factor;   // 4
    const int pf = img_batch->is_video ? hparams.video_pool_factor : 1;
    GGML_ASSERT(n_patches_x % (ds * pf) == 0 && n_patches_y % (ds * pf) == 0);

    const int n_tok     = n_patches;
    const int n_pooled  = (n_patches_x / pf) * (n_patches_y / pf);
    const int n_out     = n_pooled / (ds * ds);
    const float rope_base = hparams.rope_theta;  // 10000

    auto inp_i32 = [&](const char * name, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };

    ggml_tensor * pos_w    = inp_i32("muse_glimmer_pos_w",    n_tok);
    ggml_tensor * pos_h    = inp_i32("muse_glimmer_pos_h",    n_tok);
    ggml_tensor * sp_perm  = inp_i32("muse_glimmer_sp_perm",  n_tok);
    ggml_tensor * inv_perm = inp_i32("muse_glimmer_inv_perm", n_tok);
    ggml_tensor * ds_perm  = inp_i32("muse_glimmer_ds_perm",  n_pooled);

    ggml_tensor * sp_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tok, n_tok);
    ggml_set_name(sp_mask, "muse_glimmer_sp_mask");
    ggml_set_input(sp_mask);

    // bilinear-resized learned pos-emb; 1.0 was trained with the grid's height and width swapped
    const int  n_per_side  = (int) std::sqrt(model.position_embeddings->ne[1]);
    const bool swap_pos_wh = proj_type == PROJECTOR_TYPE_MUSE_GLIMMER;
    ggml_tensor * pos_embd = ggml_reshape_3d(ctx0, model.position_embeddings, n_embd, n_per_side, n_per_side);
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = ggml_interpolate(ctx0, pos_embd,
            swap_pos_wh ? n_patches_y : n_patches_x,
            swap_pos_wh ? n_patches_x : n_patches_y, n_embd, 1, GGML_SCALE_MODE_BILINEAR);
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, n_tok);

    // patchify. The trained patch embedding is a conv3d over 2 frames: two conv2d kernels, summed. A still image goes
    // through both. Files converted before 1.5 hold the two folded into one, for the average of the frames.
    auto conv = [&](ggml_tensor * kernel, ggml_tensor * pixels) {
        return ggml_conv_2d(ctx0, kernel, pixels, patch_size, patch_size, 0, 0, 1, 1);
    };
    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * frame_0 = inp_raw;
    ggml_tensor * frame_1 = inp_raw;
    if (n_batch == 2) {
        frame_0 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, inp_raw->nb[1], inp_raw->nb[2], 0);
        frame_1 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, inp_raw->nb[1], inp_raw->nb[2], inp_raw->nb[3]);
    }
    ggml_tensor * x = nullptr;
    if (model.patch_embeddings_1 != nullptr) {
        x = ggml_add(ctx0, conv(model.patch_embeddings_0, frame_0), conv(model.patch_embeddings_1, frame_1));
    } else if (n_batch == 2) {
        x = conv(model.patch_embeddings_0, ggml_scale(ctx0, ggml_add(ctx0, frame_0, frame_1), 0.5f));
    } else {
        x = conv(model.patch_embeddings_0, inp_raw);
    }
    x = ggml_reshape_2d(ctx0, x, n_tok, n_embd);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                                      // [n_embd, n_tok]
    x = ggml_add(ctx0, x, pos_embd);
    cb(x, "after_posemb", -1);

    // group patches into pgrid x pgrid windows (sparse attention order)
    x = ggml_get_rows(ctx0, x, sp_perm);
    cb(x, "after_sp_perm", -1);

    // per-layer mask: sparse layers get sp_mask, global layers (every sf-th and last) get none
    std::vector<ggml_tensor *> attn_mask_layers(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_global = (il == n_layer - 1) || ((il + 1) % sf == 0);
        attn_mask_layers[il] = is_global ? nullptr : sp_mask;
    }

    // 2D RoPE: first half of head_dim uses width pos, second half uses height pos
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, rope_base, false);
    };

    build_vit_opts opts;
    opts.attn_mask_layers = std::move(attn_mask_layers);

    // pre_ln, per-layer transformer, post_ln (all inside build_vit); reference uses exact (erf) GELU
    x = build_vit(x, n_tok, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr, add_pos, opts);

    // un-permute back to original grid order
    x = ggml_get_rows(ctx0, x, inv_perm);
    cb(x, "after_inv_perm", -1);

    if (pf > 1) {
        x = ggml_reshape_3d(ctx0, x, n_embd, n_patches_x, n_patches_y);                // [c, w, h]
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));                        // [w, h, c]
        x = ggml_pool_2d(ctx0, x, GGML_OP_POOL_AVG, pf, pf, pf, pf, 0, 0);
        x = ggml_permute(ctx0, x, 1, 2, 0, 3);                                         // [c, w/pf, h/pf]
        x = ggml_cont_2d(ctx0, x, n_embd, n_pooled);
        cb(x, "after_video_pool", -1);
    }

    // pixel-shuffle downsample: gather f*f spatial neighbors then concat channel-outer.
    // out[c*(ds*ds)+s, o] = x[ds_perm gathered][o*(ds*ds)+s, c]
    x = ggml_get_rows(ctx0, x, ds_perm);                 // [n_embd, n_pooled], grouped
    x = ggml_reshape_3d(ctx0, x, n_embd, ds * ds, n_out);// [c, s, o]
    x = ggml_permute(ctx0, x, 1, 0, 2, 3);               // [s, c, o]
    x = ggml_cont(ctx0, x);
    x = ggml_reshape_2d(ctx0, x, n_embd * ds * ds, n_out); // [6144, n_out]
    cb(x, "encoder_out", -1);

    // adapter (6144->4096->4096, exact GELU each) + LLM vision_projection (4096->6656)
    x = build_mm(model.mm_0_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_1_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_2_w, x);                       // [6656, n_out]
    cb(x, "projected", -1);

    ggml_build_forward_expand(gf, x);
    return gf;
}
