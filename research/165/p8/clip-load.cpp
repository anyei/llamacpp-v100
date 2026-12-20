// load an mmproj and encode a synthetic image on the CPU: checks tensors, graph shapes and token count (no text model)
#include "clip.h"
#include "clip-impl.h"
#include "mtmd-image.h"
#include <cstdio>
#include <cmath>
int main(int argc, char ** argv) {
    clip_context_params p{}; p.use_gpu = false; p.flash_attn_type = CLIP_FLASH_ATTN_TYPE_AUTO; p.image_min_tokens = p.image_max_tokens = -1; p.warmup = false;
    auto r = clip_init(argv[1], p); if (!r.ctx_v) { printf("load FAILED\n"); return 1; }
    for (auto sz : { clip_image_size{300, 200}, clip_image_size{1000, 333}, clip_image_size{4000, 3000} }) {
        clip_image_u8 img; img.set_size(sz, false); for (int y = 0; y < sz.height; ++y) for (int x = 0; x < sz.width; ++x) img.set_pixel(x, y, { (uint8_t) (x*7), (uint8_t) (y*5), (uint8_t) (x + y) });
        mtmd_image_preprocessor_deepseek41v pre(r.ctx_v); auto out = pre.preprocess(img);
        const auto & e = out.entries.at(0); const int n = clip_n_output_tokens(r.ctx_v, &e);
        printf("%dx%d -> %dx%d px, %d tokens", sz.width, sz.height, e.nx(), e.ny(), n); fflush(stdout);
        if (argc > 2 && sz.width <= 1000) { std::vector<float> v; v.resize((size_t) n*clip_n_mmproj_embd(r.ctx_v)); const bool ok = clip_image_encode(r.ctx_v, 16, &e, v); double s = 0; for (float f : v) s += f*f; printf(" | encode %s, rms %.5f", ok ? "ok" : "FAILED", std::sqrt(s/v.size())); }
        printf("\n");
    }
}
