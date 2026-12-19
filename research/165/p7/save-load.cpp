// plain save/load check: decode P tokens, save the sequence, load it into a fresh context, continue both; logits must match
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1; const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    auto mk = [&]() { auto cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = cp.n_ubatch = 256; cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; return llama_init_from_model(m, cp); };
    auto tok = [&](int p) { return (llama_token) ((p*37 + 11) % nv); };
    auto dec = [&](llama_context * c, int p0, int n) { auto b = llama_batch_init(n, 0, 1); for (int i = 0; i < n; ++i) { b.token[i]=tok(p0+i); b.pos[i]=p0+i; b.n_seq_id[i]=1; b.seq_id[i][0]=0; b.logits[i]=i==n-1; } b.n_tokens=n;
        if (llama_decode(c, b)) { printf("decode failed\n"); exit(1); } auto * l = llama_get_logits_ith(c, -1); std::vector<float> v(l, l + nv); llama_batch_free(b); return v; };
    for (int P : { 7, 8, 40, 61 }) {
        auto * A = mk(), * C = mk(); dec(A, 0, P);
        std::vector<uint8_t> v(llama_state_seq_get_size(A, 0)); v.resize(llama_state_seq_get_data(A, v.data(), v.size(), 0));
        llama_state_seq_set_data(C, v.data(), v.size(), 0);
        printf("P %2d:", P);
        for (int s = 0; s < 6; ++s) { auto a = dec(A, P + s, 1), c = dec(C, P + s, 1); double d = 0; for (int i = 0; i < nv; ++i) d = std::max(d, (double) std::fabs(a[i] - c[i])); printf(" %.1e", d); }
        printf("\n"); llama_free(A); llama_free(C);
    }
}
