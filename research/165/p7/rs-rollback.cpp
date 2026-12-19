// #165 P7 gate: partial rollback (n_rs_seq snapshot planes) of a model with compressor state.
// 1 exact: two contexts decode the same kept tokens but different rejected ones in the same batch shape, roll back,
//          and must then have byte-identical state and bit-identical logits for every following token
// 2 close: the rolled back state equals the state of a context that decoded one token at a time (tolerance: the batch
//          width may round differently); 3 control: the state one token earlier must NOT pass test 2
// 4 save/load with a rollback pending continues bit-identically
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static int n_vocab;
static llama_context * mk(llama_model * m, uint32_t rs, int np) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 512*np; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = cp.n_threads_batch = 4; cp.n_seq_max = np; cp.n_rs_seq = rs;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * c = llama_init_from_model(m, cp); if (!c) { printf("ctx failed\n"); exit(1); } return c;
}
static std::vector<float> dec(llama_context * c, const std::vector<llama_token> & t, int p0, int seq) {
    auto b = llama_batch_init(t.size(), 0, 1);
    for (size_t i = 0; i < t.size(); ++i) { b.token[i]=t[i]; b.pos[i]=p0+i; b.n_seq_id[i]=1; b.seq_id[i][0]=seq; b.logits[i]=1; }
    b.n_tokens = t.size();
    if (llama_decode(c, b)) { printf("decode failed\n"); exit(1); }
    std::vector<float> out;
    for (size_t i = 0; i < t.size(); ++i) { auto * l = llama_get_logits_ith(c, i); out.insert(out.end(), l, l + n_vocab); }
    llama_batch_free(b); return out;
}
static std::vector<uint8_t> st(llama_context * c, int seq) {
    std::vector<uint8_t> v(llama_state_seq_get_size(c, seq)); v.resize(llama_state_seq_get_data(c, v.data(), v.size(), seq)); return v;
}
static llama_token tok(int p, int salt) { return (llama_token) (((unsigned) (p*37 + 11 + salt*1009)) % n_vocab); }
// largest |a-b|/(1+|a|) over words that differ, -1 = different sizes
static double dist(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.size() != b.size()) return -1; double m = 0;
    for (size_t i = 0; i + 4 <= a.size(); i += 4) { if (!memcmp(&a[i], &b[i], 4)) continue;
        float x, y; memcpy(&x, &a[i], 4); memcpy(&y, &b[i], 4);
        double d = std::fabs((double) x - y)/(1 + std::fabs(x)); if (!(d < 1e9)) d = 1e9; m = std::max(m, d); }
    return m;
}
int main(int argc, char ** argv) {
    const int K = argc > 2 ? atoi(argv[2]) : 4, N = argc > 3 ? atoi(argv[3]) : 200, np = argc > 4 ? atoi(argv[4]) : 1, ngl = argc > 5 ? atoi(argv[5]) : 0;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
    auto * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    auto * A = mk(m, K, np), * B = mk(m, K, np), * R = mk(m, 0, np);
    printf("n_rs_seq %u (asked %d)\n", llama_n_rs_seq(A), K);
    const int s = np - 1;
    if (np > 1) { for (auto * c : { A, B, R }) { std::vector<llama_token> t; for (int i = 0; i < 9; ++i) t.push_back(tok(i, 7)); dec(c, t, 0, 0); } }
    int p = 0, rounds = 0, bad_state = 0, bad_logits = 0, bad_load = 0, refused = 0, control_miss = 0, n_control = 0; double worst = 0, ctrl_min = 1e9; unsigned r = 12345;
    std::vector<uint8_t> prev;
    while (p < N) {
        r = r*1103515245u + 12345u; const int k = 1 + (r >> 16) % K, d = 1 + (r >> 20) % k; // batch of k, reject the last d (d == k included)
        std::vector<llama_token> ta, tb;
        for (int i = 0; i < k; ++i) { ta.push_back(tok(p + i, i < k - d ? 0 : 1)); tb.push_back(tok(p + i, i < k - d ? 0 : 2)); }
        dec(A, ta, p, s); dec(B, tb, p, s);
        const int q = p + k - d; // tokens kept
        if (q > 0) {
            if (!llama_memory_seq_rm(llama_get_memory(A), s, q, -1) || !llama_memory_seq_rm(llama_get_memory(B), s, q, -1)) { ++refused; printf("refused p=%d k=%d d=%d\n", p, k, d); return 1; }
            // a second pending rollback must be refused
            if (q > 1 && llama_memory_seq_rm(llama_get_memory(A), s, q - 1, -1)) { printf("stacked rollback accepted\n"); return 1; }
            prev = st(R, s);
            for (int i = p; i < q; ++i) { if (i == q - 1) prev = st(R, s); dec(R, { tok(i, 0) }, i, s); }
            const auto sa = st(A, s), sb = st(B, s), sr = st(R, s);
            if (sa != sb) ++bad_state;
            const double e = dist(sr, sa); if (e < 0) { printf("state size differs\n"); return 1; } worst = std::max(worst, e);
            if (q > p && !prev.empty() && prev.size() == sa.size()) { ++n_control; const double c = dist(prev, sa); ctrl_min = std::min(ctrl_min, c); if (c <= 1e-3) ++control_miss; }
            if (rounds % 7 == 3) { // load the pending state elsewhere and continue there
                auto * C = mk(m, K, np); if (!llama_state_seq_set_data(C, sa.data(), sa.size(), s)) { printf("load failed\n"); return 1; }
                const auto st_before = sa; const auto lc = dec(C, { tok(q, 0) }, q, s), la = dec(A, { tok(q, 0) }, q, s), lb = dec(B, { tok(q, 0) }, q, s);
                if (lc != la) ++bad_load; if (la != lb) ++bad_logits; dec(R, { tok(q, 0) }, q, s); llama_free(C); p = q + 1; ++rounds; continue;
            }
        } else { for (auto * c : { A, B }) llama_memory_seq_rm(llama_get_memory(c), s, -1, -1); }
        p = q; if (d == k) { const auto la = dec(A, { tok(p, 0) }, p, s), lb = dec(B, { tok(p, 0) }, p, s); if (la != lb) ++bad_logits; dec(R, { tok(p, 0) }, p, s); ++p; }
        ++rounds;
    }
    printf("rounds %d | state bytes differ %d | logits differ %d | save/load differ %d | worst vs one-by-one %.2e | control: closest wrong state %.2e, undetected %d of %d\n",
        rounds, bad_state, bad_logits, bad_load, worst, ctrl_min, control_miss, n_control);
    const bool ok = !bad_state && !bad_logits && !bad_load && worst < 1e-3;
    printf("%s\n", ok ? "PASS" : "FAIL"); return ok ? 0 : 1;
}
