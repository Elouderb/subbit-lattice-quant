"""Builds ~/subbit_quant/lib/libllama.so.1 with THREE zero-extra-disk research hooks:
  1. SUBBIT_OVERRIDE_SOCK: Unix-socket in-RAM tensor override at the end of every load_all_data(ctx).
  2. SUBBIT_HESSIAN_OUT:   v2 collector (H_in[40,2048], H_dn[40,256,512], H_probe[2,32,2048]).
  3. SUBBIT_HESSIAN_V3_OUT: v3 collector capturing:
       - Top-48 per-expert full 2048x2048 H_in_top[40, 48] (exact fp32 diag + fp16 corr UT = 8.07 GB)
       - Full off-diagonal core Hessians H_attn_in[40, 2048], H_out_in[40, 4096], H_shdn_in[40, 512]
         (exact fp32 diag + fp16 corr UT = 0.85 GB)

Does NOT modify a single byte inside ~/llama.cpp-qwen4!
"""

import subprocess
from pathlib import Path

SRC_LOADER = Path("/home/ethos/llama.cpp-qwen4/src/llama-model-loader.cpp")
SRC_CONTEXT = Path("/home/ethos/llama.cpp-qwen4/src/llama-context.cpp")
BUILD_DIR = Path("/home/ethos/llama.cpp-qwen4/build-avx2")
OUT_LIB_DIR = Path("/home/ethos/subbit_quant/lib")
OUT_LIB_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Patch llama-model-loader.cpp (SUBBIT_OVERRIDE_SOCK)
# ---------------------------------------------------------------------------
LOADER_HEADERS = """
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
"""

LOADER_HELPER = """
static bool subbit_read_all(int fd, void * dst, size_t n) {
    uint8_t * p = reinterpret_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += (size_t) r;
    }
    return true;
}

static bool subbit_write_all(int fd, const void * src, size_t n) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, p + sent, n - sent);
        if (w <= 0) return false;
        sent += (size_t) w;
    }
    return true;
}

static void subbit_apply_socket_overrides(struct ggml_context * ctx) {
    const char * sock_path = std::getenv("SUBBIT_OVERRIDE_SOCK");
    if (!sock_path || !sock_path[0]) {
        return;
    }
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error("subbit: failed to create AF_UNIX socket");
    }
    struct sockaddr_un addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    if (::connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        throw std::runtime_error(std::string("subbit: failed to connect to ") + sock_path);
    }

    std::vector<uint8_t> buf;
    size_t n_over = 0;
    size_t bytes_over = 0;
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != nullptr; cur = ggml_get_next_tensor(ctx, cur)) {
        if (cur->data == nullptr) continue;
        const size_t nbytes = ggml_nbytes(cur);
        if (nbytes == 0) continue;
        const char * name = ggml_get_name(cur);
        uint32_t name_len = (uint32_t) std::strlen(name);
        uint32_t gtype = (uint32_t) cur->type;
        uint64_t nb64 = (uint64_t) nbytes;
        int64_t ne[4] = { cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3] };
        if (!subbit_write_all(fd, &name_len, 4) ||
            !subbit_write_all(fd, name, name_len) ||
            !subbit_write_all(fd, &gtype, 4) ||
            !subbit_write_all(fd, &nb64, 8) ||
            !subbit_write_all(fd, ne, sizeof(ne))) {
            ::close(fd);
            throw std::runtime_error("subbit: socket write failed");
        }
        uint8_t flag = 0;
        if (!subbit_read_all(fd, &flag, 1)) {
            ::close(fd);
            throw std::runtime_error("subbit: socket read flag failed");
        }
        if (flag == 1) {
            if (buf.size() < nbytes) buf.resize(nbytes);
            if (!subbit_read_all(fd, buf.data(), nbytes)) {
                ::close(fd);
                throw std::runtime_error(std::string("subbit: socket read payload failed for ") + name);
            }
            ggml_backend_tensor_set(cur, buf.data(), 0, nbytes);
            n_over++;
            bytes_over += nbytes;
        }
    }
    uint32_t zero = 0;
    subbit_write_all(fd, &zero, 4);
    ::close(fd);
    fprintf(stderr, "[subbit] Applied %zu in-RAM tensor overrides (%.2f GiB) via %s\\n",
            n_over, bytes_over / (1024.0 * 1024.0 * 1024.0), sock_path);
}
"""

src_l = SRC_LOADER.read_text(encoding="utf-8")
assert "bool llama_model_loader::load_all_data(" in src_l
src_l = LOADER_HEADERS + "\n" + src_l
src_l = src_l.replace(
    "bool llama_model_loader::load_all_data(",
    LOADER_HELPER + "\nbool llama_model_loader::load_all_data(",
    1,
)
anchor_l = "    // check if this is the last call and do final cleanup"
assert anchor_l in src_l, "Loader anchor not found!"
src_l = src_l.replace(anchor_l, "    subbit_apply_socket_overrides(ctx);\n\n" + anchor_l, 1)

tmp_loader_cpp = Path("/tmp/llama-model-loader-subbit.cpp")
tmp_loader_obj = Path("/tmp/llama-model-loader-subbit.o")
tmp_loader_cpp.write_text(src_l, encoding="utf-8")

# ---------------------------------------------------------------------------
# 2. Patch llama-context.cpp (SUBBIT_HESSIAN_V3_OUT)
# ---------------------------------------------------------------------------
CTX_HEADERS = """
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <mutex>
#include <vector>
#include <string>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif
"""

CTX_HELPER = """
namespace {
struct SubbitHessianV3Collector {
    static constexpr int L = 40;
    static constexpr int E = 256;
    static constexpr int K = 48;          // Top-48 hottest experts per layer
    static constexpr int D = 2048;        // Expert input & attn_in dim
    static constexpr int D4 = 4096;       // ssm_out & attn_output input dim
    static constexpr int H = 512;         // ffn_down_shexp input dim
    static constexpr size_t D_UT  = (size_t) D  * (D  + 1) / 2;   // 2,098,176
    static constexpr size_t D4_UT = (size_t) D4 * (D4 + 1) / 2;   // 8,390,656
    static constexpr size_t H_UT  = (size_t) H  * (H  + 1) / 2;   // 131,328

    std::string out_path;
    bool initialized = false;
    bool saved = false;
    std::mutex mtx;

    int32_t top_ids[L][K];
    int32_t rank_map[L][E];               // -1 if not in top-K, else 0..K-1

    std::vector<int64_t> cnt_top;         // [L * K]
    std::vector<float>   H_top;           // [L * K * D_UT]  (16.1 GB RAM)

    std::vector<int64_t> cnt_attn;        // [L]
    std::vector<float>   H_attn;          // [L * D_UT]      (0.34 GB RAM)

    std::vector<int64_t> cnt_out;         // [L]
    std::vector<float>   H_out;           // [L * D4_UT]     (1.34 GB RAM)

    std::vector<int64_t> cnt_shdn;        // [L]
    std::vector<float>   H_shdn;          // [L * H_UT]      (0.02 GB RAM)

    std::vector<uint8_t> src1_buf;
    std::vector<uint8_t> ids_buf;
    std::vector<float>   x_contig;
    double accum_sec = 0.0;
    int64_t dbg_n = 0;

    static inline size_t ut_row_offset(int dim, int i) {
        return ((size_t) i * (2 * (size_t) dim - (size_t) i + 1)) / 2;
    }

    void init_if_needed(const char * path) {
        if (initialized) return;
        out_path = path;
        const char * t48 = std::getenv("SUBBIT_TOP48_FILE");
        if (!t48 || !t48[0]) t48 = "/home/ethos/subbit_quant/results/top48_experts.bin";
        FILE * fp = std::fopen(t48, "rb");
        if (!fp) {
            fprintf(stderr, "[subbit-v3] ERROR: cannot open top48 file %s\\n", t48);
            std::abort();
        }
        size_t rd = std::fread(top_ids, sizeof(int32_t), L * K, fp);
        std::fclose(fp);
        if (rd != (size_t) L * K) {
            fprintf(stderr, "[subbit-v3] ERROR: short read on %s\\n", t48);
            std::abort();
        }
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) rank_map[l][e] = -1;
            for (int k = 0; k < K; ++k) {
                int32_t eid = top_ids[l][k];
                if (eid >= 0 && eid < E) rank_map[l][eid] = k;
            }
        }
        fprintf(stderr, "[subbit-v3] Allocating Top-48 H_in + Full H_core buffers (17.8 GB RAM) -> %s\\n", path);
        cnt_top.assign((size_t) L * K, 0);
        H_top.assign((size_t) L * K * D_UT, 0.0f);
        cnt_attn.assign(L, 0);
        H_attn.assign((size_t) L * D_UT, 0.0f);
        cnt_out.assign(L, 0);
        H_out.assign((size_t) L * D4_UT, 0.0f);
        cnt_shdn.assign(L, 0);
        H_shdn.assign((size_t) L * H_UT, 0.0f);
        initialized = true;
    }

    // kind: 1=gate_exps (MUL_MAT_ID), 2=attn_in (MUL_MAT 2048), 3=out_in (MUL_MAT 4096), 4=shdn (MUL_MAT 512)
    static int parse_node(const struct ggml_tensor * t, int & layer_out) {
        if (t->op != GGML_OP_MUL_MAT_ID && t->op != GGML_OP_MUL_MAT) return 0;
        const struct ggml_tensor * src0 = t->src[0];
        if (!src0 || !src0->name[0]) return 0;
        const char * p = std::strrchr(src0->name, '#');
        const char * name = (p != nullptr) ? (p + 1) : src0->name;
        if (std::strncmp(name, "blk.", 4) != 0) return 0;
        char * endp = nullptr;
        long lv = std::strtol(name + 4, &endp, 10);
        if (endp == name + 4 || *endp != '.' || lv < 0 || lv >= L) return 0;
        const char * rest = endp + 1;
        layer_out = (int) lv;

        if (t->op == GGML_OP_MUL_MAT_ID) {
            if (std::strcmp(rest, "ffn_gate_exps.weight") == 0 ||
                std::strcmp(rest, "ffn_gate_up_exps.weight") == 0) return 1;
            return 0;
        }
        // GGML_OP_MUL_MAT for non-expert core tensors:
        if (std::strcmp(rest, "attn_qkv_gate.weight") == 0 ||
            std::strcmp(rest, "attn_q.weight") == 0) return 2;
        if (std::strcmp(rest, "ssm_out.weight") == 0 ||
            std::strcmp(rest, "attn_output.weight") == 0) return 3;
        if (std::strcmp(rest, "ffn_down_shexp.weight") == 0) return 4;
        return 0;
    }

    static void accum_ut_parallel(const float * X, int64_t n_rows, int dim, float * H_ut) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < dim; ++i) {
            float * dst = H_ut + ut_row_offset(dim, i);
            const int len = dim - i;
            for (int64_t r = 0; r < n_rows; ++r) {
                const float * xr = X + (size_t) r * dim;
                const float xi = xr[i];
                const float * xj = xr + i;
                for (int d = 0; d < len; ++d) {
                    dst[d] += xi * xj[d];
                }
            }
        }
    }

    bool on_eval(struct ggml_tensor * t, bool ask) {
        int l = -1;
        int kind = parse_node(t, l);
        if (kind == 0) return false;
        const struct ggml_tensor * src1 = t->src[1];
        if (!src1 || src1->type != GGML_TYPE_F32) return false;
        const int64_t n_tok = (kind == 1) ? src1->ne[2] : (src1->ne[1] * src1->ne[2]);
        if (n_tok < 16) return false;
        if (ask) return true;

        std::lock_guard<std::mutex> lk(mtx);
        auto t0 = std::chrono::steady_clock::now();

        const bool is_host = ggml_backend_buffer_is_host(src1->buffer);
        const char * data = nullptr;
        if (is_host) {
            data = (const char *) src1->data;
        } else {
            const size_t nb = ggml_nbytes(src1);
            if (src1_buf.size() < nb) src1_buf.resize(nb);
            ggml_backend_tensor_get(src1, src1_buf.data(), 0, nb);
            data = (const char *) src1_buf.data();
        }

        const int64_t ne0 = src1->ne[0];
        if (dbg_n < 8) {
            dbg_n++;
            fprintf(stderr, "[subbit-v3] dbg #%lld kind=%d L=%d %s | src1=[%lld,%lld,%lld]\\n",
                    (long long) dbg_n, kind, l, t->src[0]->name,
                    (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2]);
        }

        if (kind == 1 && ne0 == D) {
            const int64_t n_tokens = src1->ne[2];
            x_contig.resize((size_t) n_tokens * D);
            for (int64_t row = 0; row < n_tokens; ++row) {
                std::memcpy(x_contig.data() + row * D, data + row * src1->nb[2], (size_t) D * sizeof(float));
            }
            const ggml_tensor * ids = t->src[2];
            const int64_t n_ids = ids->ne[0];
            const size_t id_nb = ggml_nbytes(ids);
            if (ids_buf.size() < id_nb) ids_buf.resize(id_nb);
            ggml_backend_tensor_get(ids, ids_buf.data(), 0, id_nb);

            std::vector<int64_t> buckets[K];
            for (int64_t idx = 0; idx < n_ids; ++idx) {
                for (int64_t row = 0; row < n_tokens; ++row) {
                    const int32_t ex = *(const int32_t *) (ids_buf.data() + row * ids->nb[1] + idx * ids->nb[0]);
                    if (ex >= 0 && ex < E) {
                        const int32_t rk = rank_map[l][ex];
                        if (rk >= 0) buckets[rk].push_back(row);
                    }
                }
            }
            const float * X = x_contig.data();
            #pragma omp parallel for schedule(dynamic, 1)
            for (int k = 0; k < K; ++k) {
                const auto & bk = buckets[k];
                if (bk.empty()) continue;
                float * dst_base = H_top.data() + ((size_t) l * K + k) * D_UT;
                for (int64_t row : bk) {
                    const float * xk = X + (size_t) row * D;
                    for (int i = 0; i < D; ++i) {
                        const float xi = xk[i];
                        const float * xj = xk + i;
                        float * dst = dst_base + ut_row_offset(D, i);
                        const int len = D - i;
                        for (int d = 0; d < len; ++d) {
                            dst[d] += xi * xj[d];
                        }
                    }
                }
                cnt_top[(size_t) l * K + k] += (int64_t) bk.size();
            }
            if (l == L - 1) {
                auto t1 = std::chrono::steady_clock::now();
                accum_sec += std::chrono::duration<double>(t1 - t0).count();
                fprintf(stderr, "[subbit-v3] Pass done: L0_attn=%lld L0_top0=%lld accum=%.1fs\\n",
                        (long long) cnt_attn[0], (long long) cnt_top[0], accum_sec);
                return true;
            }
        } else if ((kind == 2 && ne0 == D) || (kind == 3 && ne0 == D4) || (kind == 4 && ne0 == H)) {
            const int64_t n1 = src1->ne[1];
            const int64_t n2 = src1->ne[2];
            const int64_t n_rows = n1 * n2;
            const int dim = (int) ne0;
            x_contig.resize((size_t) n_rows * dim);
            int64_t r = 0;
            for (int64_t i2 = 0; i2 < n2; ++i2) {
                for (int64_t i1 = 0; i1 < n1; ++i1) {
                    const float * x = (const float *) (data + i2 * src1->nb[2] + i1 * src1->nb[1]);
                    std::memcpy(x_contig.data() + r * dim, x, (size_t) dim * sizeof(float));
                    ++r;
                }
            }
            if (kind == 2) {
                accum_ut_parallel(x_contig.data(), n_rows, D, H_attn.data() + (size_t) l * D_UT);
                cnt_attn[l] += n_rows;
            } else if (kind == 3) {
                accum_ut_parallel(x_contig.data(), n_rows, D4, H_out.data() + (size_t) l * D4_UT);
                cnt_out[l] += n_rows;
            } else {
                accum_ut_parallel(x_contig.data(), n_rows, H, H_shdn.data() + (size_t) l * H_UT);
                cnt_shdn[l] += n_rows;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        accum_sec += std::chrono::duration<double>(t1 - t0).count();
        return true;
    }

    static void write_diag_and_fp16_corr(FILE * fp, const float * H_ut, int dim, int64_t cnt) {
        const size_t ut_len = (size_t) dim * (dim + 1) / 2;
        std::vector<float> diag(dim, 0.0f);
        std::vector<float> inv_sqrt(dim, 0.0f);
        const float inv_c = (cnt > 0) ? (1.0f / (float) cnt) : 0.0f;
        for (int i = 0; i < dim; ++i) {
            float d = H_ut[ut_row_offset(dim, i)] * inv_c;
            if (d < 0.0f) d = 0.0f;
            diag[i] = d;
            inv_sqrt[i] = (d > 1e-20f) ? (1.0f / std::sqrt(d)) : 0.0f;
        }
        std::fwrite(diag.data(), sizeof(float), dim, fp);

        std::vector<ggml_fp16_t> corr_h(ut_len);
        #pragma omp parallel for schedule(dynamic, 32)
        for (int i = 0; i < dim; ++i) {
            const size_t off = ut_row_offset(dim, i);
            const float * src = H_ut + off;
            ggml_fp16_t * dst = corr_h.data() + off;
            const float si = inv_sqrt[i] * inv_c;
            const int len = dim - i;
            for (int d = 0; d < len; ++d) {
                float c = src[d] * si * inv_sqrt[i + d];
                if (c > 1.0f) c = 1.0f;
                if (c < -1.0f) c = -1.0f;
                dst[d] = ggml_fp32_to_fp16(c);
            }
        }
        std::fwrite(corr_h.data(), sizeof(ggml_fp16_t), ut_len, fp);
    }

    void save_if_needed() {
        std::lock_guard<std::mutex> lk(mtx);
        if (!initialized || saved || cnt_attn[0] < 100) return;
        saved = true;
        FILE * fp = std::fopen(out_path.c_str(), "wb");
        if (!fp) {
            fprintf(stderr, "[subbit-v3] ERROR: cannot open %s for writing\\n", out_path.c_str());
            return;
        }
        const char magic[4] = {'S', 'B', 'H', '3'};
        uint32_t hdr[6] = { (uint32_t) L, (uint32_t) E, (uint32_t) K, (uint32_t) D, (uint32_t) D4, (uint32_t) H };
        std::fwrite(magic, 1, 4, fp);
        std::fwrite(hdr, sizeof(uint32_t), 6, fp);
        std::fwrite(top_ids, sizeof(int32_t), (size_t) L * K, fp);
        std::fwrite(cnt_top.data(), sizeof(int64_t), (size_t) L * K, fp);
        std::fwrite(cnt_attn.data(), sizeof(int64_t), L, fp);
        std::fwrite(cnt_out.data(), sizeof(int64_t), L, fp);
        std::fwrite(cnt_shdn.data(), sizeof(int64_t), L, fp);

        for (int l = 0; l < L; ++l) {
            for (int k = 0; k < K; ++k) {
                write_diag_and_fp16_corr(fp, H_top.data() + ((size_t) l * K + k) * D_UT, D, cnt_top[(size_t) l * K + k]);
            }
        }
        for (int l = 0; l < L; ++l) {
            write_diag_and_fp16_corr(fp, H_attn.data() + (size_t) l * D_UT, D, cnt_attn[l]);
        }
        for (int l = 0; l < L; ++l) {
            write_diag_and_fp16_corr(fp, H_out.data() + (size_t) l * D4_UT, D4, cnt_out[l]);
        }
        for (int l = 0; l < L; ++l) {
            write_diag_and_fp16_corr(fp, H_shdn.data() + (size_t) l * H_UT, H, cnt_shdn[l]);
        }
        std::fclose(fp);

        int64_t min_t = cnt_top[0], max_t = cnt_top[0], sum_t = 0;
        for (auto c : cnt_top) {
            if (c < min_t) min_t = c;
            if (c > max_t) max_t = c;
            sum_t += c;
        }
        fprintf(stderr,
                "[subbit-v3] SAVED %s | L0_attn=%lld L0_out=%lld L0_shdn=%lld | top48_cnt min/mean/max=%lld/%.1f/%lld | accum=%.1fs\\n",
                out_path.c_str(), (long long) cnt_attn[0], (long long) cnt_out[0], (long long) cnt_shdn[0],
                (long long) min_t, (double) sum_t / (L * K), (long long) max_t, accum_sec);
    }
};

static SubbitHessianV3Collector g_subbit_v3;

static bool subbit_v3_cb_eval(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    return g_subbit_v3.on_eval(t, ask);
}

// ---------------------------------------------------------------------------
// Hook 4: SUBBIT_DUMP_XFFN_OUT — Capture exact teacher X_ffn[40, N, 2048] FP16
//         + 512-token Y_ffn_ref[40, 512, 2048] FP16 for bit-exact parity check!
// ---------------------------------------------------------------------------
struct SubbitXffnDumper {
    static constexpr int L = 40;
    static constexpr int D = 2048;
    static constexpr int N_REF = 512;

    std::string out_path;
    int64_t n_max = 16384;
    bool initialized = false;
    bool saved = false;
    std::mutex mtx;

    std::vector<int64_t> cnt_x;          // [L]
    std::vector<int64_t> cnt_y;          // [L]
    std::vector<ggml_fp16_t> X_buf;      // [L * n_max * D]
    std::vector<ggml_fp16_t> Y_ref;      // [L * N_REF * D]
    std::vector<uint8_t> tmp_buf;

    void init_if_needed(const char * path) {
        if (initialized) return;
        out_path = path;
        if (const char * nm = std::getenv("SUBBIT_DUMP_XFFN_MAX"); nm && nm[0]) {
            n_max = std::max<int64_t>(512, std::atoll(nm));
        }
        fprintf(stderr, "[subbit-xffn] Allocating X_ffn[%d,%lld,%d] (%.2f GiB) + Y_ref[%d,%d,%d] -> %s\\n",
                L, (long long) n_max, D, (double) L * n_max * D * 2.0 / (1024.0 * 1024.0 * 1024.0),
                L, N_REF, D, path);
        cnt_x.assign(L, 0);
        cnt_y.assign(L, 0);
        X_buf.assign((size_t) L * (size_t) n_max * D, (ggml_fp16_t) 0);
        Y_ref.assign((size_t) L * N_REF * D, (ggml_fp16_t) 0);
        initialized = true;
    }

    // kind: 1 = ffn_gate_inp input (X_ffn), 2 = ffn_out-{l} output (Y_ffn_ref)
    static int parse_node(const struct ggml_tensor * t, int & layer_out) {
        if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[0]->name[0]) {
            const char * p = std::strrchr(t->src[0]->name, '#');
            const char * name = (p != nullptr) ? (p + 1) : t->src[0]->name;
            if (std::strncmp(name, "blk.", 4) == 0) {
                char * endp = nullptr;
                long lv = std::strtol(name + 4, &endp, 10);
                if (endp != name + 4 && *endp == '.' && lv >= 0 && lv < L) {
                    if (std::strcmp(endp + 1, "ffn_gate_inp.weight") == 0) {
                        layer_out = (int) lv;
                        return 1;
                    }
                }
            }
        }
        if (t->name[0]) {
            const char * p = std::strrchr(t->name, '#');
            const char * name = (p != nullptr) ? (p + 1) : t->name;
            if (std::strncmp(name, "ffn_out-", 8) == 0) {
                char * endp = nullptr;
                long lv = std::strtol(name + 8, &endp, 10);
                if (endp != name + 8 && *endp == '\\0' && lv >= 0 && lv < L) {
                    layer_out = (int) lv;
                    return 2;
                }
            }
        }
        return 0;
    }

    bool on_eval(struct ggml_tensor * t, bool ask) {
        int l = -1;
        int kind = parse_node(t, l);
        if (kind == 0) return false;
        const struct ggml_tensor * src = (kind == 1) ? t->src[1] : t;
        if (!src || src->type != GGML_TYPE_F32 || src->ne[0] != D) return false;
        const int64_t n_tok = src->ne[1] * src->ne[2];
        if (n_tok < 16) return false;
        if (kind == 1 && cnt_x[l] >= n_max) return false;
        if (kind == 2 && cnt_y[l] >= N_REF) return false;
        if (ask) return true;

        std::lock_guard<std::mutex> lk(mtx);
        const bool is_host = ggml_backend_buffer_is_host(src->buffer);
        const char * data = nullptr;
        if (is_host) {
            data = (const char *) src->data;
        } else {
            const size_t nb = ggml_nbytes(src);
            if (tmp_buf.size() < nb) tmp_buf.resize(nb);
            ggml_backend_tensor_get(src, tmp_buf.data(), 0, nb);
            data = (const char *) tmp_buf.data();
        }

        const int64_t n1 = src->ne[1];
        const int64_t n2 = src->ne[2];
        int64_t cap = (kind == 1) ? (n_max - cnt_x[l]) : (N_REF - cnt_y[l]);
        int64_t take = std::min<int64_t>(n_tok, cap);
        ggml_fp16_t * dst_base = (kind == 1)
            ? (X_buf.data() + ((size_t) l * (size_t) n_max + (size_t) cnt_x[l]) * D)
            : (Y_ref.data() + ((size_t) l * N_REF + (size_t) cnt_y[l]) * D);

        int64_t written = 0;
        for (int64_t i2 = 0; i2 < n2 && written < take; ++i2) {
            for (int64_t i1 = 0; i1 < n1 && written < take; ++i1) {
                const float * row = (const float *) (data + i2 * src->nb[2] + i1 * src->nb[1]);
                ggml_fp16_t * dst = dst_base + (size_t) written * D;
                for (int d = 0; d < D; ++d) {
                    dst[d] = ggml_fp32_to_fp16(row[d]);
                }
                ++written;
            }
        }
        if (kind == 1) {
            cnt_x[l] += written;
            if (l == L - 1 && (cnt_x[l] % 2048 == 0 || cnt_x[l] >= n_max)) {
                fprintf(stderr, "[subbit-xffn] Captured %lld / %lld tokens (Y_ref L39=%lld)\\n",
                        (long long) cnt_x[l], (long long) n_max, (long long) cnt_y[l]);
            }
        } else {
            cnt_y[l] += written;
        }
        return true;
    }

    void save_if_needed() {
        std::lock_guard<std::mutex> lk(mtx);
        if (!initialized || saved || cnt_x[0] < 16) return;
        saved = true;
        FILE * fp = std::fopen(out_path.c_str(), "wb");
        if (!fp) {
            fprintf(stderr, "[subbit-xffn] ERROR: cannot open %s\\n", out_path.c_str());
            return;
        }
        int64_t n_act = cnt_x[0];
        for (int l = 1; l < L; ++l) n_act = std::min(n_act, cnt_x[l]);
        int64_t n_y = cnt_y[0];
        for (int l = 1; l < L; ++l) n_y = std::min(n_y, cnt_y[l]);

        const char magic[4] = {'S', 'B', 'X', '1'};
        uint32_t hdr[4] = { (uint32_t) L, (uint32_t) n_act, (uint32_t) D, (uint32_t) n_y };
        std::fwrite(magic, 1, 4, fp);
        std::fwrite(hdr, sizeof(uint32_t), 4, fp);
        for (int l = 0; l < L; ++l) {
            std::fwrite(X_buf.data() + (size_t) l * (size_t) n_max * D, sizeof(ggml_fp16_t), (size_t) n_act * D, fp);
        }
        for (int l = 0; l < L; ++l) {
            if (n_y > 0) {
                std::fwrite(Y_ref.data() + (size_t) l * N_REF * D, sizeof(ggml_fp16_t), (size_t) n_y * D, fp);
            }
        }
        std::fclose(fp);
        fprintf(stderr, "[subbit-xffn] SAVED %s (L=%d, N_x=%lld, N_y_ref=%lld, D=%d)\\n",
                out_path.c_str(), L, (long long) n_act, (long long) n_y, D);
    }
};

static SubbitXffnDumper g_subbit_xffn;

static bool subbit_xffn_cb_eval(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    return g_subbit_xffn.on_eval(t, ask);
}
} // anonymous namespace
"""

src_c = SRC_CONTEXT.read_text(encoding="utf-8")
src_c = CTX_HEADERS + "\n" + src_c

anchor_c1 = """    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;"""
assert anchor_c1 in src_c, "Context cb_eval anchor not found!"
src_c = src_c.replace(
    anchor_c1,
    anchor_c1 + """
    if (cparams.cb_eval == nullptr) {
        if (const char * x_out = std::getenv("SUBBIT_DUMP_XFFN_OUT"); x_out && x_out[0]) {
            g_subbit_xffn.init_if_needed(x_out);
            cparams.cb_eval = subbit_xffn_cb_eval;
            cparams.cb_eval_user_data = &g_subbit_xffn;
        } else if (const char * h_out = std::getenv("SUBBIT_HESSIAN_V3_OUT"); h_out && h_out[0]) {
            g_subbit_v3.init_if_needed(h_out);
            cparams.cb_eval = subbit_v3_cb_eval;
            cparams.cb_eval_user_data = &g_subbit_v3;
        }
    }""",
    1,
)

ctor_anchor = "llama_context::llama_context("
assert ctor_anchor in src_c, "Context ctor anchor not found!"
src_c = src_c.replace(ctor_anchor, CTX_HELPER + "\n" + ctor_anchor, 1)

dtor_anchor = "llama_context::~llama_context() {"
assert dtor_anchor in src_c, "Context dtor anchor not found!"
src_c = src_c.replace(
    dtor_anchor,
    dtor_anchor + "\n    g_subbit_xffn.save_if_needed();\n    g_subbit_v3.save_if_needed();",
    1,
)

tmp_ctx_cpp = Path("/tmp/llama-context-subbit.cpp")
tmp_ctx_obj = Path("/tmp/llama-context-subbit.o")
tmp_ctx_cpp.write_text(src_c, encoding="utf-8")

# ---------------------------------------------------------------------------
# 3. Compile both patched .cpp files and link libllama.so.1.1.1
# ---------------------------------------------------------------------------
common_flags = [
    "/usr/bin/c++",
    "-DGGML_BACKEND_SHARED", "-DGGML_SHARED", "-DGGML_USE_CPU", "-DGGML_USE_CUDA",
    "-DLLAMA_BUILD", "-DLLAMA_SHARED", "-Dllama_EXPORTS",
    "-I/home/ethos/llama.cpp-qwen4/src/.",
    "-I/home/ethos/llama.cpp-qwen4/build-avx2/src",
    "-I/home/ethos/llama.cpp-qwen4/src/../include",
    "-I/home/ethos/llama.cpp-qwen4/ggml/src/../include",
    "-O3", "-march=native", "-DNDEBUG", "-fPIC", "-std=gnu++17", "-fopenmp",
]

print("Compiling patched llama-model-loader.cpp...", flush=True)
subprocess.run(common_flags + ["-c", str(tmp_loader_cpp), "-o", str(tmp_loader_obj)], check=True)

print("Compiling patched llama-context.cpp (v3 Top-48 H_in + Full H_core collector)...", flush=True)
subprocess.run(common_flags + ["-c", str(tmp_ctx_cpp), "-o", str(tmp_ctx_obj)], check=True)

link_txt = (BUILD_DIR / "src/CMakeFiles/llama.dir/link.txt").read_text(encoding="utf-8").strip()
link_cmd = (
    link_txt
    .replace("CMakeFiles/llama.dir/llama-model-loader.cpp.o", str(tmp_loader_obj))
    .replace("CMakeFiles/llama.dir/llama-context.cpp.o", str(tmp_ctx_obj))
    .replace("../bin/libllama.so.1.1.1", str(OUT_LIB_DIR / "libllama.so.1.1.1"))
    + " -fopenmp"
)
print("Linking ~/subbit_quant/lib/libllama.so.1.1.1...", flush=True)
subprocess.run(link_cmd, shell=True, cwd=str(BUILD_DIR / "src"), check=True)

for link_name, target in [("libllama.so.1", "libllama.so.1.1.1"), ("libllama.so", "libllama.so.1")]:
    lp = OUT_LIB_DIR / link_name
    if lp.exists() or lp.is_symlink():
        lp.unlink()
    lp.symlink_to(target)

print("SUCCESS! Built v3 libllama.so:", OUT_LIB_DIR / "libllama.so.1.1.1", flush=True)
