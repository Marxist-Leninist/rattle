// SPDX-License-Identifier: Apache-2.0
#include "weighted_gpu.hpp"
#include <sstream>

static std::vector<uint8_t> read_bin_u8(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    req((bool)f, ("cannot open " + path).c_str());
    f.seekg(0, std::ios::end);
    size_t n = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(n);
    if (n > 0) f.read((char*)buf.data(), (std::streamsize)n);
    return buf;
}

static std::vector<float> read_bin_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    req((bool)f, ("cannot open " + path).c_str());
    f.seekg(0, std::ios::end);
    size_t n = (size_t)f.tellg();
    req(n % 4 == 0, "f32 bin size");
    f.seekg(0, std::ios::beg);
    std::vector<float> buf(n / 4);
    if (n > 0) f.read((char*)buf.data(), (std::streamsize)n);
    return buf;
}

struct DiffStats { double rel_l2 = 0.0; double max_abs = 0.0; };
static DiffStats vec_diff(const Vec& a, const Vec& b) {
    req(a.size() == b.size(), "diff size");
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::abs((double)a[i] - (double)b[i]);
        num += d * d;
        den += (double)b[i] * (double)b[i];
        if (d > mx) mx = d;
    }
    return { std::sqrt(num / std::max(1e-30, den)), mx };
}

struct DomainSpan { std::string name; size_t off; size_t len; };
static std::vector<DomainSpan> read_index(const std::string& path) {
    std::ifstream f(path);
    req((bool)f, ("cannot open index " + path).c_str());
    std::vector<DomainSpan> out;
    DomainSpan sp;
    while (f >> sp.name >> sp.off >> sp.len) out.push_back(sp);
    req(!out.empty(), "empty domain index");
    return out;
}

struct EvalSummary {
    double bpb = 0.0;
    double acc = 0.0;
    std::vector<double> grp_bpb;
    std::vector<double> grp_acc;
    std::vector<uint64_t> grp_cnt;
};

static EvalSummary eval_windows(
    ScaledGPUEngine& eng,
    const std::vector<uint8_t>& x_all,
    const std::vector<float>* mask_all, // nullptr -> tail mask
    int eval_tail,
    const std::vector<uint8_t>& groups,
    int n_groups,
    int evalB = 16
) {
    size_t N = x_all.size() / (T + 1);
    req(x_all.size() == N * (T + 1), "eval_x size");
    req(groups.size() == N, "eval_groups size");
    if (mask_all) req(mask_all->size() == N * T, "eval_mask size");

    std::vector<double> g_nll(n_groups, 0.0), g_acc(n_groups, 0.0), g_w(n_groups, 0.0);
    std::vector<uint64_t> g_cnt(n_groups, 0);
    double tot_nll = 0.0, tot_acc = 0.0, tot_w = 0.0;

    std::vector<float> single_mask(T, 0.f);
    if (!mask_all) {
        for (int t = T - eval_tail; t < T; ++t) single_mask[t] = 1.f;
    }

    // Evaluate grouped per window or in mini-batches by group for clean exact per-group stats
    std::vector<std::vector<size_t>> by_g(n_groups);
    for (size_t i = 0; i < N; ++i) {
        req(groups[i] < n_groups, "group id out of range");
        by_g[groups[i]].push_back(i);
    }

    std::vector<uint8_t> bx((size_t)evalB * (T + 1));
    std::vector<float> bm((size_t)evalB * T);
    for (int g = 0; g < n_groups; ++g) {
        const auto& idxs = by_g[g];
        for (size_t pos = 0; pos < idxs.size(); pos += (size_t)evalB) {
            int curB = (int)std::min((size_t)evalB, idxs.size() - pos);
            for (int j = 0; j < curB; ++j) {
                size_t id = idxs[pos + j];
                std::memcpy(bx.data() + j * (T + 1), x_all.data() + id * (T + 1), T + 1);
                if (mask_all) {
                    std::memcpy(bm.data() + j * T, mask_all->data() + id * T, T * sizeof(float));
                } else {
                    std::memcpy(bm.data() + j * T, single_mask.data(), T * sizeof(float));
                }
            }
            auto sm = eng.forward_backward(bx.data(), bm.data(), curB, false, 0.f, true);
            g_nll[g] += sm.bpb * sm.mask_sum;
            g_acc[g] += sm.acc * sm.mask_sum;
            g_w[g] += sm.mask_sum;
            g_cnt[g] += (uint64_t)curB;
            tot_nll += sm.bpb * sm.mask_sum;
            tot_acc += sm.acc * sm.mask_sum;
            tot_w += sm.mask_sum;
        }
    }
    EvalSummary es;
    es.bpb = tot_nll / std::max(1.0, tot_w);
    es.acc = tot_acc / std::max(1.0, tot_w);
    es.grp_bpb.resize(n_groups);
    es.grp_acc.resize(n_groups);
    es.grp_cnt = g_cnt;
    for (int g = 0; g < n_groups; ++g) {
        es.grp_bpb[g] = g_nll[g] / std::max(1.0, g_w[g]);
        es.grp_acc[g] = g_acc[g] / std::max(1.0, g_w[g]);
    }
    return es;
}

static void print_tap_stats(const Vec& p_now) {
    std::cout << ",\"l0_tap_abs_mean\":[";
    int b0 = layer_base(0) + L_TAP_W;
    for (int k = 0; k < 8; ++k) {
        double s = 0.0;
        for (int c = 0; c < W; ++c) s += std::abs((double)p_now[b0 + k * W + c]);
        if (k) std::cout << ",";
        std::cout << (s / (double)W);
    }
    std::cout << "]";
}

static void save_ckpt(const std::string& path, const Vec& p, const Vec& m, const Vec& v) {
    std::ofstream f(path, std::ios::binary);
    req((bool)f, ("cannot write ckpt " + path).c_str());
    f.write((const char*)p.data(), (std::streamsize)p.size() * 4);
    f.write((const char*)m.data(), (std::streamsize)m.size() * 4);
    f.write((const char*)v.data(), (std::streamsize)v.size() * 4);
    req((bool)f, "ckpt write failed");
}

static void load_ckpt(const std::string& path, Vec& p, Vec& m, Vec& v) {
    std::ifstream f(path, std::ios::binary);
    req((bool)f, ("cannot read ckpt " + path).c_str());
    p.resize(P); m.resize(P); v.resize(P);
    f.read((char*)p.data(), (std::streamsize)P * 4);
    f.read((char*)m.data(), (std::streamsize)P * 4);
    f.read((char*)v.data(), (std::streamsize)P * 4);
    req((bool)f, "ckpt read failed");
}

int main(int argc, char** argv) {
    try {
        req(argc >= 2, "usage: --verify-parity | --lm-run | --recall-run");
        std::string cmd = argv[1];

        if (cmd == "--verify-parity") {
            req(argc >= 4, "usage: --verify-parity <cubin_dir> <sample_u8>");
            std::string cdir = argv[2];
            auto raw = read_bin_u8(argv[3]);
            const int B = 2;
            req(raw.size() >= (size_t)B * (T + 1), "sample_u8 too small");
            ScaledDeviceGuard guard;
            CudaDriver drv;
            Vec p0 = init_weights(6201);
            Vec m0(P, 0.f), v0(P, 0.f), pos = make_pos();
            float lr = 1.5e-3f;
            std::cout << std::setprecision(9);
            std::cout << "{\"cmd\":\"verify-parity\",\"params\":" << P << ",\"B\":" << B << ",\"T\":" << T << ",\"modes\":{";
            const std::vector<std::pair<std::string, int>> parity_modes = {
                {"dyadic", 0}, {"rope_transformer", 31}, {"rope_hybrid_ddad", 20}, {"rope_hybrid_dada", 26}
            };
            for (size_t mi = 0; mi < parity_modes.size(); ++mi) {
                std::string mname = parity_modes[mi].first;
                int mode = parity_modes[mi].second;
                auto cpu = cpu_ref_step(mode, p0, m0, v0, pos, raw.data(), nullptr, B, 1, lr, 1.0f);
                ScaledGPUEngine eng(drv, mode, B, cdir);
                eng.load_state(p0, m0, v0);
                auto gm = eng.forward_backward(raw.data(), nullptr, B, true, 1.0f, true);
                Vec g_dp = eng.read_dp();
                eng.adam_step(1, lr);
                eng.sync();
                guard.check();
                Vec g_p = eng.read_p(), g_m = eng.read_m(), g_v = eng.read_v();

                double bpb_diff = std::abs(gm.bpb - cpu.bpb);
                auto gd = vec_diff(g_dp, cpu.grad);
                auto pd = vec_diff(g_p, cpu.p_next);
                auto md = vec_diff(g_m, cpu.m_next);
                auto vd = vec_diff(g_v, cpu.v_next);

                bool pass = (bpb_diff < 1e-4) && (gd.rel_l2 < 1e-3) && (pd.rel_l2 < 1e-4) && (md.rel_l2 < 1e-3) && (vd.rel_l2 < 2e-3);
                if (mi > 0) std::cout << ",";
                std::cout << "\"" << mname << "\":{"
                          << "\"pass\":" << (pass ? "true" : "false")
                          << ",\"cpu_bpb\":" << cpu.bpb << ",\"gpu_bpb\":" << gm.bpb << ",\"bpb_diff\":" << bpb_diff
                          << ",\"grad_relL2\":" << gd.rel_l2 << ",\"grad_maxAbs\":" << gd.max_abs
                          << ",\"param_relL2\":" << pd.rel_l2 << ",\"param_maxAbs\":" << pd.max_abs
                          << ",\"m_relL2\":" << md.rel_l2 << ",\"v_relL2\":" << vd.rel_l2
                          << ",\"rattle_fwd\":" << eng.rattle_fwd_calls
                          << ",\"rattle_bwd\":" << eng.rattle_bwd_calls
                          << ",\"rattle_tg\":" << eng.rattle_tg_calls << ",\"rattle_adam\":" << eng.rattle_adam_calls
                          << ",\"alloc_bytes\":" << eng.total_alloc << "}";
                req(pass, ("PARITY FAILED for " + mname).c_str());
            }
            std::cout << "},\"peak_vram_mib\":" << guard.peakMiB << ",\"max_temp_c\":" << guard.maxC << "}\n";
            return 0;
        }

        if (cmd == "--lm-run") {
            // --lm-run <mode> <seed> <chunk_steps> <wall_sec> <cubin_dir> <train_bin> <train_idx> <eval_bin> <eval_grp> <eval_corrupt_bin> <eval_tail> <lr> [start_step total_steps load_ckpt save_ckpt]
            req(argc >= 14, "lm-run args");
            std::string mstr = argv[2];
            int mode = parse_mode_mask(mstr);
            req(mode >= 0, "mode must be dyadic, transformer, hybrid_ddad, hybrid_dadd, hybrid_ddda, or hybrid_dada");
            uint64_t seed = std::stoull(argv[3]);
            int chunk_steps = std::stoi(argv[4]);
            double wall_limit = std::stod(argv[5]);
            std::string cdir = argv[6];
            auto train_bin = read_bin_u8(argv[7]);
            auto spans = read_index(argv[8]);
            auto eval_bin = read_bin_u8(argv[9]);
            auto eval_grp = read_bin_u8(argv[10]);
            auto eval_cf = read_bin_u8(argv[11]);
            int eval_tail = std::stoi(argv[12]);
            float max_lr = std::stof(argv[13]);
            int start_step = (argc >= 15) ? std::stoi(argv[14]) : 1;
            int total_steps = (argc >= 16) ? std::stoi(argv[15]) : chunk_steps;
            std::string load_path = (argc >= 17) ? argv[16] : "-";
            std::string save_path = (argc >= 18) ? argv[17] : "-";

            const int B = 16;
            const int n_groups = (int)spans.size();
            ScaledDeviceGuard guard;
            CudaDriver drv;
            ScaledGPUEngine eng(drv, mode, B, cdir);

            Vec p0, m0, v0;
            if (load_path != "-") {
                load_ckpt(load_path, p0, m0, v0);
            } else {
                p0 = init_weights(seed);
                m0.assign(P, 0.f);
                v0.assign(P, 0.f);
            }
            eng.load_state(p0, m0, v0);
            eng.sync();

            double init_bpb = (start_step == 1) ? eval_windows(eng, eval_bin, nullptr, eval_tail, eval_grp, n_groups, B).bpb : -1.0;

            std::vector<uint8_t> batch_buf((size_t)B * (T + 1));
            int steps_done = 0;
            int last_step = start_step - 1;
            double last_train_bpb = 0.0;
            int sched_total = (wall_limit > 0.0) ? std::max(total_steps, 1200) : total_steps;

            eng.sync();
            auto t_start = std::chrono::steady_clock::now();
            for (int k = 0; k < chunk_steps; ++k) {
                int step = start_step + k;
                std::mt19937_64 rng(seed * 104729ull + (uint64_t)step);
                for (int j = 0; j < B; ++j) {
                    const auto& sp = spans[(size_t)((step - 1) * B + j) % spans.size()];
                    req(sp.len > (size_t)(T + 1), "domain span too small");
                    size_t off = sp.off + (size_t)(rng() % (sp.len - (T + 1)));
                    std::memcpy(batch_buf.data() + j * (T + 1), train_bin.data() + off, T + 1);
                }
                float lr = lr_schedule(step, sched_total, max_lr, max_lr * 0.1f, 30);
                bool want_m = (k == chunk_steps - 1);
                auto sm = eng.forward_backward(batch_buf.data(), nullptr, B, true, 1.0f, want_m);
                if (want_m) last_train_bpb = sm.bpb;
                eng.adam_step(step, lr);
                steps_done++;
                last_step = step;
                if (steps_done % 25 == 0) guard.check();
                if (wall_limit > 0.0) {
                    eng.sync();
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    if (el >= wall_limit) break;
                }
            }
            eng.sync();
            double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            guard.check();

            if (save_path != "-") {
                save_ckpt(save_path, eng.read_p(), eng.read_m(), eng.read_v());
            }

            auto final_ev = eval_windows(eng, eval_bin, nullptr, eval_tail, eval_grp, n_groups, B);
            auto cf_ev = eval_windows(eng, eval_cf, nullptr, eval_tail, eval_grp, n_groups, B);

            uint64_t bytes_chunk = (uint64_t)steps_done * (uint64_t)B * (uint64_t)T;
            uint64_t bytes_total = (uint64_t)last_step * (uint64_t)B * (uint64_t)T;
            std::cout << std::setprecision(7);
            std::cout << "{\"cmd\":\"lm-run\",\"mode\":\"" << mstr << "\",\"seed\":" << seed
                      << ",\"params\":" << P << ",\"L\":" << L << ",\"W\":" << W << ",\"T\":" << T
                      << ",\"budget\":\"" << (wall_limit > 0.0 ? "equal_wall" : "equal_token") << "\""
                      << ",\"start_step\":" << start_step << ",\"end_step\":" << last_step
                      << ",\"chunk_steps\":" << steps_done << ",\"bytes_chunk\":" << bytes_chunk
                      << ",\"bytes_trained\":" << bytes_total
                      << ",\"train_sec\":" << train_sec << ",\"bytes_per_sec\":" << (bytes_chunk / std::max(1e-9, train_sec))
                      << ",\"last_train_bpb\":" << last_train_bpb
                      << ",\"init_eval_bpb\":" << init_bpb
                      << ",\"eval_bpb\":" << final_ev.bpb
                      << ",\"eval_acc\":" << final_ev.acc
                      << ",\"corrupt_eval_bpb\":" << cf_ev.bpb
                      << ",\"context_gain_bpb\":" << (cf_ev.bpb - final_ev.bpb)
                      << ",\"per_domain_bpb\":{";
            for (int g = 0; g < n_groups; ++g) {
                if (g) std::cout << ",";
                std::cout << "\"" << spans[g].name << "\":" << final_ev.grp_bpb[g];
            }
            std::cout << "},\"rattle_fwd\":" << eng.rattle_fwd_calls
                      << ",\"rattle_bwd\":" << eng.rattle_bwd_calls
                      << ",\"rattle_tg\":" << eng.rattle_tg_calls << ",\"rattle_adam\":" << eng.rattle_adam_calls
                      << ",\"gpu_launches\":" << eng.gpu_launches
                      << ",\"alloc_bytes\":" << eng.total_alloc
                      << ",\"peak_vram_mib\":" << guard.peakMiB
                      << ",\"max_temp_c\":" << guard.maxC; print_tap_stats(eng.read_p()); std::cout << "}\n";
            return 0;
        }

        if (cmd == "--recall-run") {
            // --recall-run <dyadic|transformer> <seed> <chunk_steps> <cubin_dir> <train_x> <train_m> <eval_x> <eval_m> <eval_g> <n_groups> <lr> [start_step total_steps load_ckpt save_ckpt]
            req(argc >= 13, "recall-run args");
            std::string mstr = argv[2];
            int mode = parse_mode_mask(mstr);
            req(mode >= 0, "mode must be dyadic, transformer, hybrid_ddad, hybrid_dadd, hybrid_ddda, or hybrid_dada");
            uint64_t seed = std::stoull(argv[3]);
            int chunk_steps = std::stoi(argv[4]);
            std::string cdir = argv[5];
            auto tr_x = read_bin_u8(argv[6]);
            auto tr_m = read_bin_f32(argv[7]);
            auto ev_x = read_bin_u8(argv[8]);
            auto ev_m = read_bin_f32(argv[9]);
            auto ev_g = read_bin_u8(argv[10]);
            int n_groups = std::stoi(argv[11]);
            float max_lr = std::stof(argv[12]);
            int start_step = (argc >= 14) ? std::stoi(argv[13]) : 1;
            int total_steps = (argc >= 15) ? std::stoi(argv[14]) : chunk_steps;
            std::string load_path = (argc >= 16) ? argv[15] : "-";
            std::string save_path = (argc >= 17) ? argv[16] : "-";

            const int B = 16;
            size_t Ntr = tr_x.size() / (T + 1);
            req(tr_x.size() == Ntr * (T + 1) && tr_m.size() == Ntr * T, "train recall sizes");

            ScaledDeviceGuard guard;
            CudaDriver drv;
            ScaledGPUEngine eng(drv, mode, B, cdir);
            Vec p0, m0, v0;
            if (load_path != "-") {
                load_ckpt(load_path, p0, m0, v0);
            } else {
                p0 = init_weights(seed);
                m0.assign(P, 0.f);
                v0.assign(P, 0.f);
            }
            eng.load_state(p0, m0, v0);
            eng.sync();

            std::vector<uint8_t> bx((size_t)B * (T + 1));
            std::vector<float> bm((size_t)B * T);
            int last_step = start_step - 1;
            auto t_start = std::chrono::steady_clock::now();
            for (int k = 0; k < chunk_steps; ++k) {
                int step = start_step + k;
                std::mt19937_64 rng(seed * 2654435761ull + (uint64_t)step);
                for (int j = 0; j < B; ++j) {
                    size_t idx = (size_t)(rng() % Ntr);
                    std::memcpy(bx.data() + j * (T + 1), tr_x.data() + idx * (T + 1), T + 1);
                    std::memcpy(bm.data() + j * T, tr_m.data() + idx * T, T * sizeof(float));
                }
                float lr = lr_schedule(step, total_steps, max_lr, max_lr * 0.1f, 30);
                eng.forward_backward(bx.data(), bm.data(), B, true, 1.0f, false);
                eng.adam_step(step, lr);
                last_step = step;
                if ((k + 1) % 25 == 0) guard.check();
            }
            eng.sync();
            double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            guard.check();

            if (save_path != "-") {
                save_ckpt(save_path, eng.read_p(), eng.read_m(), eng.read_v());
            }

            auto ev = eval_windows(eng, ev_x, &ev_m, 0, ev_g, n_groups, B);
            std::cout << std::setprecision(7);
            std::cout << "{\"cmd\":\"recall-run\",\"mode\":\"" << mstr << "\",\"seed\":" << seed
                      << ",\"params\":" << P << ",\"start_step\":" << start_step << ",\"end_step\":" << last_step
                      << ",\"train_sec\":" << train_sec
                      << ",\"eval_bpb\":" << ev.bpb << ",\"eval_acc\":" << ev.acc
                      << ",\"bucket_acc\":[";
            for (int g = 0; g < n_groups; ++g) { if (g) std::cout << ","; std::cout << ev.grp_acc[g]; }
            std::cout << "],\"bucket_bpb\":[";
            for (int g = 0; g < n_groups; ++g) { if (g) std::cout << ","; std::cout << ev.grp_bpb[g]; }
            std::cout << "],\"rattle_fwd\":" << eng.rattle_fwd_calls
                      << ",\"rattle_bwd\":" << eng.rattle_bwd_calls
                      << ",\"rattle_tg\":" << eng.rattle_tg_calls << ",\"rattle_adam\":" << eng.rattle_adam_calls
                      << ",\"peak_vram_mib\":" << guard.peakMiB
                      << ",\"max_temp_c\":" << guard.maxC; print_tap_stats(eng.read_p()); std::cout << "}\n";
            return 0;
        }

        throw std::runtime_error("unknown cmd: " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
