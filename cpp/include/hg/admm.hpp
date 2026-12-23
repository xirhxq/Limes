#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include "hg/math3d.hpp"
#include "hg/socp_qoco.hpp"
#include "hg/stop_curve.hpp"

namespace hg {

enum class AdmmAdaptMode { None, Edge, Global };

struct EdgeWarm {
    Vec3 zi{}, zj{}, ui{}, uj{};
    double rho = 1.0;
};

using WarmKey = std::tuple<int, int, int>;  // (i, j, role)
using WarmMap = std::map<WarmKey, EdgeWarm>;

struct AdmmResult {
    std::vector<Vec3> acc;
    int iters = 0;
    bool hit_cap = false;
    double max_viol = 0.0;       // normalized residual (||row||=1, units: m/s^2)
    double max_viol_m = 0.0;     // physical unnormalized stop-curve deficit (meters)
    double max_ball_excess = 0.0;
    double r_prim = 0.0;
    double r_dual = 0.0;
};

inline AdmmResult solve_distributed_admm(
    const std::vector<Vec3>& a_nom,
    const std::vector<double>& a_max_vec,
    const std::vector<EdgeCons>& edges,
    const std::vector<LocalCons>& local_cons,
    WarmMap* warm_io = nullptr,
    double rho_init = 1.0,
    int max_iter = 200,
    double tol = 1e-4,
    double alpha = 1.0,
    AdmmAdaptMode adapt_mode = AdmmAdaptMode::None,
    double adapt_mu = 10.0,
    double adapt_tau = 2.0
) {
    const int N = static_cast<int>(a_nom.size());
    auto proj_local = [&](int idx, const Vec3& tgt) -> Vec3 {
        if (local_cons[idx].rows.empty()) return clip_ball(tgt, a_max_vec[idx]);
        Vec3 out;
        double v = 0.0;
        solve_local_ball_socp_qoco(tgt, local_cons[idx], a_max_vec[idx], out, v);
        return out;
    };

    AdmmResult res;
    res.acc.resize(N);
    for (int i = 0; i < N; ++i) res.acc[i] = proj_local(i, a_nom[i]);

    // Filter & normalize edges (||gi||^2 + ||gj||^2 = 1), keeping raw scale for meter-unit diagnostics.
    std::vector<EdgeCons> ne;
    std::vector<double> ne_scale;
    ne.reserve(edges.size());
    ne_scale.reserve(edges.size());
    for (const auto& e : edges) {
        double nrm = std::sqrt(norm2(e.gi) + norm2(e.gj));
        if (nrm <= 1e-12) continue;
        ne.push_back({e.i, e.j, e.role, e.gi / nrm, e.gj / nrm, e.rhs / nrm});
        ne_scale.push_back(nrm);
    }
    const int M = static_cast<int>(ne.size());
    if (M == 0) {
        if (warm_io) warm_io->clear();
        return res;
    }

    // Fast path: 0-round check
    double v0 = -1e30;
    for (const auto& e : ne) {
        v0 = std::max(v0, e.rhs - (dot(e.gi, res.acc[e.i]) - dot(e.gj, res.acc[e.j])));
    }
    if (v0 <= 1e-7) {
        if (warm_io) warm_io->clear();
        return res;
    }

    std::vector<double> rho_e(M, rho_init);
    std::vector<int> deg(N, 0);
    std::vector<double> rho_sum(N, 0.0), inv_denom(N, 1.0);
    for (int m = 0; m < M; ++m) { ++deg[ne[m].i]; ++deg[ne[m].j]; }

    std::vector<Vec3> zi(M), zj(M), ui(M), uj(M);
    for (int m = 0; m < M; ++m) {
        zi[m] = res.acc[ne[m].i];
        zj[m] = res.acc[ne[m].j];
        if (warm_io) {
            auto it = warm_io->find({ne[m].i, ne[m].j, ne[m].role});
            if (it != warm_io->end()) {
                zi[m] = it->second.zi;
                zj[m] = it->second.zj;
                double w_rho = (it->second.rho > 0.0) ? it->second.rho : rho_init;
                if (adapt_mode != AdmmAdaptMode::None) {
                    rho_e[m] = clamp_d(w_rho, 1e-2, 1e2);
                }
                double u_scale = w_rho / rho_e[m];
                ui[m] = it->second.ui * u_scale;
                uj[m] = it->second.uj * u_scale;
            }
        }
    }

    auto refresh_denom = [&]() {
        std::fill(rho_sum.begin(), rho_sum.end(), 0.0);
        for (int m = 0; m < M; ++m) {
            rho_sum[ne[m].i] += rho_e[m];
            rho_sum[ne[m].j] += rho_e[m];
        }
        for (int i = 0; i < N; ++i) inv_denom[i] = 1.0 / (1.0 + rho_sum[i]);
    };
    refresh_denom();

    std::vector<Vec3> rhs_sum(N), d_dual(N), a_new(N);
    std::vector<Vec3> zi_prev(M), zj_prev(M);
    std::vector<double> rp_e(M, 0.0), rd_e(M, 0.0);
    for (int it = 1; it <= max_iter; ++it) {
        res.iters = it;
        for (int i = 0; i < N; ++i) rhs_sum[i] = a_nom[i];
        for (int m = 0; m < M; ++m) {
            rhs_sum[ne[m].i] += (zi[m] - ui[m]) * rho_e[m];
            rhs_sum[ne[m].j] += (zj[m] - uj[m]) * rho_e[m];
        }
        for (int i = 0; i < N; ++i) {
            if (deg[i] == 0 && local_cons[i].rows.empty()) a_new[i] = res.acc[i];
            else a_new[i] = proj_local(i, rhs_sum[i] * inv_denom[i]);
        }
        res.acc.swap(a_new);

        double r_prim2 = 0.0;
        for (int i = 0; i < N; ++i) d_dual[i] = Vec3{};
        for (int m = 0; m < M; ++m) {
            zi_prev[m] = zi[m];
            zj_prev[m] = zj[m];
            Vec3 ai_hat = res.acc[ne[m].i] * alpha + zi_prev[m] * (1.0 - alpha);
            Vec3 aj_hat = res.acc[ne[m].j] * alpha + zj_prev[m] * (1.0 - alpha);
            Vec3 vi = ai_hat + ui[m];
            Vec3 vj = aj_hat + uj[m];
            double delta = std::max(0.0, ne[m].rhs - (dot(ne[m].gi, vi) - dot(ne[m].gj, vj)));
            zi[m] = vi + ne[m].gi * delta;
            zj[m] = vj - ne[m].gj * delta;

            Vec3 di_hat = ai_hat - zi[m];
            Vec3 dj_hat = aj_hat - zj[m];
            ui[m] += di_hat;
            uj[m] += dj_hat;

            Vec3 di_true = res.acc[ne[m].i] - zi[m];
            Vec3 dj_true = res.acc[ne[m].j] - zj[m];
            double p2 = norm2(di_true) + norm2(dj_true);
            r_prim2 += p2;

            Vec3 dzi = zi[m] - zi_prev[m];
            Vec3 dzj = zj[m] - zj_prev[m];
            d_dual[ne[m].i] += dzi * rho_e[m];
            d_dual[ne[m].j] += dzj * rho_e[m];

            if (adapt_mode == AdmmAdaptMode::Edge) {
                rp_e[m] = std::sqrt(p2);
                rd_e[m] = rho_e[m] * std::sqrt(norm2(dzi) + norm2(dzj));
            }
        }
        double r_dual2 = 0.0;
        for (int i = 0; i < N; ++i) r_dual2 += norm2(d_dual[i]);
        res.r_prim = std::sqrt(r_prim2);
        res.r_dual = std::sqrt(r_dual2);
        if (res.r_prim <= tol && res.r_dual <= tol) {
            res.hit_cap = false;
            goto done_iter;
        }

        if (adapt_mode == AdmmAdaptMode::Global) {
            double r_cur = rho_e[0];
            double r_next = r_cur;
            if (res.r_prim > adapt_mu * res.r_dual) r_next = std::min(r_cur * adapt_tau, 1e2);
            else if (res.r_dual > adapt_mu * res.r_prim) r_next = std::max(r_cur / adapt_tau, 1e-2);
            if (r_next != r_cur) {
                double sc = r_cur / r_next;
                for (int m = 0; m < M; ++m) {
                    rho_e[m] = r_next;
                    ui[m] *= sc;
                    uj[m] *= sc;
                }
                refresh_denom();
            }
        } else if (adapt_mode == AdmmAdaptMode::Edge) {
            bool any_changed = false;
            for (int m = 0; m < M; ++m) {
                double r_cur = rho_e[m];
                double r_next = r_cur;
                if (rp_e[m] > adapt_mu * rd_e[m]) r_next = std::min(r_cur * adapt_tau, 1e2);
                else if (rd_e[m] > adapt_mu * rp_e[m]) r_next = std::max(r_cur / adapt_tau, 1e-2);
                if (r_next != r_cur) {
                    double sc = r_cur / r_next;
                    rho_e[m] = r_next;
                    ui[m] *= sc;
                    uj[m] *= sc;
                    any_changed = true;
                }
            }
            if (any_changed) refresh_denom();
        }
    }
    res.hit_cap = true;

done_iter:
    if (warm_io) {
        warm_io->clear();
        for (int m = 0; m < M; ++m) {
            (*warm_io)[{ne[m].i, ne[m].j, ne[m].role}] = {zi[m], zj[m], ui[m], uj[m], rho_e[m]};
        }
    }

    double mv = 0.0;
    double mv_m = 0.0;
    for (int m = 0; m < M; ++m) {
        const auto& e = ne[m];
        double v_norm = e.rhs - (dot(e.gi, res.acc[e.i]) - dot(e.gj, res.acc[e.j]));
        if (v_norm > mv) mv = v_norm;
        double v_m = v_norm * ne_scale[m];
        if (v_m > mv_m) mv_m = v_m;
    }
    for (int i = 0; i < N; ++i) {
        res.max_ball_excess = std::max(res.max_ball_excess, norm(res.acc[i]) - a_max_vec[i]);
        for (size_t k = 0; k < local_cons[i].rows.size(); ++k) {
            double rn = norm(local_cons[i].rows[k]);
            if (rn > 1e-12) {
                double v_m = local_cons[i].rhs[k] - dot(local_cons[i].rows[k], res.acc[i]);
                double v_norm = v_m / rn;
                if (v_norm > mv) mv = v_norm;
                if (v_m > mv_m) mv_m = v_m;
            }
        }
    }
    res.max_viol = mv;
    res.max_viol_m = mv_m;
    return res;
}

}  // namespace hg
