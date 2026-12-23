#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "hg/field.hpp"
#include "hg/math3d.hpp"

namespace hg {

struct EdgeCons {
    int i = 0;
    int j = 0;
    int role = 0;  // 0=min, 1=t0, 2=tend
    Vec3 gi{};
    Vec3 gj{};
    double rhs = 0.0;
};

struct LocalCons {
    std::vector<Vec3> rows;
    std::vector<double> rhs;
};

struct GenRow {
    std::vector<int> agents;  // 1 or 2 agent indices
    std::vector<Vec3> coeffs; // matching 3D coefficients
    double rhs = 0.0;
};

inline void brk_pos_and_M(
    const Vec3& p,
    const Vec3& v,
    double a_max,
    double dt,
    const std::vector<double>& ts,
    std::vector<Vec3>& pb,
    std::vector<Mat3>& M
) {
    const size_t K = ts.size();
    pb.resize(K);
    M.resize(K);
    double vn = norm(v);
    Vec3 p_base = p + v * dt;
    Mat3 I3 = Mat3::identity();
    if (vn < 1e-8) {
        Mat3 m0;
        for (int r = 0; r < 3; ++r) m0.m[r][r] = 0.5 * dt * dt;
        for (size_t k = 0; k < K; ++k) {
            pb[k] = p_base;
            M[k] = m0;
        }
        return;
    }
    Vec3 vhat = v / vn;
    double t_stop = vn / a_max;
    Mat3 outer = Mat3::outer(vhat, vhat);
    for (size_t k = 0; k < K; ++k) {
        double t = ts[k];
        double tau = std::min(t, t_stop);
        pb[k] = p_base + v * tau - vhat * (0.5 * a_max * tau * tau);
        Mat3 Jv;
        if (t < t_stop) {
            double c = 0.5 * t * t * a_max / vn;
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q)
                    Jv.m[r][q] = (t - c) * I3.m[r][q] + c * outer.m[r][q];
        } else {
            double c = 0.5 * vn / a_max;
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q)
                    Jv.m[r][q] = c * (I3.m[r][q] + outer.m[r][q]);
        }
        Mat3 Mk;
        for (int r = 0; r < 3; ++r)
            for (int q = 0; q < 3; ++q)
                Mk.m[r][q] = 0.5 * dt * dt * I3.m[r][q] + dt * Jv.m[r][q];
        M[k] = Mk;
    }
}

inline void build_stop_curve_cons(
    const std::vector<Vec3>& pos,
    const std::vector<Vec3>& vel,
    const std::vector<double>& a_max_vec,
    double d_safe,
    double r_safe,
    double dt,
    const Grid3D& grid,
    int n_samples,
    double r_comm,
    bool use_dt2_margin,
    std::vector<EdgeCons>& edges,
    std::vector<LocalCons>& local_cons,
    const std::vector<std::vector<uint8_t>>* sense_mask = nullptr
) {
    const int N = static_cast<int>(pos.size());
    edges.clear();
    local_cons.assign(N, LocalCons{});

    std::vector<double> t_stops(N), v_norms(N);
    for (int i = 0; i < N; ++i) {
        v_norms[i] = norm(vel[i]);
        t_stops[i] = v_norms[i] / a_max_vec[i];
    }

    const bool use_rcomm = std::isfinite(r_comm);
    const double rcomm2 = r_comm * r_comm;
    std::vector<double> ts;
    std::vector<Vec3> pbi, pbj;
    std::vector<Mat3> Mi, Mj;

    // 1. Pairwise stop-curve separation (multi-sample)
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double d2_now = norm2(pos[i] - pos[j]);
            if (use_rcomm && d2_now >= rcomm2) continue;
            double t_max = std::max(t_stops[i], t_stops[j]);
            double e_pair = use_dt2_margin ? 0.5 * (a_max_vec[i] + a_max_vec[j]) * dt * dt : 0.0;
            double d_eff = d_safe + e_pair;
            double reach = (v_norms[i] + v_norms[j]) * t_max + 0.5 * (a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt);
            if (std::sqrt(d2_now) > d_eff + reach + 0.25) continue;

            if (t_max < 1e-6) {
                ts = {0.0};
            } else {
                ts.resize(n_samples);
                for (int k = 0; k < n_samples; ++k) ts[k] = t_max * k / (n_samples - 1);
            }
            brk_pos_and_M(pos[i], vel[i], a_max_vec[i], dt, ts, pbi, Mi);
            brk_pos_and_M(pos[j], vel[j], a_max_vec[j], dt, ts, pbj, Mj);

            const int K = static_cast<int>(ts.size());
            int idx_min = 0;
            double dmin = 1e30;
            std::vector<double> dists(K);
            for (int k = 0; k < K; ++k) {
                double d = norm(pbi[k] - pbj[k]);
                dists[k] = d;
                if (d < dmin) { dmin = d; idx_min = k; }
            }
            std::vector<std::pair<int, int>> tagged = {{idx_min, 0}};
            if (dists[0] < d_eff + 0.35 && idx_min != 0) tagged.push_back({0, 1});
            if (dists[K - 1] < d_eff + 0.35 && idx_min != K - 1 && (K - 1) != 0) tagged.push_back({K - 1, 2});

            double cull = d_eff + 2.0 * (a_max_vec[i] + a_max_vec[j]) * dt * (t_max + dt) + 0.2;
            for (auto [m, role] : tagged) {
                double dm = dists[m];
                if (dm > cull) continue;
                Vec3 nm = (pbi[m] - pbj[m]) / std::max(dm, 1e-8);
                edges.push_back({i, j, role, Mi[m].vec_mul_left(nm), Mj[m].vec_mul_left(nm), d_eff - dm});
            }
        }
    }

    // 2. Static obstacle & box walls (multi-sample to catch interior convex-SDF dips!)
    for (int i = 0; i < N; ++i) {
        double ti = t_stops[i];
        double e_obs = use_dt2_margin ? 0.5 * a_max_vec[i] * dt * dt : 0.0;
        double r_eff = r_safe + e_obs;
        if (ti < 1e-6) {
            ts = {0.0};
        } else {
            ts.resize(n_samples);
            for (int k = 0; k < n_samples; ++k) ts[k] = ti * k / (n_samples - 1);
        }
        brk_pos_and_M(pos[i], vel[i], a_max_vec[i], dt, ts, pbi, Mi);
        const int K = static_cast<int>(ts.size());
        double cull_o = r_eff + 1.5 * a_max_vec[i] * dt * (ti + dt) + 0.25;
        double cull_w = 1.5 * a_max_vec[i] * dt * (ti + dt) + 0.25;

        for (size_t oi = 0; oi < grid.obstacles.size(); ++oi) {
            if (sense_mask && !(*sense_mask)[oi][i]) continue;
            const auto& obs = grid.obstacles[oi];
            int m = 0;
            double dm = 1e30;
            Vec3 gm{};
            for (int k = 0; k < K; ++k) {
                auto s = obs.sdf_and_grad(pbi[k]);
                if (s.dist < dm) { dm = s.dist; gm = s.grad; m = k; }
            }
            if (dm > cull_o) continue;
            local_cons[i].rows.push_back(Mi[m].vec_mul_left(gm));
            local_cons[i].rhs.push_back(r_eff - dm);
        }

        for (int ax = 0; ax < 3; ++ax) {
            for (int dir = 0; dir < 2; ++dir) {
                double sgn = (dir == 0) ? 1.0 : -1.0;
                double bval = (dir == 0) ? (grid.lo[ax] + r_eff) : (grid.hi[ax] - r_eff);
                int m = 0;
                double hm = 1e30;
                for (int k = 0; k < K; ++k) {
                    double h = sgn * (pbi[k][ax] - bval);
                    if (h < hm) { hm = h; m = k; }
                }
                if (hm > cull_w) continue;
                Vec3 e{};
                e[ax] = sgn;
                local_cons[i].rows.push_back(Mi[m].vec_mul_left(e));
                local_cons[i].rhs.push_back(-hm);
            }
        }
    }
}

inline std::vector<GenRow> edges_local_to_gen(const std::vector<EdgeCons>& edges,
                                              const std::vector<LocalCons>& local_cons) {
    std::vector<GenRow> gen;
    gen.reserve(edges.size() + local_cons.size() * 2);
    for (const auto& e : edges) {
        gen.push_back({{e.i, e.j}, {e.gi, -e.gj}, e.rhs});
    }
    for (int i = 0; i < static_cast<int>(local_cons.size()); ++i) {
        for (size_t k = 0; k < local_cons[i].rows.size(); ++k) {
            gen.push_back({{i}, {local_cons[i].rows[k]}, local_cons[i].rhs[k]});
        }
    }
    return gen;
}

}  // namespace hg
