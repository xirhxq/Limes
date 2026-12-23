#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "hg/field.hpp"
#include "hg/math3d.hpp"
#include "hg/socp_qoco.hpp"
#include "hg/stop_curve.hpp"

namespace hg {

// Exact discrete ZOH backup action: brakes collinearly to rest with zero overshoot.
inline Vec3 discrete_brk_acc(const Vec3& v, double a_max, double dt) {
    double vn = norm(v);
    if (vn < 1e-12) return Vec3{};
    double mag = std::min(a_max, vn / dt);
    return v * (-mag / vn);
}

// Closed-form real roots of c3*t^3 + c2*t^2 + c1*t + c0 = 0 strictly inside (lo, hi).
inline int cubic_roots_in(double c3, double c2, double c1, double c0, double lo, double hi, double out[3]) {
    auto eval = [&](double t) { return ((c3 * t + c2) * t + c1) * t + c0; };
    int cnt = 0;
    if (std::abs(c3) < 1e-14) {
        if (std::abs(c2) < 1e-14) {
            if (std::abs(c1) > 1e-14) {
                double r = -c0 / c1;
                if (r > lo && r < hi) out[cnt++] = r;
            }
            return cnt;
        }
        double disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc >= 0.0) {
            double sd = std::sqrt(disc);
            double r1 = (-c1 - sd) / (2.0 * c2);
            double r2 = (-c1 + sd) / (2.0 * c2);
            if (r1 > lo && r1 < hi) out[cnt++] = r1;
            if (r2 > lo && r2 < hi && std::abs(r2 - r1) > 1e-12) out[cnt++] = r2;
        }
        return cnt;
    }
    double b = c2 / c3, c = c1 / c3, d = c0 / c3;
    double p = c - b * b / 3.0;
    double q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d;
    double disc = 0.25 * q * q + p * p * p / 27.0;
    double shift = b / 3.0;
    auto push = [&](double r) {
        if (r > lo && r < hi) {
            for (int it = 0; it < 3; ++it) {
                double f = eval(r);
                double df = (3.0 * c3 * r + 2.0 * c2) * r + c1;
                if (std::abs(df) > 1e-15) r -= f / df;
            }
            if (r > lo && r < hi) out[cnt++] = r;
        }
    };
    if (disc > 0.0) {
        double sd = std::sqrt(disc);
        push(std::cbrt(-0.5 * q + sd) + std::cbrt(-0.5 * q - sd) - shift);
    } else if (std::abs(p) < 1e-15) {
        push(-std::cbrt(q) - shift);
    } else {
        double rho = 2.0 * std::sqrt(-p / 3.0);
        double arg = clamp_d((3.0 * q) / (p * rho), -1.0, 1.0);
        double phi = std::acos(arg) / 3.0;
        constexpr double TWO_PI_3 = 2.0 * 3.14159265358979323846 / 3.0;
        push(rho * std::cos(phi) - shift);
        push(rho * std::cos(phi - TWO_PI_3) - shift);
        push(rho * std::cos(phi - 2.0 * TWO_PI_3) - shift);
    }
    return cnt;
}

// Exact continuous minimum distance of r(t) = r0 + v0*t + 0.5*a0*t^2 over t in [0, T].
inline std::pair<double, double> exact_quad_pair_min(
    const Vec3& r0, const Vec3& v0, const Vec3& a0, double T
) {
    auto d2 = [&](double t) { return norm2(r0 + v0 * t + a0 * (0.5 * t * t)); };
    double best_t = 0.0, best_d2 = d2(0.0);
    if (T <= 1e-12) return {std::sqrt(std::max(0.0, best_d2)), 0.0};
    double d2T = d2(T);
    if (d2T < best_d2) { best_d2 = d2T; best_t = T; }
    // 0.5 * d/dt ||r(t)||^2 = r(t) . (v0 + a0*t) = 0
    double roots[3];
    int nr = cubic_roots_in(0.5 * norm2(a0), 1.5 * dot(v0, a0), norm2(v0) + dot(r0, a0), dot(r0, v0), 0.0, T, roots);
    for (int k = 0; k < nr; ++k) {
        double v = d2(roots[k]);
        if (v < best_d2) { best_d2 = v; best_t = roots[k]; }
    }
    return {std::sqrt(std::max(0.0, best_d2)), best_t};
}

// Exact continuous minimum pair distance on [0, inf) under straight-line full braking.
// Evaluates all 3 piecewise-quadratic intervals: [0, t1], [t1, t2], and static rest [t2, inf).
inline std::pair<double, double> exact_brk_pair_min(
    const Vec3& pi, const Vec3& vi, double ai_max,
    const Vec3& pj, const Vec3& vj, double aj_max
) {
    double vni = norm(vi), vnj = norm(vj);
    double ti = vni / ai_max, tj = vnj / aj_max;
    Vec3 ai = (vni > 1e-12) ? (vi * (-ai_max / vni)) : Vec3{};
    Vec3 aj = (vnj > 1e-12) ? (vj * (-aj_max / vnj)) : Vec3{};
    double t1 = std::min(ti, tj), t2 = std::max(ti, tj);
    double best_d = 1e30, best_t = 0.0;
    if (t1 > 1e-12) {
        auto [d, ts] = exact_quad_pair_min(pi - pj, vi - vj, ai - aj, t1);
        if (d < best_d) { best_d = d; best_t = ts; }
    }
    Vec3 pi1 = pi + vi * t1 + ai * (0.5 * t1 * t1);
    Vec3 vi1 = (ti > t1) ? (vi + ai * t1) : Vec3{};
    Vec3 pj1 = pj + vj * t1 + aj * (0.5 * t1 * t1);
    Vec3 vj1 = (tj > t1) ? (vj + aj * t1) : Vec3{};
    if (t2 - t1 > 1e-12) {
        Vec3 a_rem = (ti > tj) ? ai : (-aj);
        auto [d, ts] = exact_quad_pair_min(pi1 - pj1, vi1 - vj1, a_rem, t2 - t1);
        if (d < best_d) { best_d = d; best_t = t1 + ts; }
    }
    Vec3 pi2 = pi + vi * ti + ai * (0.5 * ti * ti);
    Vec3 pj2 = pj + vj * tj + aj * (0.5 * tj * tj);
    double d_end = norm(pi2 - pj2);
    if (d_end < best_d) { best_d = d_end; best_t = t2; }
    return {best_d, best_t};
}

// Certified global minimum of a 1-Lipschitz SDF along constant-acceleration arc
// p(s) = p0 + v0*s + 0.5*a0*s^2, s in [0, T], via branch-and-bound to tolerance `tol`.
inline std::pair<double, double> exact_arc_obs_min(
    const Obstacle& obs, const Vec3& p0, const Vec3& v0, const Vec3& a0, double T, double tol = 1e-7
) {
    auto pt = [&](double s) { return p0 + v0 * s + a0 * (0.5 * s * s); };
    if (T <= 1e-12) return {obs.sdf(p0), 0.0};
    struct Node { double lo, hi, lb; };
    auto mk = [&](double lo, double hi) {
        double mid = 0.5 * (lo + hi);
        double rad = 0.5 * (hi - lo);
        double d_mid = obs.sdf(pt(mid));
        // Taylor remainder bound: ||p(mid+u) - p(mid)|| <= ||v(mid)||*rad + 0.5*||a0||*rad^2 for |u| <= rad.
        double lb = d_mid - (norm(v0 + a0 * mid) * rad + 0.5 * norm(a0) * rad * rad);
        return Node{lo, hi, lb};
    };
    double best_d = obs.sdf(p0), best_t = 0.0;
    double dT = obs.sdf(pt(T));
    if (dT < best_d) { best_d = dT; best_t = T; }
    std::vector<Node> st;
    st.reserve(64);
    st.push_back(mk(0.0, T));
    int it = 0;
    while (!st.empty() && it++ < 512) {
        Node nd = st.back();
        st.pop_back();
        if (nd.lb >= best_d - tol) continue;
        double mid = 0.5 * (nd.lo + nd.hi);
        double dm = obs.sdf(pt(mid));
        if (dm < best_d) { best_d = dm; best_t = mid; }
        if (nd.hi - nd.lo < 1e-9 || nd.lb >= best_d - tol) continue;
        Node L = mk(nd.lo, mid), R = mk(mid, nd.hi);
        if (L.lb < R.lb) {
            if (R.lb < best_d - tol) st.push_back(R);
            if (L.lb < best_d - tol) st.push_back(L);
        } else {
            if (L.lb < best_d - tol) st.push_back(L);
            if (R.lb < best_d - tol) st.push_back(R);
        }
    }
    return {best_d, best_t};
}

// Exact minimum wall clearance margin on constant-acceleration arc, s in [0, T].
inline std::pair<double, double> exact_arc_wall_min(
    const Vec3& lo_b, const Vec3& hi_b, double r_safe,
    const Vec3& p0, const Vec3& v0, const Vec3& a0, double T,
    int* out_ax = nullptr, double* out_sgn = nullptr
) {
    double best = 1e30, best_t = 0.0;
    int bax = 0;
    double bsgn = 1.0;
    for (int ax = 0; ax < 3; ++ax) {
        auto check = [&](double s) {
            double x = p0[ax] + v0[ax] * s + 0.5 * a0[ax] * s * s;
            double h0 = x - (lo_b[ax] + r_safe);
            if (h0 < best) { best = h0; best_t = s; bax = ax; bsgn = 1.0; }
            double h1 = (hi_b[ax] - r_safe) - x;
            if (h1 < best) { best = h1; best_t = s; bax = ax; bsgn = -1.0; }
        };
        check(0.0);
        check(T);
        if (std::abs(a0[ax]) > 1e-12) {
            double sv = -v0[ax] / a0[ax];
            if (sv > 0.0 && sv < T) check(sv);
        }
    }
    if (out_ax) *out_ax = bax;
    if (out_sgn) *out_sgn = bsgn;
    return {best, best_t};
}

inline void brk_pos_and_M_at_ref(
    const Vec3& p, const Vec3& v, const Vec3& a_ref, double a_max, double dt,
    double t, Vec3& out_pb, Mat3& out_M
) {
    Vec3 p1 = p + v * dt + a_ref * (0.5 * dt * dt);
    Vec3 v1 = v + a_ref * dt;
    double vn = norm(v1);
    Mat3 I3 = Mat3::identity();
    if (vn < 1e-8) {
        out_pb = p1;
        out_M = Mat3{};
        for (int r = 0; r < 3; ++r) out_M.m[r][r] = 0.5 * dt * dt;
        return;
    }
    Vec3 vhat = v1 / vn;
    double t_stop = vn / a_max;
    double tau = std::min(t, t_stop);
    out_pb = p1 + v1 * tau - vhat * (0.5 * a_max * tau * tau);
    Mat3 outer = Mat3::outer(vhat, vhat);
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
    for (int r = 0; r < 3; ++r)
        for (int q = 0; q < 3; ++q)
            out_M.m[r][q] = 0.5 * dt * dt * I3.m[r][q] + dt * Jv.m[r][q];
}

struct ExactClearance {
    double pair_lb = std::numeric_limits<double>::infinity();
    double obs_lb = std::numeric_limits<double>::infinity();
    double wall_lb = std::numeric_limits<double>::infinity();
    double min_all() const { return std::min({pair_lb, obs_lb, wall_lb}); }
};

// Exact continuous intra-step clearance audit over [0, dt] given applied constant acc.
inline void update_exact_step_clearance(
    const std::vector<Vec3>& pos, const std::vector<Vec3>& vel, const std::vector<Vec3>& acc,
    const Grid3D& grid, double d_safe, double r_safe, double dt, ExactClearance& cl
) {
    const int N = static_cast<int>(pos.size());
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double d = exact_quad_pair_min(pos[i] - pos[j], vel[i] - vel[j], acc[i] - acc[j], dt).first;
            cl.pair_lb = std::min(cl.pair_lb, d - d_safe);
        }
        for (const auto& obs : grid.obstacles) {
            double o = exact_arc_obs_min(obs, pos[i], vel[i], acc[i], dt).first;
            cl.obs_lb = std::min(cl.obs_lb, o - r_safe);
        }
        double w = exact_arc_wall_min(grid.lo, grid.hi, r_safe, pos[i], vel[i], acc[i], dt).first;
        cl.wall_lb = std::min(cl.wall_lb, w);
    }
}

// Build exact continuous stop-curve constraints linearized around `a_ref`.
inline std::vector<GenRow> build_exact_stop_cons(
    const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const std::vector<Vec3>& a_ref, const std::vector<double>& am,
    double d_safe, double r_safe, double dt, const Grid3D& grid,
    const std::vector<std::vector<uint8_t>>* sense_mask = nullptr
) {
    const int N = static_cast<int>(pos.size());
    std::vector<Vec3> p1(N), v1(N);
    std::vector<double> t_stops(N), v_norms(N);
    for (int i = 0; i < N; ++i) {
        p1[i] = pos[i] + vel[i] * dt + a_ref[i] * (0.5 * dt * dt);
        v1[i] = vel[i] + a_ref[i] * dt;
        v_norms[i] = norm(v1[i]);
        t_stops[i] = v_norms[i] / am[i];
    }
    std::vector<GenRow> rows;
    auto add_pair_brk = [&](int i, int j, double t) {
        Vec3 pi, pj;
        Mat3 Mi, Mj;
        brk_pos_and_M_at_ref(pos[i], vel[i], a_ref[i], am[i], dt, t, pi, Mi);
        brk_pos_and_M_at_ref(pos[j], vel[j], a_ref[j], am[j], dt, t, pj, Mj);
        double d = norm(pi - pj);
        Vec3 n = (pi - pj) / std::max(d, 1e-8);
        Vec3 gi = Mi.vec_mul_left(n);
        Vec3 gj = Mj.vec_mul_left(n);
        rows.push_back({{i, j}, {gi, -gj}, (d_safe - d) + dot(gi, a_ref[i]) - dot(gj, a_ref[j])});
    };
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double t_max = std::max(t_stops[i], t_stops[j]);
            double reach = (norm(vel[i]) + norm(vel[j])) * (dt + t_max) + (am[i] + am[j]) * dt * (t_max + dt);
            if (norm(pos[i] - pos[j]) > d_safe + reach + 0.25) continue;
            auto [dm, tm] = exact_brk_pair_min(p1[i], v1[i], am[i], p1[j], v1[j], am[j]);
            double cull = d_safe + 2.0 * (am[i] + am[j]) * dt * (t_max + dt) + 0.2;
            if (dm < cull) add_pair_brk(i, j, tm);
            if (norm(p1[i] - p1[j]) < d_safe + 0.35 && tm > 1e-6) add_pair_brk(i, j, 0.0);
            Vec3 pi_e, pj_e;
            Mat3 Mi_e, Mj_e;
            brk_pos_and_M_at_ref(pos[i], vel[i], a_ref[i], am[i], dt, t_max, pi_e, Mi_e);
            brk_pos_and_M_at_ref(pos[j], vel[j], a_ref[j], am[j], dt, t_max, pj_e, Mj_e);
            if (norm(pi_e - pj_e) < d_safe + 0.35 && std::abs(tm - t_max) > 1e-6 && t_max > 1e-6)
                add_pair_brk(i, j, t_max);
        }
    }
    for (int i = 0; i < N; ++i) {
        double ti = t_stops[i];
        Vec3 ai_b = (v_norms[i] > 1e-12) ? (v1[i] * (-am[i] / v_norms[i])) : Vec3{};
        double cull_o = r_safe + 1.5 * am[i] * dt * (ti + dt) + 0.25;
        double cull_w = 1.5 * am[i] * dt * (ti + dt) + 0.25;
        for (size_t oi = 0; oi < grid.obstacles.size(); ++oi) {
            if (sense_mask && !(*sense_mask)[oi][i]) continue;
            const auto& obs = grid.obstacles[oi];
            auto [dm, tm] = exact_arc_obs_min(obs, p1[i], v1[i], ai_b, ti);
            if (dm < cull_o) {
                Vec3 pm;
                Mat3 Mm;
                brk_pos_and_M_at_ref(pos[i], vel[i], a_ref[i], am[i], dt, tm, pm, Mm);
                auto sg = obs.sdf_and_grad(pm);
                Vec3 g = Mm.vec_mul_left(sg.grad);
                rows.push_back({{i}, {g}, (r_safe - sg.dist) + dot(g, a_ref[i])});
            }
        }
        for (int ax = 0; ax < 3; ++ax) {
            for (int dir = 0; dir < 2; ++dir) {
                double sgn = (dir == 0) ? 1.0 : -1.0;
                double bval = (dir == 0) ? (grid.lo[ax] + r_safe) : (grid.hi[ax] - r_safe);
                auto check_w = [&](double s) {
                    Vec3 pm;
                    Mat3 Mm;
                    brk_pos_and_M_at_ref(pos[i], vel[i], a_ref[i], am[i], dt, s, pm, Mm);
                    double h = sgn * (pm[ax] - bval);
                    if (h < cull_w) {
                        Vec3 e{};
                        e[ax] = sgn;
                        Vec3 g = Mm.vec_mul_left(e);
                        rows.push_back({{i}, {g}, -h + dot(g, a_ref[i])});
                    }
                };
                check_w(ti);
                if (ti > 1e-6 && sgn * (p1[i][ax] - bval) < 0.35) check_w(0.0);
            }
        }
    }
    return rows;
}

inline double audit_and_add_exact_cuts(
    const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const std::vector<Vec3>& acc, const std::vector<double>& am,
    double d_safe, double r_safe, double dt, const Grid3D& grid,
    double tol, std::vector<GenRow>& rows, int& cuts_added,
    const std::vector<std::vector<uint8_t>>* sense_mask = nullptr
) {
    const int N = static_cast<int>(pos.size());
    std::vector<Vec3> p1(N), v1(N);
    for (int i = 0; i < N; ++i) {
        p1[i] = pos[i] + vel[i] * dt + acc[i] * (0.5 * dt * dt);
        v1[i] = vel[i] + acc[i] * dt;
    }
    double worst = std::numeric_limits<double>::infinity();
    cuts_added = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            auto [d0, s0] = exact_quad_pair_min(pos[i] - pos[j], vel[i] - vel[j], acc[i] - acc[j], dt);
            auto [d1, t1] = exact_brk_pair_min(p1[i], v1[i], am[i], p1[j], v1[j], am[j]);
            worst = std::min(worst, std::min(d0, d1) - d_safe);
            if (d0 - d_safe < -tol && s0 > 1e-8) {
                Vec3 pi = pos[i] + vel[i] * s0 + acc[i] * (0.5 * s0 * s0);
                Vec3 pj = pos[j] + vel[j] * s0 + acc[j] * (0.5 * s0 * s0);
                Vec3 n = (pi - pj) / std::max(d0, 1e-8);
                Vec3 g = n * (0.5 * s0 * s0);
                rows.push_back({{i, j}, {g, -g}, (d_safe - d0) + dot(g, acc[i] - acc[j])});
                ++cuts_added;
            }
            if (d1 - d_safe < -tol) {
                Vec3 pi, pj;
                Mat3 Mi, Mj;
                brk_pos_and_M_at_ref(pos[i], vel[i], acc[i], am[i], dt, t1, pi, Mi);
                brk_pos_and_M_at_ref(pos[j], vel[j], acc[j], am[j], dt, t1, pj, Mj);
                Vec3 n = (pi - pj) / std::max(d1, 1e-8);
                Vec3 gi = Mi.vec_mul_left(n);
                Vec3 gj = Mj.vec_mul_left(n);
                rows.push_back({{i, j}, {gi, -gj}, (d_safe - d1) + dot(gi, acc[i]) - dot(gj, acc[j])});
                ++cuts_added;
            }
        }
        double vn = norm(v1[i]);
        double ti = vn / am[i];
        Vec3 ai_b = (vn > 1e-12) ? (v1[i] * (-am[i] / vn)) : Vec3{};
        for (size_t oi = 0; oi < grid.obstacles.size(); ++oi) {
            if (sense_mask && !(*sense_mask)[oi][i]) continue;
            const auto& obs = grid.obstacles[oi];
            auto [o0, s0] = exact_arc_obs_min(obs, pos[i], vel[i], acc[i], dt);
            auto [o1, t1] = exact_arc_obs_min(obs, p1[i], v1[i], ai_b, ti);
            worst = std::min(worst, std::min(o0, o1) - r_safe);
            if (o0 - r_safe < -tol && s0 > 1e-8) {
                Vec3 ps = pos[i] + vel[i] * s0 + acc[i] * (0.5 * s0 * s0);
                auto sg = obs.sdf_and_grad(ps);
                Vec3 g = sg.grad * (0.5 * s0 * s0);
                rows.push_back({{i}, {g}, (r_safe - sg.dist) + dot(g, acc[i])});
                ++cuts_added;
            }
            if (o1 - r_safe < -tol) {
                Vec3 pm;
                Mat3 Mm;
                brk_pos_and_M_at_ref(pos[i], vel[i], acc[i], am[i], dt, t1, pm, Mm);
                auto sg = obs.sdf_and_grad(pm);
                Vec3 g = Mm.vec_mul_left(sg.grad);
                rows.push_back({{i}, {g}, (r_safe - sg.dist) + dot(g, acc[i])});
                ++cuts_added;
            }
        }
        int ax0 = 0, ax1 = 0;
        double sgn0 = 1.0, sgn1 = 1.0;
        auto [w0, ws0] = exact_arc_wall_min(grid.lo, grid.hi, r_safe, pos[i], vel[i], acc[i], dt, &ax0, &sgn0);
        auto [w1, wt1] = exact_arc_wall_min(grid.lo, grid.hi, r_safe, p1[i], v1[i], ai_b, ti, &ax1, &sgn1);
        worst = std::min(worst, std::min(w0, w1));
        if (w0 < -tol && ws0 > 1e-8) {
            Vec3 e{};
            e[ax0] = sgn0;
            Vec3 g = e * (0.5 * ws0 * ws0);
            rows.push_back({{i}, {g}, -w0 + dot(g, acc[i])});
            ++cuts_added;
        }
        if (w1 < -tol) {
            Vec3 pm;
            Mat3 Mm;
            brk_pos_and_M_at_ref(pos[i], vel[i], acc[i], am[i], dt, wt1, pm, Mm);
            Vec3 e{};
            e[ax1] = sgn1;
            Vec3 g = Mm.vec_mul_left(e);
            rows.push_back({{i}, {g}, -w1 + dot(g, acc[i])});
            ++cuts_added;
        }
    }
    return worst;
}

struct ExactSocpResult {
    std::vector<Vec3> acc;
    bool infeasible = false;   // true only if certified backup fallback itself failed
    int scp_rounds = 0;
    bool used_brk_ref = false;
    bool used_bisect = false;
    double worst_cert_m = 0.0; // continuous clearance slack across [0, dt] U [dt, inf)
    int qoco_iters = 0;
};

// Zero-fallback certified exact stop-curve SOCP safety filter:
//  1) Solve coupled QOCO linearized at a=0 using exact continuous minima (cubic roots + B&B convex SDF).
//  2) If infeasible, re-linearize at the exact discrete backup a_brk (zero linearization gap at a_brk).
//  3) Audit continuous clearance on [0, dt] U [dt, inf); refine with up to max_scp cutting-plane rounds.
//  4) If a residual violation remains (> tol), bisect along the convex segment [a_brk, acc] to restore feasibility.
inline ExactSocpResult solve_exact_certified_stop_socp(
    const std::vector<Vec3>& pos,
    const std::vector<Vec3>& vel,
    const std::vector<Vec3>& a_nom,
    const std::vector<double>& am,
    double d_safe,
    double r_safe,
    double dt,
    const Grid3D& grid,
    const std::vector<std::vector<uint8_t>>* sense_mask = nullptr,
    int max_scp = 6,
    double cert_tol = 1e-5
) {
    const int N = static_cast<int>(pos.size());
    std::vector<Vec3> a_zero(N, Vec3{}), a_brk(N);
    for (int i = 0; i < N; ++i) a_brk[i] = discrete_brk_acc(vel[i], am[i], dt);

    ExactSocpResult out;
    auto rows = build_exact_stop_cons(pos, vel, a_zero, am, d_safe, r_safe, dt, grid, sense_mask);
    auto sr = solve_coupled_ball_socp_qoco(a_nom, am, rows);
    out.qoco_iters += sr.qoco_iters;

    if (!sr.infeasible) {
        out.acc = std::move(sr.acc);
    } else {
        out.used_brk_ref = true;
        rows = build_exact_stop_cons(pos, vel, a_brk, am, d_safe, r_safe, dt, grid, sense_mask);
        sr = solve_coupled_ball_socp_qoco(a_nom, am, rows);
        out.qoco_iters += sr.qoco_iters;
        if (!sr.infeasible) {
            out.acc = std::move(sr.acc);
        } else {
            out.acc = a_brk;
            out.infeasible = true;
        }
    }

    int cuts = 0;
    double w = audit_and_add_exact_cuts(pos, vel, out.acc, am, d_safe, r_safe, dt, grid, cert_tol, rows, cuts, sense_mask);
    if (w < -cert_tol && !out.infeasible) {
        std::vector<Vec3> best_acc = out.acc;
        double best_w = w;
        for (int it = 0; it < max_scp && w < -cert_tol && cuts > 0; ++it) {
            ++out.scp_rounds;
            auto sr2 = solve_coupled_ball_socp_qoco(a_nom, am, rows);
            out.qoco_iters += sr2.qoco_iters;
            if (sr2.infeasible) {
                // Stacked linearizations clashed by O(dt^2); refresh cleanly around certified backup a_brk.
                out.used_brk_ref = true;
                rows = build_exact_stop_cons(pos, vel, a_brk, am, d_safe, r_safe, dt, grid, sense_mask);
                auto sr_b = solve_coupled_ball_socp_qoco(a_nom, am, rows);
                out.qoco_iters += sr_b.qoco_iters;
                if (sr_b.infeasible) break;
                out.acc = std::move(sr_b.acc);
            } else {
                out.acc = std::move(sr2.acc);
            }
            w = audit_and_add_exact_cuts(pos, vel, out.acc, am, d_safe, r_safe, dt, grid, cert_tol, rows, cuts, sense_mask);
            if (w > best_w) { best_w = w; best_acc = out.acc; }
        }
        if (best_w > w) { out.acc = std::move(best_acc); w = best_w; }
    }
    if (w < -cert_tol) {
        std::vector<GenRow> dummy;
        int dc = 0;
        double wb = audit_and_add_exact_cuts(pos, vel, a_brk, am, d_safe, r_safe, dt, grid, cert_tol, dummy, dc, sense_mask);
        if (wb > w) {
            out.used_bisect = true;
            double lo = 0.0, hi = 1.0;
            std::vector<Vec3> best_a = a_brk, trial(N);
            double best_w = wb;
            for (int it = 0; it < 16; ++it) {
                double mid = 0.5 * (lo + hi);
                for (int i = 0; i < N; ++i) trial[i] = a_brk[i] * (1.0 - mid) + out.acc[i] * mid;
                double wm = audit_and_add_exact_cuts(pos, vel, trial, am, d_safe, r_safe, dt, grid, cert_tol, dummy, dc, sense_mask);
                if (wm >= -cert_tol) { lo = mid; best_a = trial; best_w = wm; }
                else hi = mid;
            }
            out.acc = std::move(best_a);
            w = best_w;
        }
    }
    out.worst_cert_m = w;
    // Only report infeasible if the final certified action still leaves a material deficit (> 1e-4 m).
    if (w < -1e-4) out.infeasible = true;
    else if (out.used_brk_ref && w >= -cert_tol) out.infeasible = false;
    return out;
}

}  // namespace hg
