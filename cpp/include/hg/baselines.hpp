#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "hg/exact_stop_curve.hpp"
#include "hg/field.hpp"
#include "hg/math3d.hpp"
#include "hg/runner.hpp"
#include "hg/scenarios.hpp"
#include "hg/socp_qoco.hpp"

namespace hg {

namespace orca3d {

struct Plane {
    Vec3 point{};
    Vec3 normal{};  // unit normal pointing into feasible half-space: dot(normal, v - point) >= 0
};

// Standard RVO2-3D recursive linear programming (van den Berg et al., 2011).
inline bool lp1_line(const std::vector<Plane>& planes, int plane_no, const Vec3& line_dir,
                     const Vec3& line_pt, double radius, const Vec3& opt_vel, bool dir_opt, Vec3& result) {
    double dot_lp = dot(line_pt, line_dir);
    double disc = dot_lp * dot_lp + radius * radius - norm2(line_pt);
    if (disc < 0.0) return false;
    double sq = std::sqrt(disc);
    double t_left = -dot_lp - sq;
    double t_right = -dot_lp + sq;

    for (int i = 0; i < plane_no; ++i) {
        double num = dot(planes[i].point - line_pt, planes[i].normal);
        double den = dot(line_dir, planes[i].normal);
        if (den * den <= 1e-12) {
            if (num > 0.0) return false;
            continue;
        }
        double t = num / den;
        if (den > 0.0) t_left = std::max(t_left, t);
        else           t_right = std::min(t_right, t);
        if (t_left > t_right) return false;
    }

    if (dir_opt) {
        result = line_pt + line_dir * (dot(opt_vel, line_dir) > 0.0 ? t_right : t_left);
    } else {
        double t = clamp_d(dot(line_dir, opt_vel - line_pt), t_left, t_right);
        result = line_pt + line_dir * t;
    }
    return true;
}

inline bool lp2_plane(const std::vector<Plane>& planes, int plane_no, double radius,
                      const Vec3& opt_vel, bool dir_opt, Vec3& result) {
    const Plane& pl = planes[plane_no];
    double dist_plane = dot(pl.point, pl.normal);
    double dist_sq = dist_plane * dist_plane;
    if (dist_sq > radius * radius) return false;

    double opt_dist = dot(opt_vel - pl.point, pl.normal);
    if (dir_opt) {
        Vec3 proj_opt = opt_vel - pl.normal * dot(opt_vel, pl.normal);
        double nrm2 = norm2(proj_opt);
        if (nrm2 <= 1e-12) {
            result = pl.normal * dist_plane;
        } else {
            double rad_plane = std::sqrt(std::max(0.0, radius * radius - dist_sq));
            result = pl.normal * dist_plane + proj_opt * (rad_plane / std::sqrt(nrm2));
        }
    } else {
        result = opt_vel - pl.normal * opt_dist;
        if (norm2(result) > radius * radius) {
            Vec3 on_plane = result - pl.normal * dist_plane;
            double on_nrm = norm(on_plane);
            double rad_plane = std::sqrt(std::max(0.0, radius * radius - dist_sq));
            if (on_nrm > 1e-12) result = pl.normal * dist_plane + on_plane * (rad_plane / on_nrm);
            else result = pl.normal * dist_plane;
        }
    }

    for (int i = 0; i < plane_no; ++i) {
        if (dot(planes[i].normal, planes[i].point - result) > 0.0) {
            Vec3 cross_n = cross(planes[i].normal, pl.normal);
            if (norm2(cross_n) <= 1e-12) return false;
            Vec3 line_dir = cross_n / norm(cross_n);
            Vec3 line_normal = cross(line_dir, pl.normal);
            double denom = dot(line_normal, planes[i].normal);
            if (std::abs(denom) <= 1e-12) return false;
            Vec3 line_pt = pl.point + line_normal * (dot(planes[i].point - pl.point, planes[i].normal) / denom);
            if (!lp1_line(planes, i, line_dir, line_pt, radius, opt_vel, dir_opt, result)) return false;
        }
    }
    return true;
}

inline int lp3_ball(const std::vector<Plane>& planes, double radius,
                    const Vec3& opt_vel, bool dir_opt, Vec3& result) {
    if (dir_opt) result = opt_vel * radius;
    else if (norm2(opt_vel) > radius * radius) result = opt_vel * (radius / norm(opt_vel));
    else result = opt_vel;
    for (int i = 0; i < static_cast<int>(planes.size()); ++i) {
        if (dot(planes[i].normal, planes[i].point - result) > 0.0) {
            Vec3 temp = result;
            if (!lp2_plane(planes, i, radius, opt_vel, dir_opt, result)) {
                result = temp;
                return i;
            }
        }
    }
    return static_cast<int>(planes.size());
}

inline void lp4_fallback(const std::vector<Plane>& planes, int begin_plane, double radius, Vec3& result) {
    double distance = 0.0;
    for (int i = begin_plane; i < static_cast<int>(planes.size()); ++i) {
        if (dot(planes[i].normal, planes[i].point - result) > distance) {
            std::vector<Plane> proj;
            proj.reserve(i);
            for (int j = 0; j < i; ++j) {
                Vec3 cross_n = cross(planes[j].normal, planes[i].normal);
                Plane p;
                if (norm2(cross_n) <= 1e-12) {
                    if (dot(planes[i].normal, planes[j].normal) > 0.0) continue;
                    p.point = (planes[i].point + planes[j].point) * 0.5;
                } else {
                    Vec3 line_normal = cross(cross_n, planes[i].normal);
                    double denom = dot(line_normal, planes[j].normal);
                    if (std::abs(denom) <= 1e-12) continue;
                    p.point = planes[i].point + line_normal * (dot(planes[j].point - planes[i].point, planes[j].normal) / denom);
                }
                Vec3 diff = planes[j].normal - planes[i].normal;
                double dn = norm(diff);
                if (dn <= 1e-12) continue;
                p.normal = diff / dn;
                proj.push_back(p);
            }
            Vec3 temp = result;
            if (lp3_ball(proj, radius, planes[i].normal, true, result) < static_cast<int>(proj.size())) {
                result = temp;
            }
            distance = dot(planes[i].normal, planes[i].point - result);
        }
    }
}

inline Vec3 compute_orca_vel(
    int i, const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const Vec3& v_pref, double d_safe, double r_safe, double v_max,
    double tau, double dt, const Grid3D& grid
) {
    const int N = static_cast<int>(pos.size());
    std::vector<Plane> planes;
    planes.reserve(N + grid.obstacles.size() + 6);

    for (const auto& obs : grid.obstacles) {
        auto sg = obs.sdf_and_grad(pos[i]);
        double dist = sg.dist - r_safe;
        if (dist > v_max * tau + 0.5) continue;
        Plane pl;
        pl.normal = sg.grad;
        double min_vn = (dist >= 0.0) ? (-dist / tau) : (-dist / dt);
        pl.point = pl.normal * min_vn;
        planes.push_back(pl);
    }
    for (int ax = 0; ax < 3; ++ax) {
        for (int dir = 0; dir < 2; ++dir) {
            double sgn = (dir == 0) ? 1.0 : -1.0;
            double dist = (dir == 0) ? (pos[i][ax] - (grid.lo[ax] + r_safe))
                                     : ((grid.hi[ax] - r_safe) - pos[i][ax]);
            if (dist > v_max * tau + 0.5) continue;
            Plane pl;
            pl.normal[ax] = sgn;
            double min_vn = (dist >= 0.0) ? (-dist / tau) : (-dist / dt);
            pl.point = pl.normal * min_vn;
            planes.push_back(pl);
        }
    }

    const double inv_tau = 1.0 / tau;
    const double inv_dt = 1.0 / dt;
    const double rad_sq = d_safe * d_safe;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        Vec3 rel_p = pos[j] - pos[i];
        Vec3 rel_v = vel[i] - vel[j];
        double dist_sq = norm2(rel_p);
        double cutoff_r = d_safe + 2.0 * v_max * tau + 0.5;
        if (dist_sq > cutoff_r * cutoff_r) continue;

        Plane pl;
        Vec3 u{};
        if (dist_sq > rad_sq) {
            Vec3 w = rel_v - rel_p * inv_tau;
            double w_len_sq = norm2(w);
            double dot1 = dot(w, rel_p);
            if (dot1 < 0.0 && dot1 * dot1 > rad_sq * w_len_sq) {
                double w_len = std::sqrt(w_len_sq);
                Vec3 unit_w = (w_len > 1e-12) ? (w / w_len) : Vec3{1.0, 0.0, 0.0};
                pl.normal = unit_w;
                u = unit_w * (d_safe * inv_tau - w_len);
            } else {
                double leg = std::sqrt(std::max(0.0, dist_sq - rad_sq));
                double dist = std::sqrt(dist_sq);
                Vec3 e_r = rel_p / dist;
                Vec3 w_perp = rel_v - e_r * dot(rel_v, e_r);
                double wp_n = norm(w_perp);
                Vec3 et;
                if (wp_n < 1e-12) {
                    Vec3 up = (std::abs(e_r.z) < 0.85) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
                    et = cross(e_r, up);
                    et = et / norm(et);
                } else {
                    et = w_perp / wp_n;
                }
                pl.normal = e_r * (-d_safe / dist) + et * (leg / dist);
                double proj = dot(rel_v, pl.normal);
                u = pl.normal * (proj < 0.0 ? -proj : 0.0);
            }
        } else {
            Vec3 w = rel_v - rel_p * inv_dt;
            double w_len = norm(w);
            if (w_len > 1e-12) {
                Vec3 unit_w = w / w_len;
                pl.normal = unit_w;
                u = unit_w * (d_safe * inv_dt - w_len);
            } else {
                Vec3 er = (dist_sq > 1e-12) ? (-rel_p / std::sqrt(dist_sq)) : Vec3{1.0, 0.0, 0.0};
                pl.normal = er;
                u = er * (d_safe * inv_dt);
            }
        }
        pl.point = vel[i] + u * 0.5;
        planes.push_back(pl);
    }

    Vec3 v_new = v_pref;
    int fail = lp3_ball(planes, v_max, v_pref, false, v_new);
    if (fail < static_cast<int>(planes.size())) lp4_fallback(planes, fail, v_max, v_new);
    return v_new;
}

}  // namespace orca3d

// Wang-Ames-Egerstedt (2017, IEEE T-RO, doi:10.1109/TRO.2017.2659727) pairwise braking barrier certificates.
inline SocpResult solve_wang_ames_cbf2017(
    const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const std::vector<Vec3>& a_nom, const std::vector<double>& am,
    double d_safe, double r_safe, const Grid3D& grid, double gamma, int power = 3
) {
    const int N = static_cast<int>(pos.size());
    std::vector<GenRow> rows;
    auto pow_h = [&](double h) { return (power == 1) ? h : (h * h * h); };

    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            Vec3 dp = pos[i] - pos[j], dv = vel[i] - vel[j];
            double d = norm(dp);
            Vec3 n = dp / std::max(d, 1e-8);
            double vr = dot(n, dv);
            double vt2 = std::max(0.0, norm2(dv) - vr * vr);
            double a_sum = am[i] + am[j];
            double gap = d - d_safe;
            double s = std::sqrt(2.0 * a_sum * std::max(gap, 0.0));
            double h = (gap < 0.0) ? (vr + std::sqrt(2.0 * a_sum * 1e-6) * (gap / 1e-6)) : (s + vr);
            if (vr >= 0.0 && gap > 0.0 && h > 0.5) continue;
            double rhs = -gamma * pow_h(h) - vt2 / std::max(d, 1e-3) - (a_sum * vr) / std::max(s, 1e-3);
            rows.push_back({{i, j}, {n, -n}, rhs});
        }
        for (const auto& obs : grid.obstacles) {
            auto sg = obs.sdf_and_grad(pos[i]);
            double gap = sg.dist - r_safe;
            double vr = dot(sg.grad, vel[i]);
            if (vr >= 0.0 && gap > 0.5) continue;
            double s = std::sqrt(2.0 * am[i] * std::max(gap, 0.0));
            double h = (gap < 0.0) ? vr : (s + vr);
            rows.push_back({{i}, {sg.grad}, -gamma * pow_h(h) - (am[i] * vr) / std::max(s, 1e-3)});
        }
        for (int ax = 0; ax < 3; ++ax) {
            for (int dir = 0; dir < 2; ++dir) {
                double sgn = (dir == 0) ? 1.0 : -1.0;
                double gap = (dir == 0) ? (pos[i][ax] - (grid.lo[ax] + r_safe))
                                        : ((grid.hi[ax] - r_safe) - pos[i][ax]);
                double vr = sgn * vel[i][ax];
                if (vr >= 0.0 && gap > 0.5) continue;
                double s = std::sqrt(2.0 * am[i] * std::max(gap, 0.0));
                double h = (gap < 0.0) ? vr : (s + vr);
                Vec3 e{}; e[ax] = sgn;
                rows.push_back({{i}, {e}, -gamma * pow_h(h) - (am[i] * vr) / std::max(s, 1e-3)});
            }
        }
    }
    return solve_coupled_ball_socp_qoco(a_nom, am, rows);
}

// Xiao & Belta (2022, IEEE TAC, doi:10.1109/TAC.2021.3105491) High-Order Control Barrier Functions (HOCBF).
// Relative-degree-2 exponential barrier: ddot(h) + 2*alpha*dot(h) + alpha^2*h >= 0 (no sqrt singularity).
inline SocpResult solve_hocbf_2022(
    const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const std::vector<Vec3>& a_nom, const std::vector<double>& am,
    double d_safe, double r_safe, const Grid3D& grid, double alpha_h
) {
    const int N = static_cast<int>(pos.size());
    std::vector<GenRow> rows;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            Vec3 dp = pos[i] - pos[j], dv = vel[i] - vel[j];
            double h = norm2(dp) - d_safe * d_safe;
            double hdot = 2.0 * dot(dp, dv);
            if (h > 4.0 && hdot >= 0.0) continue;
            Vec3 c = dp * 2.0;
            double rhs = -2.0 * norm2(dv) - 2.0 * alpha_h * hdot - (alpha_h * alpha_h) * h;
            rows.push_back({{i, j}, {c, -c}, rhs});
        }
        for (const auto& obs : grid.obstacles) {
            auto sg = obs.sdf_and_grad(pos[i]);
            double h = sg.dist - r_safe;
            double hdot = dot(sg.grad, vel[i]);
            if (h > 2.5 && hdot >= 0.0) continue;
            rows.push_back({{i}, {sg.grad}, -2.0 * alpha_h * hdot - (alpha_h * alpha_h) * h});
        }
        for (int ax = 0; ax < 3; ++ax) {
            for (int dir = 0; dir < 2; ++dir) {
                double sgn = (dir == 0) ? 1.0 : -1.0;
                double h = (dir == 0) ? (pos[i][ax] - (grid.lo[ax] + r_safe))
                                      : ((grid.hi[ax] - r_safe) - pos[i][ax]);
                double hdot = sgn * vel[i][ax];
                if (h > 2.5 && hdot >= 0.0) continue;
                Vec3 e{}; e[ax] = sgn;
                rows.push_back({{i}, {e}, -2.0 * alpha_h * hdot - (alpha_h * alpha_h) * h});
            }
        }
    }
    return solve_coupled_ball_socp_qoco(a_nom, am, rows);
}

// Numerical fixed-horizon Backup-CBF (Chen, Singletary & Ames 2021, IEEE L-CSS, doi:10.1109/LCSYS.2020.3000748).
// Contrasts fixed-step Euler rollout over T_h with Una's closed-form C^{1,1} stop-curve + exact cubic/B&B SCP.
inline SocpResult solve_backup_cbf_rollout(
    const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const std::vector<Vec3>& a_nom, const std::vector<double>& am,
    double d_safe, double r_safe, double dt, const Grid3D& grid,
    double T_h = 0.80, int n_roll = 8
) {
    const int N = static_cast<int>(pos.size());
    std::vector<double> ts(n_roll + 1);
    for (int k = 0; k <= n_roll; ++k) ts[k] = T_h * k / n_roll;
    std::vector<std::vector<Vec3>> pb(N), tmp_p(N);
    std::vector<std::vector<Mat3>> Ms(N);
    for (int i = 0; i < N; ++i) {
        brk_pos_and_M(pos[i], vel[i], am[i], dt, ts, pb[i], Ms[i]);
    }
    std::vector<GenRow> rows;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            int m = 0; double dm = 1e30;
            for (int k = 0; k <= n_roll; ++k) {
                double d = norm(pb[i][k] - pb[j][k]);
                if (d < dm) { dm = d; m = k; }
            }
            if (dm > d_safe + 1.5) continue;
            Vec3 n = (pb[i][m] - pb[j][m]) / std::max(dm, 1e-8);
            rows.push_back({{i, j}, {Ms[i][m].vec_mul_left(n), -Ms[j][m].vec_mul_left(n)}, d_safe - dm});
        }
        for (const auto& obs : grid.obstacles) {
            int m = 0; double dm = 1e30; Vec3 gm{};
            for (int k = 0; k <= n_roll; ++k) {
                auto sg = obs.sdf_and_grad(pb[i][k]);
                if (sg.dist < dm) { dm = sg.dist; gm = sg.grad; m = k; }
            }
            if (dm > r_safe + 1.2) continue;
            rows.push_back({{i}, {Ms[i][m].vec_mul_left(gm)}, r_safe - dm});
        }
        for (int ax = 0; ax < 3; ++ax) {
            for (int dir = 0; dir < 2; ++dir) {
                double sgn = (dir == 0) ? 1.0 : -1.0;
                double bval = (dir == 0) ? (grid.lo[ax] + r_safe) : (grid.hi[ax] - r_safe);
                int m = 0; double hm = 1e30;
                for (int k = 0; k <= n_roll; ++k) {
                    double h = sgn * (pb[i][k][ax] - bval);
                    if (h < hm) { hm = h; m = k; }
                }
                if (hm > 1.2) continue;
                Vec3 e{}; e[ax] = sgn;
                rows.push_back({{i}, {Ms[i][m].vec_mul_left(e)}, -hm});
            }
        }
    }
    return solve_coupled_ball_socp_qoco(a_nom, am, rows);
}

// Artificial Potential Field (Khatib 1986, IJRR, doi:10.1177/027836498600500106).
inline Vec3 compute_apf_acc(
    int i, const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const Vec3& f_att, double am_i, double omega0,
    double d_safe, double r_safe, const Grid3D& grid
) {
    Vec3 f_rep{};
    auto add_rep = [&](const Vec3& grad, double clr, double d0, double eta) {
        if (clr >= d0) return;
        double c = std::max(clr, 0.05);
        double mag = std::min(2.0 * am_i, eta * (1.0 / c - 1.0 / d0) / (c * c));
        f_rep += grad * mag;
    };
    const double eta_p = 0.5 * am_i * d_safe * d_safe;
    const double eta_o = 0.8 * am_i * r_safe * r_safe;
    for (int j = 0; j < static_cast<int>(pos.size()); ++j) {
        if (j == i) continue;
        Vec3 diff = pos[i] - pos[j];
        double d = norm(diff);
        add_rep(diff / std::max(d, 1e-8), d - d_safe, 2.0 * d_safe, eta_p);
    }
    for (const auto& obs : grid.obstacles) {
        auto sg = obs.sdf_and_grad(pos[i]);
        add_rep(sg.grad, sg.dist - r_safe, 2.5 * r_safe, eta_o);
    }
    for (int ax = 0; ax < 3; ++ax) {
        Vec3 e0{}; e0[ax] = 1.0;
        add_rep(e0, pos[i][ax] - (grid.lo[ax] + r_safe), 2.5 * r_safe, eta_o);
        Vec3 e1{}; e1[ax] = -1.0;
        add_rep(e1, (grid.hi[ax] - r_safe) - pos[i][ax], 2.5 * r_safe, eta_o);
    }
    return clip_ball(f_att + f_rep - vel[i] * (2.0 * omega0), am_i);
}

// Olfati-Saber (2006, IEEE TAC, doi:10.1109/TAC.2005.864190) Flocking Algorithm 2 (alpha/beta/gamma agents).
inline Vec3 compute_olfati_saber_acc(
    int i, const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
    const Vec3& p_ref, const Vec3& v_ref, double am_i, double omega0,
    double d_safe, double r_safe, const Grid3D& grid, bool use_nav_vec = false, const Vec3& nav_dir = Vec3{}
) {
    constexpr double EPS = 0.1;
    auto sig_norm = [&](const Vec3& z) { return (std::sqrt(1.0 + EPS * norm2(z)) - 1.0) / EPS; };
    auto sig_grad = [&](const Vec3& z) { return z / std::sqrt(1.0 + EPS * norm2(z)); };
    auto bump = [&](double z, double h = 0.2) {
        if (z < 0.0) return 0.0;
        if (z < h) return 1.0;
        if (z <= 1.0) return 0.5 * (1.0 + std::cos(3.14159265358979323846 * (z - h) / (1.0 - h)));
        return 0.0;
    };
    auto sig1 = [](double z) { return z / std::sqrt(1.0 + z * z); };
    const double d_lat = 1.6 * d_safe;
    const double r_int = 1.2 * d_lat;
    const double d_a = (std::sqrt(1.0 + EPS * d_lat * d_lat) - 1.0) / EPS;
    const double r_a = (std::sqrt(1.0 + EPS * r_int * r_int) - 1.0) / EPS;
    const double a = 5.0, b = 5.0, c_off = std::abs(a - b) / std::sqrt(4.0 * a * b);
    auto phi_a = [&](double z) {
        return bump(z / r_a, 0.2) * (0.5 * ((a + b) * sig1(z - d_a + c_off) + (a - b)));
    };
    auto phi_b = [&](double z, double d_b) {
        return bump(z / d_b, 0.2) * (sig1(z - d_b) - 1.0);
    };

    Vec3 u_alpha{}, u_beta{};
    for (int j = 0; j < static_cast<int>(pos.size()); ++j) {
        if (j == i) continue;
        Vec3 diff = pos[j] - pos[i];
        double sn = sig_norm(diff);
        if (sn >= r_a) continue;
        u_alpha += sig_grad(diff) * phi_a(sn);
        double a_ij = bump(sn / r_a, 0.2);
        u_alpha += (vel[j] - vel[i]) * (0.8 * a_ij);
    }
    const double d_b = (std::sqrt(1.0 + EPS * (2.5 * r_safe) * (2.5 * r_safe)) - 1.0) / EPS;
    auto add_beta = [&](const Vec3& q_obs, const Vec3& n_out, double dist_obs) {
        if (dist_obs > 3.0 * r_safe) return;
        Vec3 q = q_obs;
        double sn = sig_norm(q - pos[i]);
        Vec3 v_b = vel[i] - n_out * dot(vel[i], n_out);  // tangential projection (beta-agent)
        u_beta += sig_grad(q - pos[i]) * (2.0 * phi_b(sn, d_b));
        u_beta += (v_b - vel[i]) * (1.5 * bump(sn / d_b, 0.2));
    };
    for (const auto& obs : grid.obstacles) {
        auto sg = obs.sdf_and_grad(pos[i]);
        add_beta(pos[i] - sg.grad * sg.dist, sg.grad, sg.dist - r_safe);
    }
    for (int ax = 0; ax < 3; ++ax) {
        double d0 = pos[i][ax] - grid.lo[ax];
        Vec3 e0{}; e0[ax] = 1.0;
        add_beta(pos[i] - e0 * d0, e0, d0 - r_safe);
        double d1 = grid.hi[ax] - pos[i][ax];
        Vec3 e1{}; e1[ax] = -1.0;
        add_beta(pos[i] - e1 * d1, e1, d1 - r_safe);
    }
    Vec3 u_gamma = use_nav_vec
                       ? (nav_dir - vel[i] * (2.0 * omega0))
                       : ((p_ref - pos[i]) * (omega0 * omega0 * 1.5) + (v_ref - vel[i]) * (2.0 * omega0));
    return clip_ball(u_alpha + u_beta + u_gamma, am_i);
}

// Spectral Multiscale Ergodic Control (Mathew & Mezic 2011, Physica D, doi:10.1016/j.physd.2010.10.010).
struct Smc3D {
    int K = 8;
    int n_modes = 0;
    Vec3 lo{}, L{};
    std::vector<double> Lambda, hk_inv, phi_k, c_avg;
    double Z_mem = 0.0;
    bool initialized = false;

    void init(const Grid3D& grid, const std::vector<double>& phi_free, int K_in = 8) {
        K = K_in;
        lo = grid.lo;
        L = grid.hi - grid.lo;
        const int M = K + 1;
        n_modes = M * M * M;
        Lambda.resize(n_modes); hk_inv.resize(n_modes);
        phi_k.assign(n_modes, 0.0);
        c_avg.assign(n_modes, 0.0);
        Z_mem = 0.0; initialized = false;

        auto norm_1d = [&](int k, double len) { return (k == 0) ? std::sqrt(len) : std::sqrt(0.5 * len); };
        int idx = 0;
        for (int i = 0; i <= K; ++i)
            for (int j = 0; j <= K; ++j)
                for (int k = 0; k <= K; ++k, ++idx) {
                    double k2 = static_cast<double>(i * i + j * j + k * k);
                    Lambda[idx] = 1.0 / ((1.0 + k2) * (1.0 + k2));
                    hk_inv[idx] = 1.0 / (norm_1d(i, L.x) * norm_1d(j, L.y) * norm_1d(k, L.z));
                }
        std::vector<double> cx(M), cy(M), cz(M);
        constexpr double PI = 3.14159265358979323846;
        for (size_t q = 0; q < grid.free_pts.size(); ++q) {
            double w = phi_free[q] * grid.dV;
            if (w <= 0.0) continue;
            const Vec3& p = grid.free_pts[q];
            double ax = PI * clamp_d((p.x - lo.x) / L.x, 0.0, 1.0);
            double ay = PI * clamp_d((p.y - lo.y) / L.y, 0.0, 1.0);
            double az = PI * clamp_d((p.z - lo.z) / L.z, 0.0, 1.0);
            for (int m = 0; m <= K; ++m) { cx[m] = std::cos(m * ax); cy[m] = std::cos(m * ay); cz[m] = std::cos(m * az); }
            int id = 0;
            for (int i = 0; i <= K; ++i)
                for (int j = 0; j <= K; ++j)
                    for (int k = 0; k <= K; ++k, ++id)
                        phi_k[id] += w * hk_inv[id] * cx[i] * cy[j] * cz[k];
        }
    }

    // Updates trajectory Fourier average; lam = 0 is exact Mathew-Mezic (2011) cumulative average.
    double update_and_metric(const std::vector<Vec3>& pos, double lam = 0.0, double dt = 0.04) {
        constexpr double PI = 3.14159265358979323846;
        const int M1 = K + 1;
        std::vector<double> cx(M1), cy(M1), cz(M1), inst(n_modes, 0.0);
        for (const auto& p : pos) {
            double ax = PI * clamp_d((p.x - lo.x) / L.x, 0.0, 1.0);
            double ay = PI * clamp_d((p.y - lo.y) / L.y, 0.0, 1.0);
            double az = PI * clamp_d((p.z - lo.z) / L.z, 0.0, 1.0);
            for (int m = 0; m <= K; ++m) { cx[m] = std::cos(m * ax); cy[m] = std::cos(m * ay); cz[m] = std::cos(m * az); }
            int id = 0;
            for (int i = 0; i <= K; ++i)
                for (int j = 0; j <= K; ++j)
                    for (int k = 0; k <= K; ++k, ++id)
                        inst[id] += hk_inv[id] * cx[i] * cy[j] * cz[k];
        }
        double inv_n = 1.0 / std::max<size_t>(pos.size(), 1);
        for (double& v : inst) v *= inv_n;

        if (!initialized) {
            c_avg = inst;
            Z_mem = (lam <= 0.0) ? dt : ((1.0 - std::exp(-lam * dt)) / lam);
            initialized = true;
        } else {
            double eta = 1.0;
            if (lam <= 0.0) {
                Z_mem += dt;
                eta = dt / Z_mem;
            } else {
                double e = std::exp(-lam * dt);
                double w = (1.0 - e) / lam;
                Z_mem = Z_mem * e + w;
                eta = w / Z_mem;
            }
            for (int id = 0; id < n_modes; ++id) c_avg[id] = (1.0 - eta) * c_avg[id] + eta * inst[id];
        }
        return metric();
    }

    double metric() const {
        double e = 0.0;
        for (int id = 0; id < n_modes; ++id) {
            double diff = c_avg[id] - phi_k[id];
            e += Lambda[id] * diff * diff;
        }
        return e;
    }

    Vec3 compute_B(const Vec3& p) const {
        constexpr double PI = 3.14159265358979323846;
        const int M1 = K + 1;
        std::vector<double> cx(M1), cy(M1), cz(M1), sx(M1), sy(M1), sz(M1);
        double ax = PI * clamp_d((p.x - lo.x) / L.x, 0.0, 1.0);
        double ay = PI * clamp_d((p.y - lo.y) / L.y, 0.0, 1.0);
        double az = PI * clamp_d((p.z - lo.z) / L.z, 0.0, 1.0);
        for (int m = 0; m <= K; ++m) {
            cx[m] = std::cos(m * ax); sx[m] = -m * (PI / L.x) * std::sin(m * ax);
            cy[m] = std::cos(m * ay); sy[m] = -m * (PI / L.y) * std::sin(m * ay);
            cz[m] = std::cos(m * az); sz[m] = -m * (PI / L.z) * std::sin(m * az);
        }
        Vec3 B{};
        int id = 0;
        for (int i = 0; i <= K; ++i)
            for (int j = 0; j <= K; ++j)
                for (int k = 0; k <= K; ++k, ++id) {
                    double w = Lambda[id] * (c_avg[id] - phi_k[id]) * hk_inv[id];
                    B.x += w * sx[i] * cy[j] * cz[k];
                    B.y += w * cx[i] * sy[j] * cz[k];
                    B.z += w * cx[i] * cy[j] * sz[k];
                }
        return B;
    }
};

// HEDAC (Ivic, Crnkovic & Mezic 2017, IEEE Trans. Cybern., doi:10.1109/TCYB.2016.2634400).
// Screened Poisson / stationary heat equation: (-alpha * Laplacian + I) u = s, s = max(phi - c, 0)^2, d_n u = 0.
inline void solve_hedac_pde(const Grid3D& grid, double alpha_diff,
                            const std::vector<double>& source, std::vector<double>& u) {
    const int n = grid.n_free;
    if (static_cast<int>(u.size()) != n) u.assign(n, 0.0);
    // Matrix A = alpha_diff * L + I (strictly SPD, well-conditioned!)
    auto matvec = [&](const std::vector<double>& x, std::vector<double>& y) {
        y.resize(n);
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int idx = grid.row_ptr[i]; idx < grid.row_ptr[i + 1]; ++idx) {
                s += grid.vals[idx] * x[grid.col_idx[idx]];
            }
            // Note: grid.vals includes 1e-8 gauge pin on diag, negligible vs 1.0
            y[i] = alpha_diff * s + x[i];
        }
    };
    std::vector<double> inv_d(n);
    for (int i = 0; i < n; ++i) {
        double diag = 1.0;
        for (int idx = grid.row_ptr[i]; idx < grid.row_ptr[i + 1]; ++idx) {
            if (grid.col_idx[idx] == i) { diag = alpha_diff * grid.vals[idx] + 1.0; break; }
        }
        inv_d[i] = 1.0 / std::max(diag, 1e-12);
    }
    std::vector<double> r(n), z(n), p(n), Ap(n);
    matvec(u, Ap);
    double rz = 0.0, bnorm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        r[i] = source[i] - Ap[i];
        z[i] = r[i] * inv_d[i];
        p[i] = z[i];
        rz += r[i] * z[i];
        bnorm2 += source[i] * source[i];
    }
    double tol2 = std::max(1e-14, 1e-8 * bnorm2);
    for (int it = 0; it < 200; ++it) {
        double r2 = 0.0;
        for (double v : r) r2 += v * v;
        if (r2 <= tol2) break;
        matvec(p, Ap);
        double pAp = 0.0;
        for (int i = 0; i < n; ++i) pAp += p[i] * Ap[i];
        if (pAp <= 1e-20) break;
        double a = rz / pAp;
        double rz_new = 0.0;
        for (int i = 0; i < n; ++i) {
            u[i] += a * p[i];
            r[i] -= a * Ap[i];
            z[i] = r[i] * inv_d[i];
            rz_new += r[i] * z[i];
        }
        double beta = rz_new / std::max(rz, 1e-30);
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
}

// Density-weighted Lloyd / CVT tessellation over free voxel grid (Cortes et al., 2004, IEEE T-RA, doi:10.1109/TRA.2004.824698).
inline double compute_lloyd_centroids(
    const Grid3D& grid, const std::vector<double>& phi_free,
    const std::vector<Vec3>& pos, const std::vector<int>& group_ids,
    int g_target, std::vector<Vec3>& out_centroids
) {
    const int N = static_cast<int>(pos.size());
    std::vector<int> idx;
    for (int i = 0; i < N; ++i) if (group_ids[i] == g_target) idx.push_back(i);
    if (idx.empty()) return 0.0;
    std::vector<Vec3> num(idx.size(), Vec3{});
    std::vector<double> den(idx.size(), 0.0);
    std::vector<int> owner(grid.free_pts.size(), 0);
    for (size_t q = 0; q < grid.free_pts.size(); ++q) {
        double w = phi_free[q] * grid.dV;
        if (w <= 0.0) continue;
        const Vec3& pt = grid.free_pts[q];
        double bd = 1e30;
        int bi = 0;
        for (size_t m = 0; m < idx.size(); ++m) {
            double d2 = norm2(pt - pos[idx[m]]);
            if (d2 < bd) { bd = d2; bi = static_cast<int>(m); }
        }
        owner[q] = bi;
        num[bi] += pt * w;
        den[bi] += w;
    }
    double cost = 0.0;
    for (size_t m = 0; m < idx.size(); ++m)
        out_centroids[idx[m]] = (den[m] > 1e-12) ? (num[m] / den[m]) : pos[idx[m]];
    for (size_t q = 0; q < grid.free_pts.size(); ++q) {
        double w = phi_free[q] * grid.dV;
        if (w <= 0.0) continue;
        cost += w * norm2(grid.free_pts[q] - out_centroids[idx[owner[q]]]);
    }
    return cost;
}

// 3D cooperative extension of Strombom et al. (2014, J. R. Soc. Interface, doi:10.1098/rsif.2014.0719) shepherding.
// Switches between collecting the furthest outlier (> r_a * N_s^{2/3} from GCM) and driving behind GCM toward goal.
inline std::vector<Vec3> compute_strombom_herding_nom(
    const std::vector<Vec3>& shepherds, const std::vector<Vec3>& vel,
    const std::vector<Vec3>& sheep, const Vec3& goal,
    double a_max, double omega0, double r_a = 0.90
) {
    const int Ns = static_cast<int>(sheep.size());
    const int Nd = static_cast<int>(shepherds.size());
    Vec3 gcm{};
    for (const auto& s : sheep) gcm += s;
    gcm = gcm / static_cast<double>(std::max(Ns, 1));

    double f_N = r_a * std::pow(static_cast<double>(std::max(Ns, 1)), 2.0 / 3.0);
    int far_idx = 0; double far_d = -1.0;
    for (int i = 0; i < Ns; ++i) {
        double d = norm(sheep[i] - gcm);
        if (d > far_d) { far_d = d; far_idx = i; }
    }

    Vec3 base_tgt{}, d_hat{};
    if (far_d > f_N) {
        // Collecting mode: move behind furthest stray relative to GCM
        Vec3 out = sheep[far_idx] - gcm;
        Vec3 u = out / std::max(norm(out), 1e-6);
        base_tgt = sheep[far_idx] + u * r_a;
        d_hat = -u;
    } else {
        // Driving mode: move behind GCM along goal->GCM line
        Vec3 from_g = gcm - goal;
        double dg = norm(from_g);
        Vec3 u = (dg > 1e-6) ? (from_g / dg) : Vec3{-1.0, 0.0, 0.0};
        double d_drv = r_a * std::sqrt(static_cast<double>(std::max(Ns, 1)));
        base_tgt = gcm + u * d_drv;
        d_hat = -u;
    }

    // Cooperative multi-shepherd fan arc around anchor point so N_d=6 dogs sweep without clumping
    Vec3 anchor = (far_d > f_N) ? sheep[far_idx] : gcm;
    Vec3 rel = base_tgt - anchor;
    double rad = std::max(norm(rel), 1.0);
    Vec3 axis_back = rel / std::max(norm(rel), 1e-6);
    Vec3 up = (std::abs(axis_back.z) < 0.85) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    Vec3 e1 = cross(axis_back, up); e1 = e1 / norm(e1);
    Vec3 e2 = cross(axis_back, e1);

    std::vector<Vec3> a_nom(Nd);
    double kp = omega0 * omega0 * 3.0, kd = 2.0 * std::sqrt(kp);
    for (int i = 0; i < Nd; ++i) {
        double frac = (Nd > 1) ? (-1.0 + 2.0 * i / (Nd - 1)) : 0.0;
        double ang = frac * 0.70;  // +-40 deg arc
        double z_off = 0.25 * std::sin(2.0 * frac * 3.14159265358979323846);
        Vec3 tgt = anchor + (axis_back * std::cos(ang) + e1 * std::sin(ang)) * rad + e2 * z_off;
        a_nom[i] = clip_ball((tgt - shepherds[i]) * kp - vel[i] * kd, a_max);
    }
    return a_nom;
}

}  // namespace hg
