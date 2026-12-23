#pragma once

#include <array>
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "hg/field.hpp"
#include "hg/math3d.hpp"

namespace hg {

struct PopEvent {
    double t = 0.0;
    enum class Kind { Drop, Join } kind = Kind::Drop;
    std::vector<int> indices;
    std::vector<Vec3> new_positions;
    std::vector<int> new_group_ids;
};

struct PatrolSite {
    Vec3 center{};
    double radius = 1.0;
    double weight = 1.0;
};

struct Scenario {
    std::string name;
    Vec3 lo{-6.0, -6.0, 0.0}, hi{6.0, 6.0, 6.4};
    int nx = 24, ny = 24, nz = 12;
    std::vector<Obstacle> obstacles;
    std::vector<Vec3> init_pos;
    std::vector<int> group_ids;
    int n_groups = 1;
    double a_max = 4.5;
    std::vector<double> a_max_groups;  // optional per-group override
    double d_safe = 0.60;
    double r_safe = 0.30;
    double T = 20.0;
    double dt = 0.04;
    double r_comm_dist = 4.0;
    std::vector<Vec3> goals;  // non-empty for swap scenarios

    std::vector<PopEvent> pop_events;
    std::vector<PatrolSite> patrol_sites;
    std::vector<Vec3> sheep_init;
    Vec3 herding_goal{};
    double herding_goal_radius = 1.7;
    bool context_aware = false;

    std::function<double(int, const Vec3&, double)> phi_fn;
    std::function<void(int, const std::vector<Vec3>&, double, std::vector<double>&)> phi_batch_fn;
    std::function<double(int, double)> lam_fn;
    std::function<Vec3(int, const Vec3&, double)> flux_fn;

    double group_a_max(int g) const {
        if (g >= 0 && static_cast<size_t>(g) < a_max_groups.size()) return a_max_groups[g];
        return a_max;
    }

    void eval_phi_batch(int g, const std::vector<Vec3>& pts, double t, std::vector<double>& out) const {
        if (phi_batch_fn) {
            phi_batch_fn(g, pts, t, out);
            return;
        }
        out.resize(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) out[i] = phi_fn(g, pts[i], t);
    }
};

inline double smoothstep(double e0, double e1, double x) {
    double u = clamp_d((x - e0) / std::max(e1 - e0, 1e-9), 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

inline double gaussian_peak(const Vec3& p, const Vec3& c, double w) {
    return std::exp(-norm2(p - c) / (2.0 * w * w));
}

inline std::pair<double, Vec3> torus_density_and_flux(
    const Vec3& p, const Vec3& center, Vec3 normal, double radius, double tube_w, double swirl
) {
    normal = normal / norm(normal);
    Vec3 rel = p - center;
    double z_loc = dot(rel, normal);
    Vec3 proj = rel - normal * z_loc;
    double r_loc = norm(proj);
    double d2 = (r_loc - radius) * (r_loc - radius) + z_loc * z_loc;
    double phi = std::exp(-d2 / (2.0 * tube_w * tube_w));
    Vec3 tang = cross(normal, proj);
    double tn = std::max(norm(tang), 1e-6);
    double gate = std::exp(-d2 / (2.0 * (2.2 * tube_w) * (2.2 * tube_w)));
    Vec3 flux = tang * (swirl * gate / tn);
    return {phi, flux};
}

inline Scenario make_narrow_passage(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "narrow_passage";
    s.nx = nx; s.ny = ny; s.nz = nz;
    s.obstacles = {
        Obstacle::make_box({-0.45, -6.0, 0.0}, {0.45, -1.05, 6.4}, 0.12),
        Obstacle::make_box({-0.45, 1.05, 0.0}, {0.45, 6.0, 6.4}, 0.12),
        Obstacle::make_box({-0.45, -1.05, 4.35}, {0.45, 1.05, 6.4}, 0.12),
    };
    // Deterministic mt19937_64(7) jitter matching uniform bounds ([-0.1,0.1], [-0.15,0.15]).
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u01(-0.1, 0.1), u15(-0.15, 0.15);
    const int N = 14;
    s.init_pos.resize(N);
    s.group_ids.assign(N, 0);
    std::vector<double> ys(7);
    for (int j = 0; j < 7; ++j) ys[j] = -3.6 + j * (7.2 / 6.0);
    double xs[2] = {-4.0, -2.5};
    for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 7; ++iy)
            s.init_pos[ix * 7 + iy] = {xs[ix] + u01(rng), ys[iy] + u01(rng), 0.0};
    for (int k = 0; k < N; ++k) {
        double arg = k * (3.1 / (N - 1));
        s.init_pos[k].z = 2.1 + 0.5 * std::sin(arg) + u15(rng);
    }
    Vec3 n = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, -35.0 * M_PI / 180.0) * Vec3{1.0, 0.0, 0.0};
    Vec3 center{3.35, 0.0, 2.75};
    s.phi_fn = [n, center](int, const Vec3& p, double) {
        return torus_density_and_flux(p, center, n, 1.85, 0.45, 0.0).first + 1e-4;
    };
    s.lam_fn = [](int, double) { return 80.0; };
    s.flux_fn = [n, center](int, const Vec3& p, double) {
        return torus_density_and_flux(p, center, n, 1.85, 0.48, 0.85).second;
    };
    s.a_max = 4.5; s.d_safe = 0.60; s.r_safe = 0.30; s.T = 20.0; s.dt = 0.04; s.r_comm_dist = 4.0;
    return s;
}

inline Scenario make_maze_3d(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "maze_3d";
    s.nx = nx; s.ny = ny; s.nz = nz;
    s.obstacles = {
        Obstacle::make_box({-2.35, -6.0, 0.0}, {-1.65, 1.8, 6.4}, 0.10),
        Obstacle::make_box({1.55, -1.8, 0.0}, {2.25, 6.0, 6.4}, 0.10),
        Obstacle::make_box({1.55, -6.0, 0.0}, {2.25, -1.8, 2.7}, 0.10),
    };
    for (int ix = 0; ix < 3; ++ix) {
        double x = -5.0 + ix * 0.9;
        for (int iy = 0; iy < 4; ++iy) {
            double y = -4.2 + iy * 1.0;
            s.init_pos.push_back({x, y, 1.4});
        }
    }
    s.group_ids.assign(s.init_pos.size(), 0);
    Vec3 c{4.15, 2.2, 4.1};
    s.phi_fn = [c](int, const Vec3& p, double) {
        double d = norm(p - c);
        return std::exp(-((d - 1.35) * (d - 1.35)) / (2.0 * 0.48 * 0.48)) + 1e-4;
    };
    s.lam_fn = [](int, double) { return 80.0; };
    s.flux_fn = [](int, const Vec3&, double) { return Vec3{}; };
    s.a_max = 4.5; s.d_safe = 0.58; s.r_safe = 0.28; s.T = 28.0; s.dt = 0.04; s.r_comm_dist = 4.5;
    return s;
}

inline Scenario make_swap(
    const std::string& name, int N, double R, double deg, Vec3 rot_ax, double a_max, double r_gate, bool with_curl = true
) {
    Scenario s;
    s.name = name;
    s.nx = 18; s.ny = 18; s.nz = 10;
    s.n_groups = N;
    s.a_max = a_max; s.d_safe = 0.72; s.r_safe = 0.30; s.T = 16.0; s.dt = 0.04; s.r_comm_dist = 4.0;
    Vec3 center{0.0, 0.0, 3.2};
    Mat3 rot = Mat3::rot_axis_angle(rot_ax, deg * M_PI / 180.0);
    Vec3 axis = rot * Vec3{0.0, 0.0, 1.0};
    s.init_pos.resize(N);
    s.goals.resize(N);
    s.group_ids.resize(N);
    for (int i = 0; i < N; ++i) {
        double ang = 2.0 * M_PI * i / N;
        Vec3 loc{R * std::cos(ang), R * std::sin(ang), 0.0};
        Vec3 off = rot * loc;
        s.init_pos[i] = center + off;
        s.goals[i] = center - off;
        s.group_ids[i] = i;
    }
    auto goals = s.goals;
    s.phi_fn = [goals](int g, const Vec3& p, double) {
        return gaussian_peak(p, goals[g], 0.55) + 1e-4;
    };
    s.lam_fn = [](int, double) { return 80.0; };
    if (with_curl) {
        s.flux_fn = [goals, axis, center, r_gate](int g, const Vec3& p, double) {
            Vec3 rel = p - center;
            Vec3 tang = cross(axis, rel);
            double tn = std::max(norm(tang), 1e-6);
            double dg = norm(p - goals[g]);
            double rr = norm(rel);
            double gate = std::exp(-(rr / r_gate) * (rr / r_gate)) * std::tanh(dg / 0.8);
            return tang * (gate / tn);
        };
    } else {
        s.flux_fn = [](int, const Vec3&, double) { return Vec3{}; };
    }
    return s;
}

inline Scenario make_antipodal_swap_curl() {
    return make_swap("antipodal_swap_curl", 12, 3.8, 18.0, {1.0, 0.3, 0.0}, 4.5, 3.2, true);
}

inline Scenario make_antipodal_swap_nocurl() {
    return make_swap("antipodal_swap_nocurl", 12, 3.8, 18.0, {1.0, 0.3, 0.0}, 4.5, 3.2, false);
}

inline Scenario make_crossing_14() {
    return make_swap("crossing_14_a3.2", 14, 4.1, 16.0, {1.0, 0.25, 0.0}, 3.2, 3.4, true);
}

inline Scenario make_persistent_patrol(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "persistent_patrol";
    s.nx = nx; s.ny = ny; s.nz = nz;
    s.obstacles = {Obstacle::make_box({-0.4, -2.5, 0.0}, {0.4, 2.5, 4.2}, 0.12)};
    s.patrol_sites = {
        {{-3.4, 2.8, 3.3}, 1.05, 0.50},
        {{3.5, 2.2, 2.4}, 1.05, 0.30},
        {{0.4, -3.7, 3.8}, 1.05, 0.20},
    };
    const int N = 5;
    s.init_pos.resize(N);
    for (int i = 0; i < N; ++i) s.init_pos[i] = {-2.4 + i * (4.8 / (N - 1)), -4.6, 2.2};
    s.group_ids.assign(N, 0);
    auto sites = s.patrol_sites;
    s.phi_fn = [sites](int, const Vec3& p, double) {
        double v = 0.02;
        for (const auto& st : sites) v += st.weight * gaussian_peak(p, st.center, st.radius);
        return v;
    };
    s.lam_fn = [](int, double) { return 0.25; };
    s.flux_fn = [](int, const Vec3&, double) { return Vec3{}; };
    s.a_max = 4.5; s.d_safe = 0.68; s.r_safe = 0.30; s.T = 36.0; s.dt = 0.04;
    return s;
}

inline Vec3 grand_choreography_target_pos(double t, bool smooth_moving_ring = true) {
    double raw = std::max(0.0, t - 20.5);
    double u = raw;
    if (smooth_moving_ring) {
        // C^1 smoothstep velocity ramp over 1.5 s (speed_scale = 0.65 -> max 1.58 m/s = 45% v_term,
        // max 1.00 m/s^2 = 20% a_max; removes the Dirac-delta jump at t = 20.5 s).
        constexpr double speed_scale = 0.65;
        constexpr double t_ramp = 1.5;
        if (raw < t_ramp) {
            double x = raw / t_ramp;
            u = speed_scale * t_ramp * (x * x * x - 0.5 * x * x * x * x);
        } else {
            u = speed_scale * (raw - 0.5 * t_ramp);
        }
    }
    return {2.2 * std::sin(0.55 * u), 1.9 * std::sin(1.1 * u), 3.1 + 0.5 * std::cos(0.7 * u)};
}

inline Scenario make_grand_choreography(int nx = 24, int ny = 24, int nz = 12, bool smooth_moving_ring = true) {
    Scenario s;
    s.name = "grand_choreography";
    s.nx = nx; s.ny = ny; s.nz = nz;
    std::mt19937_64 rng(2027);
    std::uniform_real_distribution<double> u15(-0.15, 0.15), uz(0.0, 0.45);
    const int N = 18;
    s.init_pos.resize(N);
    for (int iy = 0; iy < 3; ++iy) {
        double y = -1.6 + iy * (3.2 / 2.0);
        for (int ix = 0; ix < 6; ++ix) {
            double x = -2.5 + ix * (5.0 / 5.0);
            s.init_pos[iy * 6 + ix] = {x + u15(rng), y + u15(rng), 0.75 + uz(rng)};
        }
    }
    s.group_ids.assign(N, 0);

    Vec3 n1 = Mat3::rot_axis_angle({1.0, 0.4, 0.0}, 24.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 nL = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, 32.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 nR = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, -32.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};

    auto target_pos = [smooth_moving_ring](double t) -> Vec3 {
        return grand_choreography_target_pos(t, smooth_moving_ring);
    };
    auto weights = [](double t) {
        double w12 = smoothstep(6.2, 8.2, t);
        double w23 = smoothstep(13.2, 15.0, t);
        double w34 = smoothstep(19.8, 21.8, t);
        return std::array<double, 4>{1.0 - w12, w12 * (1.0 - w23), w23 * (1.0 - w34), w34};
    };

    s.phi_batch_fn = [n1, nL, nR, target_pos, weights](int, const std::vector<Vec3>& pts, double t, std::vector<double>& out) {
        const size_t M = pts.size();
        out.assign(M, 0.0);
        auto [w1, w2, w3, w4] = weights(t);
        std::vector<double> tmp(M);
        if (w1 > 1e-4) {
            double mean = 0.0;
            for (size_t i = 0; i < M; ++i) {
                tmp[i] = torus_density_and_flux(pts[i], {0.0, 0.0, 3.2}, n1, 3.3, 0.52, 0.0).first;
                mean += tmp[i];
            }
            double inv = w1 / std::max(mean / M, 1e-9);
            for (size_t i = 0; i < M; ++i) out[i] += tmp[i] * inv;
        }
        if (w2 > 1e-4) {
            double mean = 0.0;
            for (size_t i = 0; i < M; ++i) {
                double pL = torus_density_and_flux(pts[i], {-2.95, -0.5, 3.3}, nL, 1.95, 0.48, 0.0).first;
                double pR = torus_density_and_flux(pts[i], {2.95, 0.5, 3.1}, nR, 1.95, 0.48, 0.0).first;
                tmp[i] = 0.5 * (pL + pR);
                mean += tmp[i];
            }
            double inv = w2 / std::max(mean / M, 1e-9);
            for (size_t i = 0; i < M; ++i) out[i] += tmp[i] * inv;
        }
        if (w3 > 1e-4) {
            for (size_t i = 0; i < M; ++i) out[i] += w3;
        }
        if (w4 > 1e-4) {
            Vec3 cT = target_pos(t);
            Vec3 nT = Mat3::rot_axis_angle({0.3, 1.0, 0.0}, (20.0 * M_PI / 180.0) * std::sin(0.6 * t)) * Vec3{0.0, 0.0, 1.0};
            double mean = 0.0;
            for (size_t i = 0; i < M; ++i) {
                tmp[i] = torus_density_and_flux(pts[i], cT, nT, 2.25, 0.48, 0.0).first;
                mean += tmp[i];
            }
            double inv = w4 / std::max(mean / M, 1e-9);
            for (size_t i = 0; i < M; ++i) out[i] += tmp[i] * inv;
        }
        for (double& v : out) v += 1e-4;
    };
    s.phi_fn = [](int, const Vec3&, double) { return 1.0; };
    s.lam_fn = [weights](int, double t) {
        double w3 = weights(t)[2];
        double lam = 80.0 * (1.0 - w3);
        return lam < 0.15 ? 0.0 : lam;
    };
    s.flux_fn = [n1, nL, nR, target_pos, weights](int, const Vec3& p, double t) {
        auto [w1, w2, w3, w4] = weights(t);
        (void)w3;
        Vec3 out{};
        if (w1 > 1e-4) out += torus_density_and_flux(p, {0.0, 0.0, 3.2}, n1, 3.3, 0.55, 1.15).second * w1;
        if (w2 > 1e-4) {
            Vec3 fL = torus_density_and_flux(p, {-2.95, -0.5, 3.3}, nL, 1.95, 0.50, 1.35).second;
            Vec3 fR = torus_density_and_flux(p, {2.95, 0.5, 3.1}, nR, 1.95, 0.50, -1.35).second;
            out += (fL + fR) * w2;
        }
        if (w4 > 1e-4) {
            Vec3 cT = target_pos(t);
            Vec3 nT = Mat3::rot_axis_angle({0.3, 1.0, 0.0}, (20.0 * M_PI / 180.0) * std::sin(0.6 * t)) * Vec3{0.0, 0.0, 1.0};
            out += torus_density_and_flux(p, cT, nT, 2.25, 0.50, 1.55).second * w4;
        }
        return out;
    };
    s.a_max = 5.0; s.d_safe = 0.65; s.r_safe = 0.30; s.T = 28.0; s.dt = 0.04;
    return s;
}

inline Scenario make_ergodic_search(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "ergodic_search";
    s.nx = nx; s.ny = ny; s.nz = nz;
    s.obstacles = {
        Obstacle::make_cylinder(-2.55, -2.35, 0.85, 0.0, 6.4),
        Obstacle::make_cylinder(2.55, 2.35, 0.85, 0.0, 6.4),
    };
    const int N = 12;
    s.init_pos.resize(N);
    for (int i = 0; i < N; ++i) {
        double ang = 2.0 * M_PI * i / N;
        s.init_pos[i] = {1.60 * std::cos(ang), 1.60 * std::sin(ang), 1.2 + 0.2 * std::sin(3.0 * ang)};
    }
    s.group_ids.assign(N, 0);
    Vec3 c1{-3.3, 3.1, 4.1}, c2{3.3, -3.1, 2.3};
    s.phi_fn = [c1, c2](int, const Vec3& p, double) {
        return 0.14 + gaussian_peak(p, c1, 1.35) + gaussian_peak(p, c2, 1.35);
    };
    s.lam_fn = [](int, double) { return 0.0; };
    s.flux_fn = [](int, const Vec3&, double) { return Vec3{}; };
    s.a_max = 4.5; s.d_safe = 0.68; s.r_safe = 0.30; s.T = 20.0; s.dt = 0.04; s.r_comm_dist = 2.5;
    return s;
}

inline Scenario make_heterogeneous_dual(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "heterogeneous_dual";
    s.nx = nx; s.ny = ny; s.nz = nz;
    s.obstacles = {
        Obstacle::make_cylinder(-2.8, 2.4, 0.80, 0.0, 6.4),
        Obstacle::make_cylinder(2.8, -2.4, 0.80, 0.0, 6.4),
    };
    for (int i = 0; i < 8; ++i) {
        double ang = 2.0 * M_PI * i / 8.0;
        s.init_pos.push_back({1.8 * std::cos(ang), 1.8 * std::sin(ang), 1.3});
        s.group_ids.push_back(0);
    }
    for (int i = 0; i < 6; ++i) {
        double ang = 2.0 * M_PI * i / 6.0;
        s.init_pos.push_back({3.4 * std::cos(ang), 3.4 * std::sin(ang), 3.8});
        s.group_ids.push_back(1);
    }
    s.n_groups = 2;
    s.a_max = 4.5;
    s.a_max_groups = {4.5, 2.5};
    auto target_pos = [](double t) -> Vec3 {
        return {2.7 * std::sin(0.38 * t), 2.1 * std::sin(0.76 * t), 3.1 + 0.8 * std::cos(0.45 * t)};
    };
    s.phi_fn = [target_pos](int g, const Vec3& p, double t) {
        if (g == 0) return 1.0;
        Vec3 c = target_pos(t);
        Vec3 n = Mat3::rot_axis_angle({0.4, 1.0, 0.0}, (25.0 * M_PI / 180.0) * std::sin(0.5 * t)) * Vec3{0.0, 0.0, 1.0};
        return torus_density_and_flux(p, c, n, 1.95, 0.48, 0.0).first + 1e-4;
    };
    s.lam_fn = [](int g, double) { return g == 0 ? 0.0 : 60.0; };
    s.flux_fn = [target_pos](int g, const Vec3& p, double t) {
        if (g == 0) return Vec3{};
        Vec3 c = target_pos(t);
        Vec3 n = Mat3::rot_axis_angle({0.4, 1.0, 0.0}, (25.0 * M_PI / 180.0) * std::sin(0.5 * t)) * Vec3{0.0, 0.0, 1.0};
        return torus_density_and_flux(p, c, n, 1.95, 0.52, 1.3).second;
    };
    s.d_safe = 0.66; s.r_safe = 0.30; s.T = 22.0; s.dt = 0.04;
    return s;
}

inline Scenario make_herding_3d(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "herding_3d";
    s.nx = nx; s.ny = ny; s.nz = nz;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-0.85, 0.85);
    s.herding_goal = {3.6, 3.0, 2.8};
    s.herding_goal_radius = 1.7;
    s.context_aware = true;
    s.sheep_init.resize(10);
    for (int i = 0; i < 10; ++i) {
        s.sheep_init[i] = {
            -1.2 + u(rng),
            -1.0 + u(rng),
            clamp_d(2.5 + u(rng), 1.7, 3.5),
        };
    }
    const int N = 6;
    s.init_pos.resize(N);
    for (int i = 0; i < N; ++i) {
        double ang = 2.0 * M_PI * i / N;
        s.init_pos[i] = {-3.8 + 0.95 * std::cos(ang), -3.2 + 0.95 * std::sin(ang), 2.5 + 0.4 * std::cos(2.0 * ang)};
    }
    s.group_ids.assign(N, 0);
    s.phi_fn = [](int, const Vec3&, double) { return 1.0; };
    s.lam_fn = [](int, double) { return 80.0; };
    s.flux_fn = [](int, const Vec3&, double) { return Vec3{}; };
    s.a_max = 4.5; s.d_safe = 0.62; s.r_safe = 0.30; s.T = 26.0; s.dt = 0.04;
    return s;
}

inline Scenario make_dropout_join(int nx = 24, int ny = 24, int nz = 12) {
    Scenario s;
    s.name = "dropout_join";
    s.nx = nx; s.ny = ny; s.nz = nz;
    const int N = 14;
    s.init_pos.resize(N);
    for (int i = 0; i < N; ++i) {
        double ang = 2.0 * M_PI * i / N;
        s.init_pos[i] = {3.2 * std::cos(ang), 3.2 * std::sin(ang), 3.2 + 0.3 * std::cos(2.0 * ang)};
    }
    s.group_ids.assign(N, 0);
    Vec3 n1 = Mat3::rot_axis_angle({1.0, 0.25, 0.0}, 22.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    s.phi_fn = [n1](int, const Vec3& p, double) {
        return torus_density_and_flux(p, {0.0, 0.0, 3.2}, n1, 3.25, 0.48, 0.0).first + 1e-4;
    };
    s.lam_fn = [](int, double) { return 80.0; };
    s.flux_fn = [n1](int, const Vec3& p, double) {
        return torus_density_and_flux(p, {0.0, 0.0, 3.2}, n1, 3.25, 0.52, 0.75).second;
    };
    PopEvent ev_drop;
    ev_drop.t = 5.5;
    ev_drop.kind = PopEvent::Kind::Drop;
    ev_drop.indices = {1, 3, 5, 7, 9, 11};
    PopEvent ev_join;
    ev_join.t = 11.0;
    ev_join.kind = PopEvent::Kind::Join;
    for (int i = 0; i < 8; ++i) {
        double ang = 2.0 * M_PI * i / 8.0;
        ev_join.new_positions.push_back({1.6 * std::cos(ang), 1.6 * std::sin(ang), 0.75});
        ev_join.new_group_ids.push_back(0);
    }
    s.pop_events = {ev_drop, ev_join};
    s.a_max = 4.5; s.d_safe = 0.65; s.r_safe = 0.30; s.T = 18.0; s.dt = 0.04;
    return s;
}

// Live herding flock physics & context-aware phi/flux (matches hg/sim.py:54-137)
inline void step_sheep(std::vector<Vec3>& sheep, const std::vector<Vec3>& shepherds, const Vec3& lo_b, const Vec3& hi_b, double dt) {
    const size_t n = sheep.size();
    Vec3 center{};
    for (const auto& p : sheep) center += p;
    center = center / static_cast<double>(n);
    Vec3 lo = lo_b + Vec3{0.65, 0.65, 0.65};
    Vec3 hi = hi_b - Vec3{0.65, 0.65, 0.65};
    std::vector<Vec3> vel(n);
    for (size_t i = 0; i < n; ++i) {
        const Vec3& p = sheep[i];
        Vec3 v = (center - p) * 0.35;
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            Vec3 diff = p - sheep[j];
            double d = norm(diff);
            if (d > 1e-6 && d < 1.15) v += diff * (1.4 * (1.15 - d) / d);
        }
        for (const auto& sh : shepherds) {
            Vec3 diff = p - sh;
            double d = norm(diff);
            if (d > 1e-6 && d < 3.0) v += diff * (4.2 * std::pow((3.0 - d) / 3.0, 1.4) / d);
        }
        for (int ax = 0; ax < 3; ++ax) {
            if (p[ax] < lo[ax] + 0.8) v[ax] += 2.5 * (lo[ax] + 0.8 - p[ax]);
            if (p[ax] > hi[ax] - 0.8) v[ax] -= 2.5 * (p[ax] - (hi[ax] - 0.8));
        }
        double vn = norm(v);
        if (vn > 1.85) v = v * (1.85 / vn);
        vel[i] = v;
    }
    for (size_t i = 0; i < n; ++i) {
        Vec3 np = sheep[i] + vel[i] * dt;
        sheep[i] = {clamp_d(np.x, lo.x, hi.x), clamp_d(np.y, lo.y, hi.y), clamp_d(np.z, lo.z, hi.z)};
    }
}

inline void herding_phi_and_flux(
    const std::vector<Vec3>& free_pts, const std::vector<Vec3>& sheep, const Vec3& goal,
    std::vector<double>& out_phi, std::vector<Vec3>& out_flux
) {
    Vec3 c{};
    for (const auto& p : sheep) c += p;
    c = c / static_cast<double>(sheep.size());
    Vec3 to_goal = goal - c;
    double dist_g = norm(to_goal);
    Vec3 d_hat = to_goal / std::max(dist_g, 1e-6);
    Vec3 up = (std::abs(d_hat.z) < 0.85) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    Vec3 e1 = cross(d_hat, up);
    e1 = e1 / norm(e1);
    Vec3 e2 = cross(d_hat, e1);
    Vec3 ax_z{0.0, 0.0, 1.0};

    const double r_arc = 2.05;
    const double w_hold = std::exp(-((dist_g / 1.55) * (dist_g / 1.55)));
    const size_t M = free_pts.size();
    out_phi.resize(M);
    out_flux.resize(M);
    for (size_t i = 0; i < M; ++i) {
        const Vec3& p = free_pts[i];
        Vec3 rel = p - c;
        double proj_d = dot(rel, d_hat);
        double rad = norm(rel);
        double cos_b = -proj_d / std::max(rad, 1e-6);
        double phi_push = std::exp(-((rad - r_arc) * (rad - r_arc)) / (2.0 * 0.45 * 0.45) -
                                   ((cos_b - 0.72) * (cos_b - 0.72)) / (2.0 * 0.36 * 0.36));

        Vec3 rel_g = p - goal;
        double rad_g = norm(rel_g);
        double phi_hold = std::exp(-((rad_g - 2.65) * (rad_g - 2.65)) / (2.0 * 0.48 * 0.48) -
                                   (rel_g.z * rel_g.z) / (2.0 * 0.9 * 0.9));
        out_phi[i] = (1.0 - w_hold) * phi_push + w_hold * phi_hold + 1e-4;

        double r_perp = std::hypot(dot(rel, e1), dot(rel, e2));
        Vec3 flux_push = cross(d_hat, rel) * (
            0.35 / std::max(r_perp, 0.4) *
            std::exp(-((rad - r_arc) * (rad - r_arc)) / (2.0 * 0.8 * 0.8)) *
            clamp_d(cos_b, 0.0, 1.0)
        );
        Vec3 tang_g = cross(ax_z, rel_g);
        Vec3 flux_hold = tang_g * (
            0.75 / std::max(norm(tang_g), 1e-6) *
            std::exp(-((rad_g - 2.65) * (rad_g - 2.65)) / (2.0 * 0.7 * 0.7))
        );
        out_flux[i] = flux_push * (1.0 - w_hold) + flux_hold * w_hold;
    }
}

}  // namespace hg
