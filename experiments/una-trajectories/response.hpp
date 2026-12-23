#pragma once
// Only included by the temporary copy of hg_film_export.cpp built by compare.py.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "hg/runner.hpp"

namespace study {
using hg::Vec3;
using std::vector;
using std::max;
using std::min;
using hg::norm;

inline bool boost = false, damp = false, speed_term = false;
inline unsigned seed = 0;

inline void configure(int argc, char** argv) {
    if (argc != 5) throw std::runtime_error("expected output, mode, variant and seed");
    const std::string variant = argv[3];
    speed_term = variant == "candidate";
    boost = speed_term || variant == "initial" || variant == "gain";
    damp = speed_term || variant == "initial" || variant == "damping";
    if (!boost && !damp && variant != "reference") throw std::runtime_error(variant);
    seed = static_cast<unsigned>(std::stoul(argv[4]));
}

inline void perturb(hg::Scenario& sc) {
    if (!seed) return;
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> offset(-0.05, 0.05);
    for (auto& p : sc.init_pos) p += Vec3{offset(generator), offset(generator), offset(generator)};
}

// Same trilinear stencil and free-corner renormalization as Grid3D::sample_vec.
inline double density(const hg::Grid3D& grid, const vector<double>& phi, const Vec3& p) {
    int i[3];
    double a[3];
    const Vec3 first{grid.xs[0], grid.ys[0], grid.zs[0]};
    const Vec3 step{grid.dx, grid.dy, grid.dz};
    const int size[] = {grid.nx, grid.ny, grid.nz};
    for (int d = 0; d < 3; ++d) {
        double x = hg::clamp_d((p[d] - first[d]) / step[d], 0.0, size[d] - 1.0 - 1e-9);
        i[d] = static_cast<int>(x);
        a[d] = x - i[d];
    }
    double sum = 0, weight = 0;
    for (int corner = 0; corner < 8; ++corner) {
        int x = corner >> 2, y = (corner >> 1) & 1, z = corner & 1;
        int id = grid.node_id[grid.flat(i[0] + x, i[1] + y, i[2] + z)];
        if (id < 0) continue;
        double w = (x ? a[0] : 1-a[0]) * (y ? a[1] : 1-a[1]) * (z ? a[2] : 1-a[2]);
        sum += w * phi[id];
        weight += w;
    }
    return weight > 1e-12 ? sum / weight : 0.0;
}

// Only the two nominal terms below change. The Poisson solve, flux, barrier,
// actuator ball, QOCO solve, applied acceleration and integration stay upstream.
inline Vec3 nominal(const hg::Grid3D& grid, const vector<Vec3>& gradient,
                    const vector<double>& phi, const Vec3& p, const Vec3& v,
                    const Vec3& flux, double a, double L, double& sat, int n) {
    Vec3 result = hg::compute_nom_vec(grid, gradient, 0.0, p, v, flux, a, L, false, sat);
    if (boost && n > 1) {
        const Vec3 f = grid.sample_vec(gradient, p) * (a * L * L);
        const double scale = min(std::sqrt(double(n)), a / max(norm(f), 1e-14));
        result += f * scale - f * sat;
    }
    if (damp) {
        const double concentration = grid.free_volume() * density(grid, phi, p);
        const double c = 2.0 * std::sqrt(a / L);
        // Dimensionless speed term vanishes for single-agent groups.
        const double motion = speed_term ? (n - 1.) * hg::norm2(v) / (a * L) : 0.;
        const double local_c = c * std::sqrt(1.0 + motion + max(concentration - 1.0, 0.0) / 8.0);
        result -= v * (local_c - c);
    }
    return result;
}

// Read-only checks. Never feed measurements or exact obstacle geometry back
// into the unknown-map nominal controller.
struct Audit {
    double pair = 1e9, obstacle = 1e9, box = 1e9, vmax = 0, amax = 0;
    double pair_lb = 1e9, obstacle_lb = 1e9, box_min = 1e9;
    double violation = 0.0, distance_deficit = 0.0;
    double obstacle_seen = 1e9, obstacle_at = 0.0;
    int obstacle_agent = -1, obstacle_index = -1;
    int calls = 0;
    vector<int> fallback;
    void sample(const vector<Vec3>& p, const vector<Vec3>& v,
                const hg::SocpResult& sol, const hg::Scenario& sc,
                const vector<hg::EdgeCons>& edges, const vector<hg::LocalCons>& local,
                int k, int steps) {
        ++calls;
        if (sol.infeasible) fallback.push_back(k);
        violation = max(violation, sol.max_viol);
        distance_deficit = max(distance_deficit, hg::eval_edges_local_viol_m(edges, local, sol.acc));
        const double dt = k < steps ? sc.dt : 0.0;
        const auto& a = sol.acc;
        for (size_t i = 0; i < p.size(); ++i) {
            if (!std::isfinite(norm(p[i]) + norm(v[i]) + norm(a[i])))
                throw std::runtime_error("non-finite trajectory");
            vmax = max(vmax, norm(v[i]));
            amax = max(amax, norm(a[i]));
            for (int d = 0; d < 3; ++d) {
                auto clearance = [&](double t) {
                    const double x = p[i][d] + t * (v[i][d] + 0.5 * t * a[i][d]);
                    return min(x - sc.lo[d], sc.hi[d] - x) - sc.r_safe;
                };
                box = min(box, clearance(0));
                box_min = min({box_min, clearance(0), clearance(dt)});
                if (a[i][d] != 0.0)
                    box_min = min(box_min, clearance(std::clamp(-v[i][d] / a[i][d], 0.0, dt)));
            }
            for (size_t index = 0; index < sc.obstacles.size(); ++index) {
                const auto& ob = sc.obstacles[index];
                const double margin = ob.sdf(p[i]) - sc.r_safe;
                obstacle = min(obstacle, margin);
                // Rounded boxes have a 1-Lipschitz SDF. Distance to closest
                // time sample is at most h/2. Retain both bound and witness.
                const double speed = max(norm(v[i]), norm(v[i] + a[i] * dt));
                if (margin - dt * speed >= obstacle_seen) continue;
                const int parts = margin - dt * speed < 0.01 ? 4096 : 64;
                const double h = dt / parts;
                for (int m = 0; m <= parts; ++m) {
                    const double t = m * h;
                    const Vec3 q = p[i] + v[i] * t + a[i] * (0.5 * t * t);
                    const double gap = ob.sdf(q) - sc.r_safe;
                    obstacle_lb = min(obstacle_lb, gap - 0.5 * h * speed);
                    if (gap < obstacle_seen) {
                        obstacle_seen = gap;
                        obstacle_at = k * sc.dt + t;
                        obstacle_agent = static_cast<int>(i);
                        obstacle_index = static_cast<int>(index);
                    }
                }
            }
            for (size_t j = 0; j < i; ++j) {
                const Vec3 r = p[i] - p[j], u = v[i] - v[j], b = a[i] - a[j];
                const double margin = norm(r) - sc.d_safe;
                pair = min(pair, margin);
                if (margin - dt * max(norm(u), norm(u + b * dt)) >= pair_lb) continue;
                // Quadratic relative position deviates from its chord by <= |b| h²/8.
                const double h = dt / 8;
                Vec3 prev = r;
                for (int m = 1; m <= 8; ++m) {
                    const double t = m * h;
                    const Vec3 curr = r + u * t + b * (0.5 * t * t);
                    const Vec3 delta = curr - prev;
                    const double denom = hg::norm2(delta);
                    const double s = denom > 0 ? std::clamp(-hg::dot(delta, prev) / denom, 0., 1.) : 0.;
                    pair_lb = min(pair_lb, norm(prev + delta * s) - sc.d_safe - norm(b) * h * h / 8.);
                    prev = curr;
                }
            }
        }
    }
    void write(const std::string& path, const hg::Scenario& sc) const {
        std::ofstream out(path + ".audit");
        if (!out) throw std::runtime_error("audit output");
        out << std::setprecision(14) << calls << ' ' << violation << ' ' << distance_deficit << ' '
            << vmax << ' ' << amax << ' ' << pair << ' ' << pair_lb << ' ' << box << ' ' << box_min
            << ' ' << obstacle << ' ' << obstacle_lb << ' ' << sc.d_safe << ' ' << sc.r_safe
            << ' ' << sc.a_max << ' ' << obstacle_seen << ' ' << obstacle_at
            << ' ' << obstacle_agent << ' ' << obstacle_index << '\n';
        for (int k : fallback) out << k << ' ';
        out << '\n';
    }
};
} // namespace study
