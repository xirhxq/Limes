#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "hg/admm.hpp"
#include "hg/connectivity.hpp"
#include "hg/field.hpp"
#include "hg/math3d.hpp"
#include "hg/scenarios.hpp"
#include "hg/socp_qoco.hpp"
#include "hg/stop_curve.hpp"

namespace hg {

struct RunOptions {
    std::string mode = "coupled_qoco";  // "coupled_qoco", "admm_cold", "admm_warm"
    bool dt2_margin = false;
    bool global_conservative = false;   // s_glob mode (Stage 8D)
    double admm_rho = 1.0;
    int admm_max_iter = 200;
    double admm_tol = 1e-4;
    double admm_alpha = 1.0;
    AdmmAdaptMode admm_adapt = AdmmAdaptMode::Edge;  // 100% local zero-global-comm residual balancing
    double r_comm_override = -1.0;      // <0 uses scenario's r_comm_dist
    int n_samples = 13;
};

struct RunResult {
    std::string suite;
    std::string scenario;
    std::string mode;
    bool dt2_margin = false;
    bool global_conservative = false;
    int calls = 0;
    int infeas = 0;
    int cap_steps = 0;
    int viol_gt1e3 = 0;
    int act_steps = 0;
    double mean_iter = 0.0;
    int max_iter_seen = 0;
    double max_viol = 0.0;        // normalized (m/s^2)
    double max_viol_m = 0.0;      // unnormalized stop-curve deficit (m)
    double max_ball_excess = 0.0; // max_i (||a_i||_2 - a_max_i)
    double d_min = 0.0;
    double d_safe = 0.0;
    double obs_min = std::numeric_limits<double>::infinity();
    double v_max = 0.0;
    double mean_s = 1.0;
    double min_s = 1.0;
    double E_init = 0.0;
    double E_final = 0.0;
    double E_min = 0.0;
    int crossed = -1;
    int N = 0;
    double t_cross_all = -1.0;
    double true_gerr = -1.0;
    std::vector<double> duty;
    double herd_d0 = -1.0, herd_d1 = -1.0;
    int herd_cap = -1, herd_total = 0;
    // Unknown maze / gossip / connectivity extras
    double discovered_pct = -1.0;
    int rebuilds = -1;
    double avg_deg = -1.0;
    int max_comps = -1;
    double mean_comps = -1.0;
    double lam2_min = -1.0;
    double lam2_final = -1.0;
    double pct_connected = -1.0;
    // Timing
    double mean_solve_us = 0.0;
    double total_wall_ms = 0.0;
    double avg_ms_per_step = 0.0;
    double rt_factor = 0.0;
};

inline Vec3 compute_nom_vec(
    const Grid3D& grid,
    const std::vector<Vec3>& grad_free,
    double g_free_max,
    const std::vector<double>& phi_free,
    const Vec3& p,
    const Vec3& v,
    const Vec3& v_flux,
    double a_max,
    double L_dom,
    bool global_conservative,
    double& out_s,
    int n_eff = 1
) {
    double omega0 = std::sqrt(a_max / L_dom);
    double c0 = 2.0 * omega0;
    double force_scale = a_max * L_dom * L_dom;
    double mult = static_cast<double>(std::max(1, n_eff));
    Vec3 f_pois = grid.sample_vec(grad_free, p) * (force_scale * mult);
    Vec3 f_drv;
    if (global_conservative) {
        double f_max = force_scale * mult * g_free_max;
        out_s = std::min(1.0, a_max / std::max(f_max, 1e-12));
        f_drv = f_pois * out_s;
    } else {
        double fn = norm(f_pois);
        out_s = (fn > a_max && fn > 1e-12) ? (a_max / fn) : 1.0;
        f_drv = f_pois * out_s;
    }
    Vec3 f_gyro{};
    if (std::abs(v_flux.x) > 1e-6 || std::abs(v_flux.y) > 1e-6 || std::abs(v_flux.z) > 1e-6) {
        double vn = norm(v);
        Vec3 vhat = (vn > 1e-4) ? (v / vn) : Vec3{};
        Vec3 flux_perp = v_flux - vhat * dot(v_flux, vhat);
        f_gyro = flux_perp * (omega0 * std::min(vn, 1.0));
    }
    double phi_p = phi_free.empty() ? 0.0 : std::max(0.0, grid.sample_scalar(phi_free, p));
    double c_loc = c0 * std::sqrt(std::max(1.0, out_s * grid.free_volume() * phi_p));
    return f_drv + f_gyro - v * c_loc;
}

inline double max_grad_norm(const std::vector<Vec3>& g) {
    double m = 0.0;
    for (const auto& v : g) m = std::max(m, norm(v));
    return m;
}

inline double eval_edges_local_viol_m(const std::vector<EdgeCons>& edges,
                                      const std::vector<LocalCons>& local_cons,
                                      const std::vector<Vec3>& acc) {
    double mv = 0.0;
    for (const auto& e : edges) {
        mv = std::max(mv, e.rhs - (dot(e.gi, acc[e.i]) - dot(e.gj, acc[e.j])));
    }
    for (size_t i = 0; i < local_cons.size(); ++i) {
        for (size_t k = 0; k < local_cons[i].rows.size(); ++k) {
            mv = std::max(mv, local_cons[i].rhs[k] - dot(local_cons[i].rows[k], acc[i]));
        }
    }
    return mv;
}

inline RunResult run_scenario_full(const Scenario& sc, const RunOptions& opt, const std::string& suite = "core") {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int n_init = static_cast<int>(sc.init_pos.size());
    int n_join = 0;
    for (const auto& ev : sc.pop_events) if (ev.kind == PopEvent::Kind::Join) n_join += static_cast<int>(ev.new_positions.size());
    const int n_cap = n_init + n_join;
    const int n_groups = sc.n_groups;
    const double sigma = 0.5 * sc.d_safe;
    const bool is_coupled = (opt.mode == "coupled_qoco");
    const bool is_warm = (opt.mode == "admm_warm");
    const bool per_agent_task = (n_groups == n_init && sc.pop_events.empty());
    const double r_comm = is_coupled ? std::numeric_limits<double>::infinity()
                                     : (opt.r_comm_override >= 0.0 ? opt.r_comm_override : sc.r_comm_dist);

    std::vector<Vec3> pos(n_cap), vel(n_cap);
    std::vector<uint8_t> active(n_cap, 0);
    std::vector<int> gids(n_cap, 0);
    for (int i = 0; i < n_init; ++i) {
        pos[i] = sc.init_pos[i];
        active[i] = 1;
        gids[i] = sc.group_ids[i];
    }
    int n_spawned = n_init;
    std::vector<uint8_t> triggered(sc.pop_events.size(), 0);

    std::vector<Vec3> sheep = sc.sheep_init;
    double herd_d0 = -1.0;
    if (!sheep.empty()) {
        double s = 0.0;
        for (const auto& sp : sheep) s += norm(sp - sc.herding_goal);
        herd_d0 = s / sheep.size();
    }
    std::vector<double> site_visits(sc.patrol_sites.size(), 0.0);

    std::vector<ForgettingMemory> g_mems(n_groups);
    std::vector<std::vector<double>> g_psi(n_groups);
    std::vector<ForgettingMemory> l_mems(n_cap);
    std::vector<std::vector<double>> l_psi(n_cap);

    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free);
    std::vector<Vec3> grad_buf, herd_flux_grid;
    std::vector<EdgeCons> edges;
    std::vector<LocalCons> local_cons;
    WarmMap warm_cache;

    double min_pair = 1e30, min_obs = 1e30, max_viol = 0.0, max_viol_m = 0.0, max_ball_ex = 0.0;
    double v_max = 0.0, t_cross_all = -1.0;
    double s_sum = 0.0, min_s = 1.0;
    int s_cnt = 0;
    double E_init = 0.0, E_final = 0.0, E_min = 1e30;
    int infeas = 0, cap_steps = 0, viol_gt1e3 = 0, act_steps = 0, max_iter_seen = 0;
    long long iter_sum = 0;
    double solve_us_sum = 0.0;
    int solve_cnt = 0;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        for (size_t ei = 0; ei < sc.pop_events.size(); ++ei) {
            const auto& ev = sc.pop_events[ei];
            if (!triggered[ei] && t >= ev.t - 1e-9) {
                triggered[ei] = 1;
                if (ev.kind == PopEvent::Kind::Drop) {
                    for (int di : ev.indices) if (di >= 0 && di < n_cap) active[di] = 0;
                } else {
                    for (size_t m = 0; m < ev.new_positions.size(); ++m) {
                        pos[n_spawned] = ev.new_positions[m];
                        vel[n_spawned] = Vec3{};
                        active[n_spawned] = 1;
                        gids[n_spawned] = ev.new_group_ids[m];
                        ++n_spawned;
                    }
                }
                warm_cache.clear();
            }
        }

        std::vector<int> act_idx;
        std::vector<Vec3> p_act, v_act;
        std::vector<int> g_act;
        std::vector<double> a_max_vec;
        for (int i = 0; i < n_cap; ++i) {
            if (!active[i]) continue;
            act_idx.push_back(i);
            p_act.push_back(pos[i]);
            v_act.push_back(vel[i]);
            g_act.push_back(gids[i]);
            a_max_vec.push_back(sc.group_a_max(gids[i]));
        }
        const int N = static_cast<int>(act_idx.size());

        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) min_pair = std::min(min_pair, norm(p_act[i] - p_act[j]));
            for (const auto& obs : grid.obstacles) min_obs = std::min(min_obs, obs.sdf(p_act[i]) - sc.r_safe);
            v_max = std::max(v_max, norm(v_act[i]));
        }
        if (!sc.patrol_sites.empty()) {
            for (size_t si = 0; si < sc.patrol_sites.size(); ++si) {
                for (int i = 0; i < N; ++i) {
                    if (norm(p_act[i] - sc.patrol_sites[si].center) <= sc.patrol_sites[si].radius * 1.35) {
                        site_visits[si] += 1.0;
                    }
                }
            }
        }
        if (t_cross_all < 0.0 && (sc.name == "narrow_passage" || sc.name == "maze_3d")) {
            double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
            int cnt = 0;
            for (int i = 0; i < N; ++i) if (p_act[i].x > thr) ++cnt;
            if (cnt == N) t_cross_all = t;
        }

        std::vector<Vec3> a_nom(N);
        double E_tot = 0.0;
        bool has_herd = (sc.context_aware && !sheep.empty());
        if (has_herd) {
            herding_phi_and_flux(grid.free_pts, sheep, sc.herding_goal, phi_buf, herd_flux_grid);
            grid.normalize_inplace(phi_buf);
        }

        if (is_coupled) {
            for (int g = 0; g < n_groups; ++g) {
                std::vector<int> idx_g;
                for (int i = 0; i < N; ++i) if (g_act[i] == g) idx_g.push_back(i);
                if (idx_g.empty()) continue;
                if (!has_herd) {
                    sc.eval_phi_batch(g, grid.free_pts, t, phi_buf);
                    grid.normalize_inplace(phi_buf);
                }
                grid.deposit_agents(p_act, idx_g, sigma, rho_buf);
                const auto& rb = g_mems[g].update(rho_buf, sc.lam_fn(g, t), sc.dt);
                for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_buf[id] - rb[id];
                grid.solve_pure_neumann_poisson(rhs_buf, g_psi[g]);
                E_tot += grid.compute_energy(phi_buf, rb, g_psi[g]);
                grid.gradient_free(g_psi[g], grad_buf);
                double gmax = opt.global_conservative ? max_grad_norm(grad_buf) : 0.0;
                double amg = sc.group_a_max(g);
                int n_grp = static_cast<int>(idx_g.size());
                for (int i : idx_g) {
                    Vec3 vf = has_herd ? grid.sample_vec(herd_flux_grid, p_act[i]) : sc.flux_fn(g, p_act[i], t);
                    double sv = 1.0;
                    a_nom[i] = compute_nom_vec(grid, grad_buf, gmax, phi_buf, p_act[i], v_act[i], vf, amg, L_dom, opt.global_conservative, sv, n_grp);
                    s_sum += sv; min_s = std::min(min_s, sv); ++s_cnt;
                }
            }
        } else {
            // Distributed Gossip memory + local PDE per agent
            std::vector<std::vector<double>> phis(n_groups, std::vector<double>(grid.n_free));
            for (int g = 0; g < n_groups; ++g) {
                if (has_herd) phis[g] = phi_buf;
                else {
                    sc.eval_phi_batch(g, grid.free_pts, t, phis[g]);
                    grid.normalize_inplace(phis[g]);
                }
            }
            for (int i = 0; i < N; ++i) {
                int aid = act_idx[i];
                int g = g_act[i];
                std::vector<int> self_idx = {i};
                grid.deposit_agents(p_act, self_idx, sigma, rho_buf);
                l_mems[aid].update(rho_buf, sc.lam_fn(g, t), sc.dt);
            }
            std::vector<int> local_cnt(N, 1);
            if (!per_agent_task) {
                std::vector<std::vector<double>> new_rbs(N, std::vector<double>(grid.n_free, 0.0));
                double rc2 = r_comm * r_comm;
                for (int i = 0; i < N; ++i) {
                    int aid = act_idx[i];
                    int g = g_act[i];
                    int cnt = 1;
                    for (int id = 0; id < grid.n_free; ++id) new_rbs[i][id] = l_mems[aid].rho_bar[id];
                    for (int j = 0; j < N; ++j) {
                        if (j == i || g_act[j] != g) continue;
                        if (norm2(p_act[i] - p_act[j]) < rc2) {
                            ++cnt;
                            int aj = act_idx[j];
                            for (int id = 0; id < grid.n_free; ++id) new_rbs[i][id] += l_mems[aj].rho_bar[id];
                        }
                    }
                    local_cnt[i] = cnt;
                    double inv = 1.0 / cnt;
                    for (double& val : new_rbs[i]) val *= inv;
                }
                for (int i = 0; i < N; ++i) l_mems[act_idx[i]].rho_bar.swap(new_rbs[i]);
            }
            for (int i = 0; i < N; ++i) {
                int aid = act_idx[i];
                int g = g_act[i];
                for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phis[g][id] - l_mems[aid].rho_bar[id];
                grid.solve_pure_neumann_poisson(rhs_buf, l_psi[aid]);
                E_tot += grid.compute_energy(phis[g], l_mems[aid].rho_bar, l_psi[aid]);
                grid.gradient_free(l_psi[aid], grad_buf);
                double gmax = opt.global_conservative ? max_grad_norm(grad_buf) : 0.0;
                Vec3 vf = has_herd ? grid.sample_vec(herd_flux_grid, p_act[i]) : sc.flux_fn(g, p_act[i], t);
                double sv = 1.0;
                a_nom[i] = compute_nom_vec(grid, grad_buf, gmax, phis[g], p_act[i], v_act[i], vf, sc.group_a_max(g), L_dom, opt.global_conservative, sv, local_cnt[i]);
                s_sum += sv; min_s = std::min(min_s, sv); ++s_cnt;
            }
        }

        double E_avg = E_tot / (is_coupled ? n_groups : std::max(N, 1));
        if (k == 0) E_init = E_avg;
        E_final = E_avg;
        E_min = std::min(E_min, E_avg);

        build_stop_curve_cons(p_act, v_act, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, grid, opt.n_samples, r_comm, opt.dt2_margin, edges, local_cons);

        std::vector<Vec3> acc;
        if (is_coupled) {
            auto gen = edges_local_to_gen(edges, local_cons);
            auto ts0 = Clock::now();
            auto sr = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);
            auto ts1 = Clock::now();
            if (!gen.empty()) {
                solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                ++solve_cnt;
            }
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
            if (sr.max_viol > 1e-3) ++viol_gt1e3;
            max_viol = std::max(max_viol, sr.max_viol);
            max_viol_m = std::max(max_viol_m, eval_edges_local_viol_m(edges, local_cons, acc));
            for (int i = 0; i < N; ++i) max_ball_ex = std::max(max_ball_ex, norm(acc[i]) - a_max_vec[i]);
        } else {
            auto ts0 = Clock::now();
            auto ar = solve_distributed_admm(
                a_nom, a_max_vec, edges, local_cons,
                is_warm ? &warm_cache : nullptr, opt.admm_rho, opt.admm_max_iter, opt.admm_tol,
                opt.admm_alpha, opt.admm_adapt
            );
            auto ts1 = Clock::now();
            if (ar.iters > 0) {
                ++act_steps;
                iter_sum += ar.iters;
                max_iter_seen = std::max(max_iter_seen, ar.iters);
                solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                ++solve_cnt;
            }
            acc = std::move(ar.acc);
            if (ar.hit_cap) ++cap_steps;
            if (ar.max_viol > 1e-3) ++viol_gt1e3;
            max_viol = std::max(max_viol, ar.max_viol);
            max_viol_m = std::max(max_viol_m, ar.max_viol_m);
            max_ball_ex = std::max(max_ball_ex, ar.max_ball_excess);
        }

        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                int aid = act_idx[i];
                Vec3 vn = v_act[i] + acc[i] * sc.dt;
                pos[aid] = p_act[i] + v_act[i] * sc.dt + acc[i] * (0.5 * sc.dt * sc.dt);
                vel[aid] = vn;
            }
            if (has_herd) step_sheep(sheep, p_act, sc.lo, sc.hi, sc.dt);
        }
    }

    auto t_end = Clock::now();
    RunResult r;
    r.suite = suite;
    r.scenario = sc.name;
    r.mode = opt.mode;
    r.dt2_margin = opt.dt2_margin;
    r.global_conservative = opt.global_conservative;
    r.calls = n_steps + 1;
    r.infeas = infeas;
    r.cap_steps = cap_steps;
    r.viol_gt1e3 = viol_gt1e3;
    r.act_steps = act_steps;
    r.mean_iter = act_steps > 0 ? static_cast<double>(iter_sum) / act_steps : 0.0;
    r.max_iter_seen = max_iter_seen;
    r.max_viol = max_viol;
    r.max_viol_m = max_viol_m;
    r.max_ball_excess = max_ball_ex;
    r.d_min = min_pair;
    r.d_safe = sc.d_safe;
    r.obs_min = (min_obs < 1e20) ? min_obs : std::numeric_limits<double>::infinity();
    r.v_max = v_max;
    r.mean_s = s_cnt > 0 ? s_sum / s_cnt : 1.0;
    r.min_s = min_s;
    r.E_init = E_init;
    r.E_final = E_final;
    r.E_min = E_min;
    r.N = n_init;
    r.t_cross_all = t_cross_all;
    if (sc.name == "narrow_passage" || sc.name == "maze_3d") {
        double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
        int cnt = 0;
        for (int i = 0; i < n_cap; ++i) if (active[i] && pos[i].x > thr) ++cnt;
        r.crossed = cnt;
    }
    if (!sc.goals.empty()) {
        double s = 0.0;
        for (int i = 0; i < n_init; ++i) s += norm(pos[i] - sc.goals[i]);
        r.true_gerr = s / n_init;
    }
    if (!sc.patrol_sites.empty()) {
        double tot = 0.0;
        for (double v : site_visits) tot += v;
        if (tot > 0.0) {
            r.duty.resize(site_visits.size());
            for (size_t i = 0; i < site_visits.size(); ++i) r.duty[i] = site_visits[i] / tot;
        }
    }
    if (!sheep.empty()) {
        r.herd_d0 = herd_d0;
        double s = 0.0;
        int cap = 0;
        for (const auto& sp : sheep) {
            double d = norm(sp - sc.herding_goal);
            s += d;
            if (d <= sc.herding_goal_radius) ++cap;
        }
        r.herd_d1 = s / sheep.size();
        r.herd_cap = cap;
        r.herd_total = static_cast<int>(sheep.size());
    }
    r.mean_solve_us = solve_cnt > 0 ? solve_us_sum / solve_cnt : 0.0;
    r.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    r.avg_ms_per_step = r.total_wall_ms / r.calls;
    r.rt_factor = (sc.T * 1000.0) / std::max(r.total_wall_ms, 1e-6);
    return r;
}

inline RunResult run_unknown_maze_cpp(double R_sens, bool use_dt2_margin) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    Scenario sc = make_maze_3d(24, 24, 12);
    sc.T = 30.0;
    Grid3D true_grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const int total = sc.nx * sc.ny * sc.nz;
    std::vector<uint8_t> true_occ(total, 0);
    int n_true_occ = 0;
    for (int id = 0; id < total; ++id) {
        if (!true_grid.free_mask[id]) { true_occ[id] = 1; ++n_true_occ; }
    }
    const bool oracle = !std::isfinite(R_sens);
    std::vector<uint8_t> known_occ(total, 0);
    if (oracle) known_occ = true_occ;
    Grid3D belief_grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, {});
    std::vector<double> psi_prev;
    ForgettingMemory mem;
    if (oracle) belief_grid.rebuild_from_occ(known_occ, psi_prev, nullptr);

    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> a_max_vec(N, sc.a_max);
    const double sigma = 0.5 * sc.d_safe;
    const double rs2 = R_sens * R_sens;

    int rebuilds = 0, infeas = 0;
    double max_viol = 0.0, max_viol_m = 0.0, min_pair = 1e30, min_obs = 1e30, E_final = 0.0;
    double solve_us_sum = 0.0;
    int solve_cnt = 0;
    std::vector<double> phi_buf, rho_buf, rhs_buf;
    std::vector<Vec3> grad_buf;
    std::vector<EdgeCons> edges;
    std::vector<LocalCons> local_cons;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        if (!oracle) {
            bool changed = false;
            for (int ix = 0; ix < sc.nx; ++ix) {
                for (int iy = 0; iy < sc.ny; ++iy) {
                    for (int iz = 0; iz < sc.nz; ++iz) {
                        int id = true_grid.flat(ix, iy, iz);
                        if (!true_occ[id] || known_occ[id]) continue;
                        Vec3 vp{true_grid.xs[ix], true_grid.ys[iy], true_grid.zs[iz]};
                        for (int i = 0; i < N; ++i) {
                            if (norm2(vp - pos[i]) <= rs2) {
                                known_occ[id] = 1;
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (changed) {
                belief_grid.rebuild_from_occ(known_occ, psi_prev, mem.initialized ? &mem.rho_bar : nullptr);
                ++rebuilds;
            }
        }
        double L_dom = belief_grid.L_dom();
        sc.eval_phi_batch(0, belief_grid.free_pts, t, phi_buf);
        belief_grid.normalize_inplace(phi_buf);
        std::vector<int> all_idx(N);
        for (int i = 0; i < N; ++i) all_idx[i] = i;
        belief_grid.deposit_agents(pos, all_idx, sigma, rho_buf);
        const auto& rb = mem.update(rho_buf, sc.lam_fn(0, t), sc.dt);
        rhs_buf.resize(belief_grid.n_free);
        for (int id = 0; id < belief_grid.n_free; ++id) rhs_buf[id] = phi_buf[id] - rb[id];
        belief_grid.solve_pure_neumann_poisson(rhs_buf, psi_prev);
        E_final = belief_grid.compute_energy(phi_buf, rb, psi_prev);
        belief_grid.gradient_free(psi_prev, grad_buf);

        std::vector<Vec3> a_nom(N);
        double sv = 1.0;
        for (int i = 0; i < N; ++i) {
            a_nom[i] = compute_nom_vec(belief_grid, grad_buf, 0.0, phi_buf, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv, N);
            for (int j = i + 1; j < N; ++j) min_pair = std::min(min_pair, norm(pos[i] - pos[j]));
            for (const auto& obs : true_grid.obstacles) min_obs = std::min(min_obs, obs.sdf(pos[i]) - sc.r_safe);
        }

        std::vector<std::vector<uint8_t>> smask;
        if (!oracle) {
            smask.assign(true_grid.obstacles.size(), std::vector<uint8_t>(N, 0));
            for (size_t oi = 0; oi < true_grid.obstacles.size(); ++oi)
                for (int i = 0; i < N; ++i)
                    smask[oi][i] = (true_grid.obstacles[oi].sdf(pos[i]) <= R_sens) ? 1 : 0;
        }
        build_stop_curve_cons(
            pos, vel, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, true_grid, 13,
            std::numeric_limits<double>::infinity(), use_dt2_margin, edges, local_cons,
            oracle ? nullptr : &smask
        );
        auto gen = edges_local_to_gen(edges, local_cons);
        auto ts0 = Clock::now();
        auto sr = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);
        auto ts1 = Clock::now();
        if (!gen.empty()) {
            solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
            ++solve_cnt;
        }
        if (sr.infeasible) ++infeas;
        max_viol = std::max(max_viol, sr.max_viol);
        max_viol_m = std::max(max_viol_m, eval_edges_local_viol_m(edges, local_cons, sr.acc));
        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + sr.acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + sr.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }

    int n_known = 0;
    for (uint8_t c : known_occ) n_known += c;
    int crossed = 0;
    for (int i = 0; i < N; ++i) if (pos[i].x > 2.3) ++crossed;
    auto t_end = Clock::now();
    RunResult r;
    r.suite = "unknown_maze";
    char tag[32];
    if (oracle) std::snprintf(tag, sizeof(tag), "oracle");
    else std::snprintf(tag, sizeof(tag), "R%.1f", R_sens);
    r.scenario = tag;
    r.mode = use_dt2_margin ? "coupled_dt2" : "coupled_qoco";
    r.dt2_margin = use_dt2_margin;
    r.calls = n_steps + 1;
    r.infeas = infeas;
    r.max_viol = max_viol;
    r.max_viol_m = max_viol_m;
    r.d_min = min_pair;
    r.d_safe = sc.d_safe;
    r.obs_min = min_obs;
    r.E_final = E_final;
    r.crossed = crossed;
    r.N = N;
    r.discovered_pct = 100.0 * n_known / std::max(n_true_occ, 1);
    r.rebuilds = rebuilds;
    r.mean_solve_us = solve_cnt > 0 ? solve_us_sum / solve_cnt : 0.0;
    r.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    r.avg_ms_per_step = r.total_wall_ms / r.calls;
    r.rt_factor = (sc.T * 1000.0) / std::max(r.total_wall_ms, 1e-6);
    return r;
}

inline RunResult run_gossip_cpp(double R_comm, bool use_dt2_margin, bool use_admm = false, bool warm = false) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    Scenario sc = make_ergodic_search(18, 18, 10);
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    const double sigma = 0.5 * sc.d_safe;
    const bool oracle = !std::isfinite(R_comm);

    std::vector<double> phi_tilde;
    sc.eval_phi_batch(0, grid.free_pts, 0.0, phi_tilde);
    grid.normalize_inplace(phi_tilde);

    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> a_max_vec(N, sc.a_max);
    ForgettingMemory g_mem;
    std::vector<double> g_psi;
    std::vector<ForgettingMemory> l_mems(N);
    std::vector<std::vector<double>> l_psi(N);
    WarmMap warm_cache;

    double E_init = 0.0, E_final = 0.0, deg_sum = 0.0, comp_sum = 0.0;
    int max_comps = 0, infeas = 0, cap_steps = 0, viol_gt1e3 = 0, act_steps = 0;
    long long iter_sum = 0;
    double max_viol = 0.0, max_viol_m = 0.0, min_pair = 1e30, min_obs = 1e30;
    double solve_us_sum = 0.0;
    int solve_cnt = 0;
    std::vector<double> rho_buf, rhs_buf(grid.n_free);
    std::vector<Vec3> grad_buf;
    std::vector<EdgeCons> edges;
    std::vector<LocalCons> local_cons;
    std::vector<int> all_idx(N);
    for (int i = 0; i < N; ++i) all_idx[i] = i;

    for (int k = 0; k <= n_steps; ++k) {
        grid.deposit_agents(pos, all_idx, sigma, rho_buf);
        const auto& rb_g = g_mem.update(rho_buf, 0.0, sc.dt);
        for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_tilde[id] - rb_g[id];
        grid.solve_pure_neumann_poisson(rhs_buf, g_psi);
        double Eg = grid.compute_energy(phi_tilde, rb_g, g_psi);
        if (k == 0) E_init = Eg;
        E_final = Eg;

        std::vector<Vec3> a_nom(N);
        double sv = 1.0;
        if (oracle) {
            deg_sum += (N - 1.0);
            comp_sum += 1.0;
            max_comps = std::max(max_comps, 1);
            grid.gradient_free(g_psi, grad_buf);
            for (int i = 0; i < N; ++i) a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_tilde, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv, N);
        } else {
            auto gs = graph_stats(pos, R_comm);
            deg_sum += gs.avg_deg;
            comp_sum += gs.n_comp;
            max_comps = std::max(max_comps, gs.n_comp);
            for (int i = 0; i < N; ++i) {
                std::vector<int> self_i = {i};
                grid.deposit_agents(pos, self_i, sigma, rho_buf);
                l_mems[i].update(rho_buf, 0.0, sc.dt);
            }
            std::vector<std::vector<double>> new_rbs(N, std::vector<double>(grid.n_free, 0.0));
            std::vector<int> local_cnt(N, 1);
            for (int i = 0; i < N; ++i) {
                int cnt = 1;
                for (int id = 0; id < grid.n_free; ++id) new_rbs[i][id] = l_mems[i].rho_bar[id];
                for (int j = 0; j < N; ++j) {
                    if (gs.adj[i][j]) {
                        ++cnt;
                        for (int id = 0; id < grid.n_free; ++id) new_rbs[i][id] += l_mems[j].rho_bar[id];
                    }
                }
                local_cnt[i] = cnt;
                double inv = 1.0 / cnt;
                for (double& v : new_rbs[i]) v *= inv;
            }
            for (int i = 0; i < N; ++i) {
                l_mems[i].rho_bar.swap(new_rbs[i]);
                for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_tilde[id] - l_mems[i].rho_bar[id];
                grid.solve_pure_neumann_poisson(rhs_buf, l_psi[i]);
                grid.gradient_free(l_psi[i], grad_buf);
                a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_tilde, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv, local_cnt[i]);
            }
        }
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) min_pair = std::min(min_pair, norm(pos[i] - pos[j]));
            for (const auto& obs : grid.obstacles) min_obs = std::min(min_obs, obs.sdf(pos[i]) - sc.r_safe);
        }

        double sc_rcomm = use_admm ? R_comm : std::numeric_limits<double>::infinity();
        build_stop_curve_cons(pos, vel, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, grid, 13, sc_rcomm, use_dt2_margin, edges, local_cons);

        std::vector<Vec3> acc;
        if (!use_admm) {
            auto gen = edges_local_to_gen(edges, local_cons);
            auto ts0 = Clock::now();
            auto sr = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);
            auto ts1 = Clock::now();
            if (!gen.empty()) {
                solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                ++solve_cnt;
            }
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
            max_viol = std::max(max_viol, sr.max_viol);
            max_viol_m = std::max(max_viol_m, eval_edges_local_viol_m(edges, local_cons, acc));
        } else {
            auto ts0 = Clock::now();
            auto ar = solve_distributed_admm(a_nom, a_max_vec, edges, local_cons, warm ? &warm_cache : nullptr, 1.0, 200, 1e-4);
            auto ts1 = Clock::now();
            if (ar.iters > 0) {
                ++act_steps;
                iter_sum += ar.iters;
                solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                ++solve_cnt;
            }
            acc = std::move(ar.acc);
            if (ar.hit_cap) ++cap_steps;
            if (ar.max_viol > 1e-3) ++viol_gt1e3;
            max_viol = std::max(max_viol, ar.max_viol);
            max_viol_m = std::max(max_viol_m, ar.max_viol_m);
        }

        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }

    auto t_end = Clock::now();
    RunResult r;
    r.suite = use_admm ? "gossip_admm" : "gossip";
    char tag[32];
    if (oracle) std::snprintf(tag, sizeof(tag), "global");
    else std::snprintf(tag, sizeof(tag), "R%.1f", R_comm);
    r.scenario = tag;
    r.mode = use_admm ? (warm ? "admm_warm" : "admm_cold") : (use_dt2_margin ? "coupled_dt2" : "coupled_qoco");
    r.dt2_margin = use_dt2_margin;
    r.calls = n_steps + 1;
    r.infeas = infeas;
    r.cap_steps = cap_steps;
    r.viol_gt1e3 = viol_gt1e3;
    r.act_steps = act_steps;
    r.mean_iter = act_steps > 0 ? static_cast<double>(iter_sum) / act_steps : 0.0;
    r.max_viol = max_viol;
    r.max_viol_m = max_viol_m;
    r.d_min = min_pair;
    r.d_safe = sc.d_safe;
    r.obs_min = min_obs;
    r.E_init = E_init;
    r.E_final = E_final;
    r.avg_deg = deg_sum / (n_steps + 1);
    r.max_comps = max_comps;
    r.mean_comps = comp_sum / (n_steps + 1);
    r.N = N;
    r.mean_solve_us = solve_cnt > 0 ? solve_us_sum / solve_cnt : 0.0;
    r.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    r.avg_ms_per_step = r.total_wall_ms / r.calls;
    r.rt_factor = (sc.T * 1000.0) / std::max(r.total_wall_ms, 1e-6);
    return r;
}

inline RunResult run_connectivity_cpp(bool use_conn, bool use_dt2_margin) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    Scenario sc = make_ergodic_search(18, 18, 10);
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const double omega0 = std::sqrt(sc.a_max / L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    const double sigma = 0.5 * sc.d_safe;
    const double r_comm = 3.8, lam2_eps = 0.35;

    std::vector<double> phi_tilde;
    sc.eval_phi_batch(0, grid.free_pts, 0.0, phi_tilde);
    grid.normalize_inplace(phi_tilde);

    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> a_max_vec(N, sc.a_max);
    ForgettingMemory mem;
    std::vector<double> psi_prev, rho_buf, rhs_buf(grid.n_free);
    std::vector<Vec3> grad_buf;
    std::vector<EdgeCons> edges;
    std::vector<LocalCons> local_cons;
    std::vector<int> all_idx(N);
    for (int i = 0; i < N; ++i) all_idx[i] = i;

    int infeas = 0, max_comps = 0, conn_steps = 0;
    double lam2_min = 1e30, lam2_final = 0.0, max_viol = 0.0, max_viol_m = 0.0, min_pair = 1e30, min_obs = 1e30, E_final = 0.0;
    double solve_us_sum = 0.0;
    int solve_cnt = 0;

    for (int k = 0; k <= n_steps; ++k) {
        grid.deposit_agents(pos, all_idx, sigma, rho_buf);
        const auto& rb = mem.update(rho_buf, 0.0, sc.dt);
        for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_tilde[id] - rb[id];
        grid.solve_pure_neumann_poisson(rhs_buf, psi_prev);
        E_final = grid.compute_energy(phi_tilde, rb, psi_prev);
        grid.gradient_free(psi_prev, grad_buf);
        std::vector<Vec3> a_nom(N);
        double sv = 1.0;
        for (int i = 0; i < N; ++i) {
            a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_tilde, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv, N);
            for (int j = i + 1; j < N; ++j) min_pair = std::min(min_pair, norm(pos[i] - pos[j]));
            for (const auto& obs : grid.obstacles) min_obs = std::min(min_obs, obs.sdf(pos[i]) - sc.r_safe);
        }

        auto [lam2, g_lam2] = smooth_lambda2_and_grad(pos, r_comm * 0.88, 0.45);
        auto gs = graph_stats(pos, r_comm);
        lam2_min = std::min(lam2_min, lam2);
        lam2_final = lam2;
        max_comps = std::max(max_comps, gs.n_comp);
        if (gs.n_comp == 1) ++conn_steps;

        build_stop_curve_cons(pos, vel, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, grid, 13,
                              std::numeric_limits<double>::infinity(), use_dt2_margin, edges, local_cons);
        auto safe_rows = edges_local_to_gen(edges, local_cons);
        auto gen = safe_rows;
        GenRow lrow;
        bool has_lrow = false;
        double gn = 0.0;
        if (use_conn) {
            double gn2 = 0.0;
            for (const auto& g : g_lam2) gn2 += norm2(g);
            gn = std::sqrt(gn2);
            if (gn > 1e-6) {
                double gv = 0.0;
                lrow.agents.reserve(N);
                lrow.coeffs.reserve(N);
                for (int i = 0; i < N; ++i) {
                    gv += dot(g_lam2[i], vel[i]);
                    lrow.agents.push_back(i);
                    lrow.coeffs.push_back(g_lam2[i]);
                }
                lrow.rhs = -2.0 * omega0 * gv - (omega0 * omega0) * (lam2 - lam2_eps);
                gen.push_back(lrow);
                has_lrow = true;
            }
        }
        auto ts0 = Clock::now();
        auto sr = solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);
        if (has_lrow && sr.infeasible) {
            // Zero-parameter safety-first soft-connectivity fallback (hess=0):
            // steer nominal minimally along normalized g_lam2 (capped at 2*sqrt(sum_i a_max_i^2))
            // and enforce collision/obstacle safety strictly hard.
            double cur = 0.0;
            for (size_t idx = 0; idx < lrow.agents.size(); ++idx)
                cur += dot(lrow.coeffs[idx], a_nom[lrow.agents[idx]]);
            double deficit = std::max(0.0, (lrow.rhs - cur) / gn);
            double am_sq = 0.0;
            for (double am : a_max_vec) am_sq += am * am;
            double shift = std::min(deficit, 2.0 * std::sqrt(am_sq));
            std::vector<Vec3> a_adj = a_nom;
            for (size_t idx = 0; idx < lrow.agents.size(); ++idx)
                a_adj[lrow.agents[idx]] += (lrow.coeffs[idx] / gn) * shift;
            sr = solve_coupled_ball_socp_qoco(a_adj, a_max_vec, safe_rows);
        }
        auto ts1 = Clock::now();
        if (!gen.empty()) {
            solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
            ++solve_cnt;
        }
        if (sr.infeasible) ++infeas;
        max_viol = std::max(max_viol, sr.max_viol);
        max_viol_m = std::max(max_viol_m, eval_edges_local_viol_m(edges, local_cons, sr.acc));

        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + sr.acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + sr.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }

    auto t_end = Clock::now();
    RunResult r;
    r.suite = "connectivity";
    r.scenario = use_conn ? "with_global_lambda2" : "no_conn_cbf";
    r.mode = use_dt2_margin ? "coupled_dt2" : "coupled_qoco";
    r.dt2_margin = use_dt2_margin;
    r.calls = n_steps + 1;
    r.infeas = infeas;
    r.max_viol = max_viol;
    r.max_viol_m = max_viol_m;
    r.d_min = min_pair;
    r.d_safe = sc.d_safe;
    r.obs_min = min_obs;
    r.E_final = E_final;
    r.lam2_min = lam2_min;
    r.lam2_final = lam2_final;
    r.max_comps = max_comps;
    r.pct_connected = 100.0 * conn_steps / (n_steps + 1);
    r.N = N;
    r.mean_solve_us = solve_cnt > 0 ? solve_us_sum / solve_cnt : 0.0;
    r.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    r.avg_ms_per_step = r.total_wall_ms / r.calls;
    r.rt_factor = (sc.T * 1000.0) / std::max(r.total_wall_ms, 1e-6);
    return r;
}

}  // namespace hg
