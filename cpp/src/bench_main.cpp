#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hg/admm.hpp"
#include "hg/field.hpp"
#include "hg/math3d.hpp"
#include "hg/runner.hpp"
#include "hg/scenarios.hpp"
#include "hg/socp_qoco.hpp"
#include "hg/stop_curve.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct BenchRow {
    std::string scenario;
    std::string mode;  // "coupled_qoco", "admm_cold", "admm_warm"
    bool dt2_margin = false;
    int calls = 0;
    int infeas = 0;
    int cap_steps = 0;
    int viol_gt1e3 = 0;
    int act_steps = 0;
    double mean_iter = 0.0;
    double max_viol = 0.0;
    double d_min = 0.0;
    double d_safe = 0.0;
    double obs_min = 0.0;
    double v_max = 0.0;
    int crossed = -1;
    int N = 0;
    double t_cross_all = -1.0;
    double true_gerr = -1.0;
    double mean_solve_us = 0.0;
    double total_wall_ms = 0.0;
    double avg_ms_per_step = 0.0;
    double sim_T = 0.0;
};

static BenchRow run_scenario(const hg::Scenario& sc, const std::string& mode, bool use_dt2_margin = false) {
    auto t_start = Clock::now();
    hg::Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    const int n_groups = sc.n_groups;
    const double sigma = 0.5 * sc.d_safe;
    const bool is_coupled = (mode == "coupled_qoco");
    const bool is_warm = (mode == "admm_warm");
    const bool per_agent_task = (n_groups == N);
    const double r_comm = is_coupled ? std::numeric_limits<double>::infinity() : sc.r_comm_dist;

    std::vector<hg::Vec3> pos = sc.init_pos;
    std::vector<hg::Vec3> vel(N, hg::Vec3{});
    std::vector<double> a_max_vec(N, sc.a_max);

    // Group state (coupled) or local agent state (distributed Gossip)
    std::vector<hg::ForgettingMemory> g_mems(n_groups);
    std::vector<std::vector<double>> g_psi(n_groups);
    std::vector<hg::ForgettingMemory> l_mems(N);
    std::vector<std::vector<double>> l_psi(N);

    std::vector<std::vector<int>> g_members(n_groups);
    for (int i = 0; i < N; ++i) g_members[sc.group_ids[i]].push_back(i);

    std::vector<std::vector<double>> phi_buf(n_groups, std::vector<double>(grid.n_free));
    std::vector<double> rho_buf(grid.n_free), rhs_buf(grid.n_free);
    std::vector<hg::Vec3> grad_buf;
    std::vector<hg::Vec3> a_nom(N);
    std::vector<hg::EdgeCons> edges;
    std::vector<hg::LocalCons> local_cons;
    hg::WarmMap warm_cache;

    double min_pair = 1e30;
    double min_obs = 1e30;
    double max_viol = 0.0;
    double v_max = 0.0;
    double t_cross_all = -1.0;
    int infeas = 0, cap_steps = 0, viol_gt1e3 = 0, act_steps = 0;
    long long iter_sum = 0;
    double solve_us_sum = 0.0;
    int solve_cnt = 0;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) min_pair = std::min(min_pair, hg::norm(pos[i] - pos[j]));
            for (const auto& obs : grid.obstacles) min_obs = std::min(min_obs, obs.sdf(pos[i]) - sc.r_safe);
        }
        if (t_cross_all < 0.0 && (sc.name == "narrow_passage" || sc.name == "maze_3d")) {
            double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
            int cnt = 0;
            for (int i = 0; i < N; ++i) if (pos[i].x > thr) ++cnt;
            if (cnt == N) t_cross_all = t;
        }

        // Evaluate normalized phi per group
        for (int g = 0; g < n_groups; ++g) {
            for (int id = 0; id < grid.n_free; ++id) phi_buf[g][id] = sc.phi_fn(g, grid.free_pts[id], t);
            grid.normalize_inplace(phi_buf[g]);
        }

        if (is_coupled) {
            for (int g = 0; g < n_groups; ++g) {
                grid.deposit_agents(pos, g_members[g], sigma, rho_buf);
                const auto& rb = g_mems[g].update(rho_buf, sc.lam_fn(g, t), sc.dt);
                for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_buf[g][id] - rb[id];
                grid.solve_pure_neumann_poisson(rhs_buf, g_psi[g]);
                grid.gradient_free(g_psi[g], grad_buf);
                int n_grp = static_cast<int>(g_members[g].size());
                for (int i : g_members[g]) {
                    double sv = 1.0;
                    a_nom[i] = hg::compute_nom_vec(grid, grad_buf, 0.0, phi_buf[g], pos[i], vel[i], sc.flux_fn(g, pos[i], t), sc.a_max, L_dom, false, sv, n_grp);
                }
            }
        } else {
            // Fully distributed Gossip memory + local PDE per agent
            for (int i = 0; i < N; ++i) {
                int g = sc.group_ids[i];
                std::vector<int> self_idx = {i};
                grid.deposit_agents(pos, self_idx, sigma, rho_buf);
                l_mems[i].update(rho_buf, sc.lam_fn(g, t), sc.dt);
            }
            std::vector<int> local_cnt(N, 1);
            if (!per_agent_task) {
                std::vector<std::vector<double>> new_rbs(N, std::vector<double>(grid.n_free, 0.0));
                double rc2 = r_comm * r_comm;
                for (int i = 0; i < N; ++i) {
                    int g = sc.group_ids[i];
                    int cnt = 1;
                    for (int id = 0; id < grid.n_free; ++id) new_rbs[i][id] = l_mems[i].rho_bar[id];
                    for (int j = 0; j < N; ++j) {
                        if (j == i || sc.group_ids[j] != g) continue;
                        if (hg::norm2(pos[i] - pos[j]) < rc2) {
                            ++cnt;
                            for (int id = 0; id < grid.n_free; ++id) new_rbs[i][id] += l_mems[j].rho_bar[id];
                        }
                    }
                    local_cnt[i] = cnt;
                    double inv = 1.0 / cnt;
                    for (double& val : new_rbs[i]) val *= inv;
                }
                for (int i = 0; i < N; ++i) l_mems[i].rho_bar.swap(new_rbs[i]);
            }
            for (int i = 0; i < N; ++i) {
                int g = sc.group_ids[i];
                for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_buf[g][id] - l_mems[i].rho_bar[id];
                grid.solve_pure_neumann_poisson(rhs_buf, l_psi[i]);
                grid.gradient_free(l_psi[i], grad_buf);
                double sv = 1.0;
                a_nom[i] = hg::compute_nom_vec(grid, grad_buf, 0.0, phi_buf[g], pos[i], vel[i], sc.flux_fn(g, pos[i], t), sc.a_max, L_dom, false, sv, local_cnt[i]);
            }
        }

        hg::build_stop_curve_cons(pos, vel, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, grid, 13, r_comm, use_dt2_margin, edges, local_cons);

        std::vector<hg::Vec3> acc;
        if (is_coupled) {
            auto gen = hg::edges_local_to_gen(edges, local_cons);
            auto ts0 = Clock::now();
            auto sr = hg::solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);
            auto ts1 = Clock::now();
            if (!gen.empty()) {
                solve_us_sum += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                ++solve_cnt;
            }
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
            if (sr.max_viol > 1e-3) ++viol_gt1e3;
            max_viol = std::max(max_viol, sr.max_viol);
        } else {
            auto ts0 = Clock::now();
            auto ar = hg::solve_distributed_admm(a_nom, a_max_vec, edges, local_cons, is_warm ? &warm_cache : nullptr, 1.0, 200, 1e-4);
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
        }

        for (int i = 0; i < N; ++i) v_max = std::max(v_max, hg::norm(vel[i]));
        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                hg::Vec3 vn = vel[i] + acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }

    auto t_end = Clock::now();
    BenchRow row;
    row.scenario = sc.name;
    row.mode = mode;
    row.dt2_margin = use_dt2_margin;
    row.calls = n_steps + 1;
    row.infeas = infeas;
    row.cap_steps = cap_steps;
    row.viol_gt1e3 = viol_gt1e3;
    row.act_steps = act_steps;
    row.mean_iter = act_steps > 0 ? (static_cast<double>(iter_sum) / act_steps) : 0.0;
    row.max_viol = max_viol;
    row.d_min = min_pair;
    row.d_safe = sc.d_safe;
    row.obs_min = std::isfinite(min_obs) && min_obs < 1e20 ? min_obs : std::numeric_limits<double>::infinity();
    row.v_max = v_max;
    row.N = N;
    row.t_cross_all = t_cross_all;
    row.sim_T = sc.T;
    if (sc.name == "narrow_passage" || sc.name == "maze_3d") {
        double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
        int cnt = 0;
        for (int i = 0; i < N; ++i) if (pos[i].x > thr) ++cnt;
        row.crossed = cnt;
    }
    if (!sc.goals.empty()) {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += hg::norm(pos[i] - sc.goals[i]);
        row.true_gerr = s / N;
    }
    row.mean_solve_us = solve_cnt > 0 ? (solve_us_sum / solve_cnt) : 0.0;
    row.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    row.avg_ms_per_step = row.total_wall_ms / row.calls;

    std::printf(
        "[C++] %-20s | %-12s | inf=%2d/%3d cap=%2d v>1e-3=%2d max=%.5f | d=%.4f/%.2f obs=%7.4f | v=%.2f | cross=%2d/%2d gerr=%5.3f | solve=%.1fus wall=%.1fms (%.2fms/step, %.1fx RT)\n",
        row.scenario.c_str(), row.mode.c_str(), row.infeas, row.calls, row.cap_steps, row.viol_gt1e3, row.max_viol,
        row.d_min, row.d_safe, std::isfinite(row.obs_min) ? row.obs_min : 999.0, row.v_max,
        row.crossed, row.N, row.true_gerr, row.mean_solve_us, row.total_wall_ms, row.avg_ms_per_step,
        (sc.T * 1000.0) / std::max(row.total_wall_ms, 1e-6)
    );
    std::fflush(stdout);
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "../outputs/cpp_bench/summary.json";
    std::vector<BenchRow> rows;

    // Coupled C++ QOCO benchmarks (matching Stage 8A grids)
    rows.push_back(run_scenario(hg::make_narrow_passage(24, 24, 12), "coupled_qoco", false));
    rows.push_back(run_scenario(hg::make_maze_3d(24, 24, 12), "coupled_qoco", false));
    rows.push_back(run_scenario(hg::make_antipodal_swap_curl(), "coupled_qoco", false));
    rows.push_back(run_scenario(hg::make_crossing_14(), "coupled_qoco", false));

    // Full distributed C++ ADMM + local QOCO benchmarks (matching Stage 8B grids)
    for (const char* m : {"admm_cold", "admm_warm"}) {
        rows.push_back(run_scenario(hg::make_antipodal_swap_curl(), m, false));
        rows.push_back(run_scenario(hg::make_crossing_14(), m, false));
        rows.push_back(run_scenario(hg::make_narrow_passage(18, 18, 10), m, false));
        rows.push_back(run_scenario(hg::make_maze_3d(18, 18, 10), m, false));
    }

    // Write compact JSON
    std::ofstream ofs(out_json);
    if (ofs) {
        ofs << "[\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            ofs << "  {\"scenario\":\"" << r.scenario << "\",\"mode\":\"" << r.mode
                << "\",\"calls\":" << r.calls << ",\"infeas\":" << r.infeas
                << ",\"cap_steps\":" << r.cap_steps << ",\"viol_gt1e3\":" << r.viol_gt1e3
                << ",\"act_steps\":" << r.act_steps << ",\"mean_iter\":" << r.mean_iter
                << ",\"max_viol\":" << r.max_viol << ",\"d_min\":" << r.d_min
                << ",\"d_safe\":" << r.d_safe << ",\"obs_min\":";
            if (std::isfinite(r.obs_min)) ofs << r.obs_min; else ofs << "null";
            ofs << ",\"v_max\":" << r.v_max << ",\"crossed\":" << r.crossed
                << ",\"N\":" << r.N << ",\"t_cross_all\":" << r.t_cross_all
                << ",\"true_gerr\":" << r.true_gerr << ",\"mean_solve_us\":" << r.mean_solve_us
                << ",\"total_wall_ms\":" << r.total_wall_ms << ",\"avg_ms_per_step\":" << r.avg_ms_per_step
                << ",\"rt_factor\":" << ((r.sim_T * 1000.0) / std::max(r.total_wall_ms, 1e-6))
                << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        ofs << "]\n";
        std::printf("[C++ BENCH SAVED] %s\n", out_json.c_str());
    }
    return 0;
}
