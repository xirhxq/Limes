#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hg/baselines.hpp"
#include "hg/exact_stop_curve.hpp"
#include "hg/runner.hpp"

using namespace hg;

namespace {

struct CompRow {
    std::string task;
    std::string method;
    int calls = 0;
    int infeas = 0;
    int scp_steps = 0;
    int brk_ref_steps = 0;
    int bisect_steps = 0;
    double pair_lb_mm = 0.0;
    double obs_lb_mm = 9999.0;
    double wall_lb_mm = 0.0;
    double max_ball_ex = 0.0;
    int crossed = -1;
    int N = 0;
    double t_cross = -1.0;
    double gerr = -1.0;
    double max_gerr = -1.0;
    double E_pois_final = -1.0;
    double E_smc_final = -1.0;
    double J_cvt_avg = -1.0;
    double visited_pct = -1.0;
    double duty_tv = -1.0;
    std::vector<double> duty;
    double herd_d0 = -1.0, herd_d1 = -1.0;
    int herd_cap = -1, herd_total = 0;
    double dual_rms_m = -1.0;
    int dual_inband = -1;
    double mov_rms_m = -1.0;
    double mov_end_max_m = -1.0;
    double drop_tail_max_m = -1.0;
    double wall_ms = 0.0;
    double rt_factor = 0.0;
};

static inline double dist_to_torus(const Vec3& p, const Vec3& center, Vec3 normal, double radius) {
    normal = normal / norm(normal);
    Vec3 rel = p - center;
    double z = dot(rel, normal);
    Vec3 proj = rel - normal * z;
    return std::hypot(norm(proj) - radius, z);
}

static inline void print_row(const CompRow& r) {
    std::printf(
        "%-21s | %-25s | inf=%3d scp=%3d brk=%2d bis=%2d | pair=%+7.2f obs=%+7.2f wall=%+7.2f | %6.1fms (%5.1fxRT)",
        r.task.c_str(), r.method.c_str(),
        r.infeas, r.scp_steps, r.brk_ref_steps, r.bisect_steps,
        r.pair_lb_mm, (r.obs_lb_mm < 9000.0 ? r.obs_lb_mm : 999.99), r.wall_lb_mm,
        r.wall_ms, r.rt_factor
    );
    if (r.crossed >= 0) std::printf(" | cr=%d/%d t=%5.2f", r.crossed, r.N, r.t_cross);
    if (r.gerr >= 0.0) std::printf(" | ge=%.4f(mx %.4f)", r.gerr, r.max_gerr);
    if (r.E_pois_final >= 0.0) std::printf(" | Ep=%.5f", r.E_pois_final);
    if (r.E_smc_final >= 0.0) std::printf(" | Es=%.2e", r.E_smc_final);
    if (r.J_cvt_avg >= 0.0) std::printf(" | J=%.3f", r.J_cvt_avg);
    if (r.visited_pct >= 0.0) std::printf(" | vis=%.1f%%", r.visited_pct);
    if (r.duty_tv >= 0.0) std::printf(" | tv=%.3f [%.2f,%.2f,%.2f]", r.duty_tv, r.duty[0], r.duty[1], r.duty[2]);
    if (r.herd_cap >= 0) std::printf(" | herd=%.2f->%.2f(%d/%d)", r.herd_d0, r.herd_d1, r.herd_cap, r.herd_total);
    if (r.dual_inband >= 0) std::printf(" | d=%d/18(%.3f)", r.dual_inband, r.dual_rms_m);
    if (r.mov_rms_m >= 0.0) std::printf(" | m=%.3f/%.3f", r.mov_rms_m, r.mov_end_max_m);
    if (r.drop_tail_max_m >= 0.0) std::printf(" | dj=%.3f", r.drop_tail_max_m);
    std::printf("\n");
    std::fflush(stdout);
}

static inline void write_json(const std::string& path, const std::vector<CompRow>& rows) {
    std::ofstream ofs(path);
    if (!ofs) return;
    ofs << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "  {\"task\":\"" << r.task << "\",\"method\":\"" << r.method
            << "\",\"calls\":" << r.calls << ",\"infeas\":" << r.infeas
            << ",\"scp_steps\":" << r.scp_steps << ",\"brk_ref_steps\":" << r.brk_ref_steps
            << ",\"bisect_steps\":" << r.bisect_steps
            << ",\"pair_lb_mm\":" << r.pair_lb_mm << ",\"obs_lb_mm\":" << r.obs_lb_mm
            << ",\"wall_lb_mm\":" << r.wall_lb_mm << ",\"max_ball_ex\":" << r.max_ball_ex
            << ",\"crossed\":" << r.crossed << ",\"N\":" << r.N << ",\"t_cross\":" << r.t_cross
            << ",\"gerr\":" << r.gerr << ",\"max_gerr\":" << r.max_gerr
            << ",\"E_pois_final\":" << r.E_pois_final << ",\"E_smc_final\":" << r.E_smc_final
            << ",\"J_cvt_avg\":" << r.J_cvt_avg << ",\"visited_pct\":" << r.visited_pct
            << ",\"duty_tv\":" << r.duty_tv << ",\"duty\":[";
        for (size_t d = 0; d < r.duty.size(); ++d) ofs << r.duty[d] << (d + 1 < r.duty.size() ? "," : "");
        ofs << "],\"herd_d0\":" << r.herd_d0 << ",\"herd_d1\":" << r.herd_d1
            << ",\"herd_cap\":" << r.herd_cap << ",\"herd_total\":" << r.herd_total
            << ",\"dual_rms_m\":" << r.dual_rms_m << ",\"dual_inband\":" << r.dual_inband
            << ",\"mov_rms_m\":" << r.mov_rms_m << ",\"mov_end_max_m\":" << r.mov_end_max_m
            << ",\"drop_tail_max_m\":" << r.drop_tail_max_m
            << ",\"wall_ms\":" << r.wall_ms << ",\"rt_factor\":" << r.rt_factor
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    std::printf("[BASELINES SAVED] %s (%zu rows)\n", path.c_str(), rows.size());
}

static void compute_una_nom(
    const Scenario& sc, const Grid3D& grid, const std::vector<Vec3>& p_act,
    const std::vector<Vec3>& v_act, const std::vector<int>& g_act, double t,
    std::vector<ForgettingMemory>& g_mems, std::vector<std::vector<double>>& g_psi,
    std::vector<double>& phi_buf, std::vector<double>& rho_buf, std::vector<double>& rhs_buf,
    std::vector<Vec3>& grad_buf, std::vector<Vec3>& a_nom, double& E_avg,
    std::vector<std::vector<double>>* out_phis = nullptr,
    std::vector<std::vector<double>>* out_rbs = nullptr
) {
    const int N = static_cast<int>(p_act.size());
    const double L_dom = grid.L_dom();
    const double sigma = 0.5 * sc.d_safe;
    a_nom.resize(N);
    double E_tot = 0.0;
    if (out_phis) out_phis->assign(sc.n_groups, std::vector<double>(grid.n_free, 0.0));
    if (out_rbs) out_rbs->assign(sc.n_groups, std::vector<double>(grid.n_free, 0.0));
    for (int g = 0; g < sc.n_groups; ++g) {
        std::vector<int> idx_g;
        for (int i = 0; i < N; ++i) if (g_act[i] == g) idx_g.push_back(i);
        if (idx_g.empty()) continue;
        sc.eval_phi_batch(g, grid.free_pts, t, phi_buf);
        grid.normalize_inplace(phi_buf);
        if (out_phis) (*out_phis)[g] = phi_buf;
        grid.deposit_agents(p_act, idx_g, sigma, rho_buf);
        const auto& rb = g_mems[g].update(rho_buf, sc.lam_fn(g, t), sc.dt);
        if (out_rbs) (*out_rbs)[g] = rb;
        for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_buf[id] - rb[id];
        grid.solve_pure_neumann_poisson(rhs_buf, g_psi[g]);
        E_tot += grid.compute_energy(phi_buf, rb, g_psi[g]);
        grid.gradient_free(g_psi[g], grad_buf);
        double amg = sc.group_a_max(g);
        for (int i : idx_g) {
            double sv = 1.0;
            a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_buf, p_act[i], v_act[i],
                                       sc.flux_fn(g, p_act[i], t), amg, L_dom, false, sv, static_cast<int>(idx_g.size()));
        }
    }
    E_avg = E_tot / std::max(sc.n_groups, 1);
}

// method_kind:
//  0 = Una (exact-SCP)
//  1 = Una (legacy-13pt)
//  2 = CBF-2017 (PD on swap / Pois on obs)
//  3 = CBF-2017 (Una-nom)
//  4 = ORCA-3D (param1=tau, param2=tau_trk)
//  5 = BVC-3D (Zhou 2017)
//  6 = HOCBF-2022 (PD on swap / Pois on obs, param1=alpha_mult*omega0)
//  7 = HOCBF-2022 (Una-nom, param1=alpha_mult*omega0)
//  8 = Backup-CBF-2021 (fixed-step numerical rollout, Una-nom, param1=T_h, param2=n_roll)
//  9 = APF-1986 (Khatib)
// 10 = Flock-2006 (Olfati-Saber)
// 11 = HEDAC-2017 (screened Poisson PDE, param1=alpha_frac, + exact-SCP safety)
CompRow run_nav_method(const Scenario& sc, int method_kind, const std::string& label, double param1 = 0.0, double param2 = 0.0) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const double omega0 = std::sqrt(sc.a_max / L_dom);
    const double v_term = 0.5 * std::sqrt(sc.a_max * L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> am(N);
    for (int i = 0; i < N; ++i) am[i] = sc.group_a_max(sc.group_ids[i]);
    std::vector<ForgettingMemory> g_mems(sc.n_groups);
    std::vector<std::vector<double>> g_psi(sc.n_groups), phis, rbs;
    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free), hedac_u(grid.n_free, 0.0), hedac_s(grid.n_free);
    std::vector<Vec3> grad_buf, a_nom(N), acc(N);
    std::vector<EdgeCons> edges;
    std::vector<LocalCons> local_cons;
    ExactClearance cl;

    int infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;
    double max_ball = 0.0, t_cross = -1.0, E_final = 0.0;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        if (t_cross < 0.0 && (sc.name == "narrow_passage" || sc.name == "maze_3d")) {
            double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
            int cnt = 0;
            for (int i = 0; i < N; ++i) if (pos[i].x > thr) ++cnt;
            if (cnt == N) t_cross = t;
        }
        bool need_una_nom = (method_kind == 0 || method_kind == 1 || method_kind == 3 || method_kind == 7 ||
                             method_kind == 8 || method_kind == 11 || sc.goals.empty());
        if (need_una_nom) {
            compute_una_nom(sc, grid, pos, vel, sc.group_ids, t, g_mems, g_psi, phi_buf, rho_buf, rhs_buf, grad_buf, a_nom, E_final,
                            (method_kind == 11 ? &phis : nullptr), (method_kind == 11 ? &rbs : nullptr));
        }
        double kp_pd = omega0 * omega0 * 2.0, kd_pd = 2.0 * std::sqrt(kp_pd);
        auto make_pd_nom = [&]() {
            std::vector<Vec3> out(N);
            for (int i = 0; i < N; ++i) out[i] = (sc.goals[i] - pos[i]) * kp_pd - vel[i] * kd_pd;
            return out;
        };

        if (method_kind == 0) {
            auto er = solve_exact_certified_stop_socp(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
            acc = std::move(er.acc);
            if (er.infeasible) ++infeas;
            if (er.scp_rounds > 0) ++scp_steps;
            if (er.used_brk_ref) ++brk_steps;
            if (er.used_bisect) ++bis_steps;
        } else if (method_kind == 1) {
            build_stop_curve_cons(pos, vel, am, sc.d_safe, sc.r_safe, sc.dt, grid, 13,
                                  std::numeric_limits<double>::infinity(), false, edges, local_cons);
            auto sr = solve_coupled_ball_socp_qoco(a_nom, am, edges_local_to_gen(edges, local_cons));
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (method_kind == 2 || method_kind == 3) {
            std::vector<Vec3> use = (method_kind == 2 && !sc.goals.empty()) ? make_pd_nom() : a_nom;
            auto sr = solve_wang_ames_cbf2017(pos, vel, use, am, sc.d_safe, sc.r_safe, grid, param1 > 0 ? param1 : 1.0, param2 > 0.5 ? 3 : 1);
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (method_kind == 4) {
            double tau = (param1 > 0.0) ? param1 : 2.5;
            double tau_trk = (param2 > 0.0) ? param2 : 0.20;
            for (int i = 0; i < N; ++i) {
                Vec3 v_pref{};
                if (!sc.goals.empty()) {
                    Vec3 to_g = sc.goals[i] - pos[i];
                    double dg = norm(to_g);
                    v_pref = (dg > 1e-6) ? (to_g * (std::min(v_term, dg * 2.0 * omega0) / dg)) : Vec3{};
                } else {
                    Vec3 f_g = a_nom[i] + vel[i] * (2.0 * omega0);
                    double fn = norm(f_g);
                    v_pref = (fn > 1e-6) ? (f_g * (v_term * std::tanh(fn / am[i]) / fn)) : Vec3{};
                }
                Vec3 v_cmd = orca3d::compute_orca_vel(i, pos, vel, v_pref, sc.d_safe, sc.r_safe, v_term, tau, sc.dt, grid);
                acc[i] = clip_ball((v_cmd - vel[i]) / tau_trk, am[i]);
            }
        } else if (method_kind == 5) {
            for (int i = 0; i < N; ++i) {
                Vec3 p_des{};
                if (!sc.goals.empty()) p_des = sc.goals[i];
                else {
                    Vec3 f_g = a_nom[i] + vel[i] * (2.0 * omega0);
                    double fn = norm(f_g);
                    p_des = (fn > 1e-6) ? (pos[i] + f_g * (1.2 / fn)) : pos[i];
                }
                LocalCons lc;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    Vec3 diff = pos[i] - pos[j];
                    double d = norm(diff);
                    if (d > 6.0) continue;
                    lc.rows.push_back(diff / std::max(d, 1e-8));
                    lc.rhs.push_back(0.5 * (sc.d_safe - d));
                }
                for (const auto& obs : grid.obstacles) {
                    auto sg = obs.sdf_and_grad(pos[i]);
                    if (sg.dist > 3.0) continue;
                    lc.rows.push_back(sg.grad);
                    lc.rhs.push_back(sc.r_safe - sg.dist);
                }
                for (int ax = 0; ax < 3; ++ax) {
                    Vec3 e0{}; e0[ax] = 1.0; lc.rows.push_back(e0); lc.rhs.push_back((grid.lo[ax] + sc.r_safe) - pos[i][ax]);
                    Vec3 e1{}; e1[ax] = -1.0; lc.rows.push_back(e1); lc.rhs.push_back(pos[i][ax] - (grid.hi[ax] - sc.r_safe));
                }
                Vec3 dp_tgt = p_des - pos[i], dp_safe{};
                double viol = 0.0;
                bool infeas_flag = solve_local_ball_socp_qoco(dp_tgt, lc, std::max(norm(dp_tgt), 0.1), dp_safe, viol);
                if (infeas_flag) { ++infeas; dp_safe = Vec3{}; }
                acc[i] = clip_ball(dp_safe * kp_pd - vel[i] * kd_pd, am[i]);
            }
        } else if (method_kind == 6 || method_kind == 7) {
            std::vector<Vec3> use = (method_kind == 6 && !sc.goals.empty()) ? make_pd_nom() : a_nom;
            auto sr = solve_hocbf_2022(pos, vel, use, am, sc.d_safe, sc.r_safe, grid, (param1 > 0 ? param1 : 2.0) * omega0);
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (method_kind == 8) {
            auto sr = solve_backup_cbf_rollout(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid,
                                               param1 > 0 ? param1 : 0.80, param2 > 0 ? static_cast<int>(param2) : 8);
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (method_kind == 9) {
            for (int i = 0; i < N; ++i) {
                Vec3 f_att{};
                if (!sc.goals.empty()) f_att = (sc.goals[i] - pos[i]) * kp_pd;
                else f_att = a_nom[i] + vel[i] * (2.0 * omega0);
                acc[i] = compute_apf_acc(i, pos, vel, f_att, am[i], omega0, sc.d_safe, sc.r_safe, grid);
            }
        } else if (method_kind == 10) {
            Vec3 p_ref = (sc.name == "narrow_passage") ? Vec3{3.35, 0.0, 2.75} : Vec3{4.15, 2.2, 4.1};
            for (int i = 0; i < N; ++i) {
                if (!sc.goals.empty()) {
                    acc[i] = compute_olfati_saber_acc(i, pos, vel, sc.goals[i], Vec3{}, am[i], omega0, sc.d_safe, sc.r_safe, grid, false);
                } else {
                    acc[i] = compute_olfati_saber_acc(i, pos, vel, p_ref, Vec3{}, am[i], omega0, sc.d_safe, sc.r_safe, grid, false);
                }
            }
        } else if (method_kind == 11) {
            double alpha_diff = std::pow((param1 > 0 ? param1 : 0.10) * L_dom, 2);
            for (int id = 0; id < grid.n_free; ++id) {
                double e = std::max(0.0, phis[0][id] - rbs[0][id]);
                hedac_s[id] = e * e;
            }
            solve_hedac_pde(grid, alpha_diff, hedac_s, hedac_u);
            grid.gradient_free(hedac_u, grad_buf);
            std::vector<Vec3> h_nom(N);
            for (int i = 0; i < N; ++i) {
                Vec3 g = grid.sample_vec(grad_buf, pos[i]);
                double gn = norm(g);
                Vec3 f = (gn > 1e-12) ? (g * (am[i] / gn)) : Vec3{};
                h_nom[i] = f - vel[i] * (2.0 * omega0);
            }
            auto er = solve_exact_certified_stop_socp(pos, vel, h_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
            acc = std::move(er.acc);
            if (er.infeasible) ++infeas;
            if (er.scp_rounds > 0) ++scp_steps;
            if (er.used_brk_ref) ++brk_steps;
            if (er.used_bisect) ++bis_steps;
        }

        for (int i = 0; i < N; ++i) max_ball = std::max(max_ball, norm(acc[i]) - am[i]);
        if (k < n_steps) {
            update_exact_step_clearance(pos, vel, acc, grid, sc.d_safe, sc.r_safe, sc.dt, cl);
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }
    auto t1 = Clock::now();
    CompRow r;
    r.task = sc.name; r.method = label; r.calls = n_steps + 1;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0;
    r.obs_lb_mm = std::isfinite(cl.obs_lb) ? (cl.obs_lb * 1000.0) : 9999.0;
    r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.max_ball_ex = max_ball; r.N = N; r.t_cross = t_cross;
    if (sc.name == "narrow_passage" || sc.name == "maze_3d") {
        double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
        int cnt = 0; for (int i = 0; i < N; ++i) if (pos[i].x > thr) ++cnt;
        r.crossed = cnt;
    }
    if (!sc.goals.empty()) {
        double s = 0.0, mx = 0.0;
        for (int i = 0; i < N; ++i) { double e = norm(pos[i] - sc.goals[i]); s += e; mx = std::max(mx, e); }
        r.gerr = s / N; r.max_gerr = mx;
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    return r;
}

// Coverage & persistent patrol: Una vs HEDAC-2017 vs SMC-2011 vs Lloyd-CVT (all share exact-SCP safety).
// kind: 0=Una, 1=SMC(bang-bang), 2=SMC(damped), 3=HEDAC-2017, 4=Lloyd-CVT
CompRow run_coverage_cmp(const Scenario& sc, int kind, const std::string& label, double param1 = 0.10, double smc_lam = -1.0) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const double omega0 = std::sqrt(sc.a_max / L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> am(N, sc.a_max);

    std::vector<double> phi_tilde;
    sc.eval_phi_batch(0, grid.free_pts, 0.0, phi_tilde);
    grid.normalize_inplace(phi_tilde);

    Smc3D smc; smc.init(grid, phi_tilde, 8);
    ForgettingMemory mem;
    std::vector<double> psi, rho_buf, rhs_buf(grid.n_free), hedac_u(grid.n_free, 0.0), hedac_s(grid.n_free);
    std::vector<Vec3> grad_buf, a_nom(N), centroids(N);
    std::vector<uint8_t> visited(grid.n_free, 0);
    std::vector<double> site_visits(sc.patrol_sites.size(), 0.0);
    std::vector<int> all_idx(N); for (int i = 0; i < N; ++i) all_idx[i] = i;

    double lam_task = sc.lam_fn(0, 0.0);
    double lam_smc = (smc_lam >= 0.0) ? smc_lam : lam_task;
    double E_pois_final = 0.0, E_smc_final = 0.0, J_cvt_sum = 0.0;
    int infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;
    ExactClearance cl;

    for (int k = 0; k <= n_steps; ++k) {
        grid.deposit_agents(pos, all_idx, 0.5 * sc.d_safe, rho_buf);
        const auto& rb = mem.update(rho_buf, lam_task, sc.dt);
        for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_tilde[id] - rb[id];
        grid.solve_pure_neumann_poisson(rhs_buf, psi);
        E_pois_final = grid.compute_energy(phi_tilde, rb, psi);
        E_smc_final = smc.update_and_metric(pos, lam_smc, sc.dt);
        J_cvt_sum += compute_lloyd_centroids(grid, phi_tilde, pos, sc.group_ids, 0, centroids);
        double vis_r2 = 0.68 * 0.68;
        for (size_t q = 0; q < grid.free_pts.size(); ++q) {
            if (visited[q]) continue;
            for (int i = 0; i < N; ++i) if (norm2(grid.free_pts[q] - pos[i]) <= vis_r2) { visited[q] = 1; break; }
        }
        for (size_t si = 0; si < sc.patrol_sites.size(); ++si)
            for (int i = 0; i < N; ++i)
                if (norm(pos[i] - sc.patrol_sites[si].center) <= sc.patrol_sites[si].radius * 1.35)
                    site_visits[si] += 1.0;

        if (kind == 0) {
            grid.gradient_free(psi, grad_buf);
            double sv = 1.0;
            for (int i = 0; i < N; ++i)
                a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_tilde, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv, N);
        } else if (kind == 1) {
            for (int i = 0; i < N; ++i) {
                Vec3 B = smc.compute_B(pos[i]); double bn = norm(B);
                a_nom[i] = (bn > 1e-12) ? (B * (-sc.a_max / bn)) : Vec3{};
            }
        } else if (kind == 2) {
            for (int i = 0; i < N; ++i) {
                Vec3 B = smc.compute_B(pos[i]); double bn = norm(B);
                a_nom[i] = ((bn > 1e-12) ? (B * (-sc.a_max / bn)) : Vec3{}) - vel[i] * (2.0 * omega0);
            }
        } else if (kind == 3) {
            double alpha_diff = std::pow(param1 * L_dom, 2);
            for (int id = 0; id < grid.n_free; ++id) {
                double e = std::max(0.0, phi_tilde[id] - rb[id]);
                hedac_s[id] = e * e;
            }
            solve_hedac_pde(grid, alpha_diff, hedac_s, hedac_u);
            grid.gradient_free(hedac_u, grad_buf);
            for (int i = 0; i < N; ++i) {
                Vec3 g = grid.sample_vec(grad_buf, pos[i]); double gn = norm(g);
                a_nom[i] = ((gn > 1e-12) ? (g * (sc.a_max / gn)) : Vec3{}) - vel[i] * (2.0 * omega0);
            }
        } else {
            double kp = omega0 * omega0 * 2.0, kd = 2.0 * std::sqrt(kp);
            for (int i = 0; i < N; ++i) a_nom[i] = (centroids[i] - pos[i]) * kp - vel[i] * kd;
        }

        auto er = solve_exact_certified_stop_socp(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
        if (er.infeasible) ++infeas;
        if (er.scp_rounds > 0) ++scp_steps;
        if (er.used_brk_ref) ++brk_steps;
        if (er.used_bisect) ++bis_steps;
        if (k < n_steps) {
            update_exact_step_clearance(pos, vel, er.acc, grid, sc.d_safe, sc.r_safe, sc.dt, cl);
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + er.acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + er.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }
    int vis_cnt = 0; for (uint8_t v : visited) vis_cnt += v;
    auto t1 = Clock::now();
    CompRow r;
    r.task = sc.name; r.method = label; r.calls = n_steps + 1;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0;
    r.obs_lb_mm = cl.obs_lb * 1000.0;
    r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.E_pois_final = E_pois_final; r.E_smc_final = E_smc_final;
    r.J_cvt_avg = J_cvt_sum / (n_steps + 1);
    r.visited_pct = 100.0 * vis_cnt / std::max(grid.n_free, 1);
    if (!sc.patrol_sites.empty()) {
        double tot = 0.0; for (double v : site_visits) tot += v;
        double wtot = 0.0; for (const auto& st : sc.patrol_sites) wtot += st.weight;
        r.duty.resize(sc.patrol_sites.size(), 0.0);
        double tv = 0.0;
        for (size_t i = 0; i < sc.patrol_sites.size(); ++i) {
            r.duty[i] = (tot > 0.0) ? (site_visits[i] / tot) : 0.0;
            tv += std::abs(r.duty[i] - sc.patrol_sites[i].weight / wtot);
        }
        r.duty_tv = 0.5 * tv;
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    return r;
}

// Dynamic density / dropout / heterogeneous: kind 0=Una, 1=Lloyd-CVT, 2=HEDAC-2017 (all share exact-SCP safety).
CompRow run_density_cmp(const Scenario& sc, int kind, const std::string& label, double param = 2.0) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int n_init = static_cast<int>(sc.init_pos.size());
    int n_join = 0;
    for (const auto& ev : sc.pop_events) if (ev.kind == PopEvent::Kind::Join) n_join += static_cast<int>(ev.new_positions.size());
    const int n_cap = n_init + n_join;
    std::vector<Vec3> pos(n_cap), vel(n_cap);
    std::vector<uint8_t> active(n_cap, 0), triggered(sc.pop_events.size(), 0);
    std::vector<int> gids(n_cap, 0);
    for (int i = 0; i < n_init; ++i) { pos[i] = sc.init_pos[i]; active[i] = 1; gids[i] = sc.group_ids[i]; }
    int n_spawned = n_init;
    std::vector<ForgettingMemory> g_mems(sc.n_groups);
    std::vector<std::vector<double>> g_psi(sc.n_groups), phis, rbs;
    std::vector<std::vector<double>> hedac_us(sc.n_groups, std::vector<double>(grid.n_free, 0.0));
    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free), hedac_s(grid.n_free);
    std::vector<Vec3> grad_buf;
    ExactClearance cl;

    Vec3 nL = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, 32.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 nR = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, -32.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 nDJ = Mat3::rot_axis_angle({1.0, 0.25, 0.0}, 22.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};

    double E_pois_final = 0.0, J_cvt_sum = 0.0, dual_rms = -1.0, mov_rms_acc = 0.0, mov_end_max = -1.0, dj_tail_max = -1.0;
    int dual_inband = -1, mov_cnt = 0, infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        for (size_t ei = 0; ei < sc.pop_events.size(); ++ei) {
            const auto& ev = sc.pop_events[ei];
            if (!triggered[ei] && t >= ev.t - 1e-9) {
                triggered[ei] = 1;
                if (ev.kind == PopEvent::Kind::Drop) for (int di : ev.indices) active[di] = 0;
                else for (size_t m = 0; m < ev.new_positions.size(); ++m) {
                    pos[n_spawned] = ev.new_positions[m]; vel[n_spawned] = Vec3{};
                    active[n_spawned] = 1; gids[n_spawned] = ev.new_group_ids[m]; ++n_spawned;
                }
            }
        }
        std::vector<int> act_idx, g_act;
        std::vector<Vec3> p_act, v_act;
        std::vector<double> am;
        for (int i = 0; i < n_cap; ++i) {
            if (!active[i]) continue;
            act_idx.push_back(i); p_act.push_back(pos[i]); v_act.push_back(vel[i]);
            g_act.push_back(gids[i]); am.push_back(sc.group_a_max(gids[i]));
        }
        int N = static_cast<int>(act_idx.size());

        std::vector<Vec3> a_nom(N);
        compute_una_nom(sc, grid, p_act, v_act, g_act, t, g_mems, g_psi, phi_buf, rho_buf, rhs_buf, grad_buf, a_nom, E_pois_final, &phis, &rbs);

        std::vector<Vec3> centroids(N);
        double jc = 0.0;
        for (int g = 0; g < sc.n_groups; ++g) jc += compute_lloyd_centroids(grid, phis[g], p_act, g_act, g, centroids);
        J_cvt_sum += jc;

        if (kind == 1) {
            for (int i = 0; i < N; ++i) {
                double omega0 = std::sqrt(am[i] / L_dom);
                double kp = omega0 * omega0 * param, kd = 2.0 * std::sqrt(kp);
                a_nom[i] = (centroids[i] - p_act[i]) * kp - v_act[i] * kd;
            }
        } else if (kind == 2) {
            double alpha_diff = std::pow(param * L_dom, 2);
            for (int g = 0; g < sc.n_groups; ++g) {
                for (int id = 0; id < grid.n_free; ++id) {
                    double e = std::max(0.0, phis[g][id] - rbs[g][id]);
                    hedac_s[id] = e * e;
                }
                solve_hedac_pde(grid, alpha_diff, hedac_s, hedac_us[g]);
                grid.gradient_free(hedac_us[g], grad_buf);
                double amg = sc.group_a_max(g);
                double omega0 = std::sqrt(amg / L_dom);
                for (int i = 0; i < N; ++i) {
                    if (g_act[i] != g) continue;
                    Vec3 gr = grid.sample_vec(grad_buf, p_act[i]); double gn = norm(gr);
                    a_nom[i] = ((gn > 1e-12) ? (gr * (amg / gn)) : Vec3{}) - v_act[i] * (2.0 * omega0);
                }
            }
        }

        if (sc.name == "grand_choreography") {
            if (std::abs(t - 13.20) < 1e-6) {
                int inb = 0; double s2 = 0.0;
                for (int i = 0; i < N; ++i) {
                    double d = std::min(dist_to_torus(p_act[i], {-2.95, -0.5, 3.3}, nL, 1.95),
                                        dist_to_torus(p_act[i], {2.95, 0.5, 3.1}, nR, 1.95));
                    if (d <= 0.48) ++inb;
                    s2 += d * d;
                }
                dual_inband = inb; dual_rms = std::sqrt(s2 / N);
            }
            if (t >= 21.84 - 1e-6) {
                Vec3 cT = grand_choreography_target_pos(t, true);
                Vec3 nT = Mat3::rot_axis_angle({0.3, 1.0, 0.0}, (20.0 * M_PI / 180.0) * std::sin(0.6 * t)) * Vec3{0.0, 0.0, 1.0};
                double s2 = 0.0, mx = 0.0;
                for (int i = 0; i < N; ++i) {
                    double d = dist_to_torus(p_act[i], cT, nT, 2.25);
                    s2 += d * d; mx = std::max(mx, d);
                }
                mov_rms_acc += s2 / N; ++mov_cnt;
                if (k == n_steps) mov_end_max = mx;
            }
        } else if (sc.name == "dropout_join" && t >= 16.0 - 1e-6) {
            for (int i = 0; i < N; ++i)
                dj_tail_max = std::max(dj_tail_max, dist_to_torus(p_act[i], {0.0, 0.0, 3.2}, nDJ, 3.25));
        }

        auto er = solve_exact_certified_stop_socp(p_act, v_act, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
        if (er.infeasible) ++infeas;
        if (er.scp_rounds > 0) ++scp_steps;
        if (er.used_brk_ref) ++brk_steps;
        if (er.used_bisect) ++bis_steps;
        if (k < n_steps) {
            update_exact_step_clearance(p_act, v_act, er.acc, grid, sc.d_safe, sc.r_safe, sc.dt, cl);
            for (int i = 0; i < N; ++i) {
                int aid = act_idx[i];
                Vec3 vn = v_act[i] + er.acc[i] * sc.dt;
                pos[aid] = p_act[i] + v_act[i] * sc.dt + er.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[aid] = vn;
            }
        }
    }
    auto t1 = Clock::now();
    CompRow r;
    r.task = sc.name; r.method = label; r.calls = n_steps + 1;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0;
    r.obs_lb_mm = std::isfinite(cl.obs_lb) ? (cl.obs_lb * 1000.0) : 9999.0;
    r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.E_pois_final = E_pois_final; r.J_cvt_avg = J_cvt_sum / (n_steps + 1);
    r.dual_inband = dual_inband; r.dual_rms_m = dual_rms;
    r.mov_rms_m = (mov_cnt > 0) ? std::sqrt(mov_rms_acc / mov_cnt) : -1.0;
    r.mov_end_max_m = mov_end_max; r.drop_tail_max_m = dj_tail_max;
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    return r;
}

// 3D Herding comparison: Una vs Strombom et al. (2014) (same exact-SCP safety filter).
CompRow run_herding_cmp(int kind, const std::string& label, double r_a = 0.90) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Scenario sc = make_herding_3d(24, 24, 12);
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const double omega0 = std::sqrt(sc.a_max / L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{}), sheep = sc.sheep_init;
    std::vector<double> am(N, sc.a_max);
    ForgettingMemory mem;
    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free), psi;
    std::vector<Vec3> grad_buf, herd_flux_grid, a_nom(N);
    std::vector<int> all_idx(N); for (int i = 0; i < N; ++i) all_idx[i] = i;
    ExactClearance cl;
    double d0 = 0.0; for (auto& sp : sheep) d0 += norm(sp - sc.herding_goal); d0 /= sheep.size();
    int infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;

    for (int k = 0; k <= n_steps; ++k) {
        if (kind == 0) {
            herding_phi_and_flux(grid.free_pts, sheep, sc.herding_goal, phi_buf, herd_flux_grid);
            grid.normalize_inplace(phi_buf);
            grid.deposit_agents(pos, all_idx, 0.5 * sc.d_safe, rho_buf);
            const auto& rb = mem.update(rho_buf, sc.lam_fn(0, k * sc.dt), sc.dt);
            for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_buf[id] - rb[id];
            grid.solve_pure_neumann_poisson(rhs_buf, psi);
            grid.gradient_free(psi, grad_buf);
            double sv = 1.0;
            for (int i = 0; i < N; ++i)
                a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_buf, pos[i], vel[i], grid.sample_vec(herd_flux_grid, pos[i]), sc.a_max, L_dom, false, sv, N);
        } else {
            a_nom = compute_strombom_herding_nom(pos, vel, sheep, sc.herding_goal, sc.a_max, omega0, r_a);
        }
        auto er = solve_exact_certified_stop_socp(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
        if (er.infeasible) ++infeas;
        if (er.scp_rounds > 0) ++scp_steps;
        if (er.used_brk_ref) ++brk_steps;
        if (er.used_bisect) ++bis_steps;
        if (k < n_steps) {
            update_exact_step_clearance(pos, vel, er.acc, grid, sc.d_safe, sc.r_safe, sc.dt, cl);
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + er.acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + er.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
            step_sheep(sheep, pos, sc.lo, sc.hi, sc.dt);
        }
    }
    double d1 = 0.0; int cap = 0;
    for (auto& sp : sheep) { double d = norm(sp - sc.herding_goal); d1 += d; if (d <= sc.herding_goal_radius) ++cap; }
    d1 /= sheep.size();
    auto t1 = Clock::now();
    CompRow r;
    r.task = sc.name; r.method = label; r.calls = n_steps + 1;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0; r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.herd_d0 = d0; r.herd_d1 = d1; r.herd_cap = cap; r.herd_total = static_cast<int>(sheep.size());
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "outputs/cpp_baselines/summary.json";
    std::vector<CompRow> rows;
    auto push = [&](CompRow r) { print_row(r); rows.push_back(std::move(r)); };

    // 1. Navigation & collision-avoidance suites (swap, crossing, narrow_passage, maze_3d)
    for (const auto& sc : {
             make_antipodal_swap_curl(),
             make_antipodal_swap_nocurl(),
             make_crossing_14(),
             make_narrow_passage(24, 24, 12),
             make_maze_3d(24, 24, 12),
         }) {
        std::printf("\n--- %s ---\n", sc.name.c_str());
        bool is_obs = sc.goals.empty();
        push(run_nav_method(sc, 0, "Una (exact-SCP)"));
        push(run_nav_method(sc, 1, "Una (legacy-13pt)"));
        push(run_nav_method(sc, 2, is_obs ? "CBF-2017 (Pois,g=1,h3)" : "CBF-2017 (PD,g=1,h3)", 1.0, 1.0));
        push(run_nav_method(sc, 2, is_obs ? "CBF-2017 (Pois,g=1,h1)" : "CBF-2017 (PD,g=1,h1)", 1.0, 0.0));
        if (!is_obs) push(run_nav_method(sc, 3, "CBF-2017 (Una-nom,h3)", 1.0, 1.0));
        push(run_nav_method(sc, 6, is_obs ? "HOCBF-2022 (Pois,a=w0)" : "HOCBF-2022 (PD,a=w0)", 1.0));
        push(run_nav_method(sc, 6, is_obs ? "HOCBF-2022 (Pois,a=2w0)" : "HOCBF-2022 (PD,a=2w0)", 2.0));
        if (!is_obs) push(run_nav_method(sc, 7, "HOCBF-2022 (Una,a=2w0)", 2.0));
        push(run_nav_method(sc, 8, "BackupCBF-2021 (0.8s,8)", 0.80, 8.0));
        push(run_nav_method(sc, 4, "ORCA-3D (t=1.5,trk=0.20)", 1.5, 0.20));
        push(run_nav_method(sc, 4, "ORCA-3D (t=2.5,trk=0.10)", 2.5, 0.10));
        push(run_nav_method(sc, 4, "ORCA-3D (t=2.5,trk=0.20)", 2.5, 0.20));
        push(run_nav_method(sc, 4, "ORCA-3D (t=2.5,trk=0.35)", 2.5, 0.35));
        push(run_nav_method(sc, 4, "ORCA-3D (t=4.0,trk=0.20)", 4.0, 0.20));
        push(run_nav_method(sc, 5, "BVC-3D (PD,kp=2w0^2)"));
        push(run_nav_method(sc, 9, "APF-1986 (Khatib)"));
        push(run_nav_method(sc, 10, "Flock-2006 (OlfatiSaber)"));
        if (is_obs) push(run_nav_method(sc, 11, "HEDAC-2017 (a=0.10L)", 0.10));
    }

    // 2. Ergodic search (lam = 0)
    {
        auto sc = make_ergodic_search(24, 24, 12);
        std::printf("\n--- %s ---\n", sc.name.c_str());
        push(run_coverage_cmp(sc, 0, "Una (exact-SCP)"));
        push(run_coverage_cmp(sc, 3, "HEDAC-2017 (a=0.10L)", 0.10));
        push(run_coverage_cmp(sc, 3, "HEDAC-2017 (a=0.25L)", 0.25));
        push(run_coverage_cmp(sc, 1, "SMC-2011 (bang-bang)"));
        push(run_coverage_cmp(sc, 2, "SMC-2011 (damped)"));
        push(run_coverage_cmp(sc, 4, "Lloyd-CVT (kp=2w0^2)"));
    }

    // 3. Persistent patrol (lam = 0.25, target duty [0.50, 0.30, 0.20])
    {
        auto sc = make_persistent_patrol(24, 24, 12);
        std::printf("\n--- %s ---\n", sc.name.c_str());
        push(run_coverage_cmp(sc, 0, "Una (exact-SCP,lam=0.25)"));
        push(run_coverage_cmp(sc, 3, "HEDAC-2017 (a=0.10L)", 0.10));
        push(run_coverage_cmp(sc, 2, "SMC-2011 (damp,lam=0.25)", 0.10, 0.25));
        push(run_coverage_cmp(sc, 2, "SMC-2011 (damp,lam=0.00)", 0.10, 0.0));
        push(run_coverage_cmp(sc, 4, "Lloyd-CVT (kp=2w0^2)"));
    }

    // 4. Dynamic density, dual-ring, moving-ring, dropout/join, heterogeneous
    for (const auto& sc : {
             make_grand_choreography(24, 24, 12, true),
             make_dropout_join(24, 24, 12),
             make_heterogeneous_dual(24, 24, 12),
         }) {
        std::printf("\n--- %s ---\n", sc.name.c_str());
        push(run_density_cmp(sc, 0, "Una (exact-SCP)"));
        push(run_density_cmp(sc, 2, "HEDAC-2017 (a=0.10L)", 0.10));
        push(run_density_cmp(sc, 1, "Lloyd-CVT (kp=2w0^2)", 2.0));
        push(run_density_cmp(sc, 1, "Lloyd-CVT (kp=4w0^2)", 4.0));
    }

    // 5. 3D Herding
    std::printf("\n--- herding_3d ---\n");
    push(run_herding_cmp(0, "Una (exact-SCP)"));
    push(run_herding_cmp(1, "Strombom-2014 (r_a=0.90)", 0.90));
    push(run_herding_cmp(1, "Strombom-2014 (r_a=0.70)", 0.70));

    write_json(out_json, rows);
    return 0;
}
