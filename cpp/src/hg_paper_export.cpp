#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "hg/baselines.hpp"
#include "hg/exact_stop_curve.hpp"
#include "hg/runner.hpp"

using namespace hg;

namespace {

static Scenario perturb_seed(Scenario sc, int seed) {
    if (seed == 0) return sc;
    std::mt19937_64 rng(static_cast<uint64_t>(seed));
    std::uniform_real_distribution<double> u(-0.05, 0.05);
    for (auto& p : sc.init_pos) {
        p.x += u(rng);
        p.y += u(rng);
        p.z += u(rng);
    }
    return sc;
}

struct SeedRow {
    std::string task;
    std::string method;
    int seed = 0;
    int calls = 0;
    int infeas = 0;
    int scp_steps = 0;
    int brk_ref_steps = 0;
    int bisect_steps = 0;
    double pair_lb_mm = 0.0;
    double obs_lb_mm = 9999.0;
    double wall_lb_mm = 0.0;
    int crossed = -1;
    int N = 0;
    double t_cross = -1.0;
    double gerr = -1.0;
    double E_pois_final = -1.0;
    double E_smc_final = -1.0;
    double J_cvt_avg = -1.0;
    double vis_pct = -1.0;
    double duty_tv = -1.0;
    double dual_rms_m = -1.0;
    int dual_inband = -1;
    double mov_rms_m = -1.0;
    double mov_end_max_m = -1.0;
    double dj_tail_m = -1.0;
    double herd_d1 = -1.0;
    int herd_cap = -1;
    double wall_ms = 0.0;
    double rt_factor = 0.0;
    double mean_step_ms = 0.0;
    double p95_step_ms = 0.0;
    bool adapted = false;  // unified non-failure indicator per task family
};

static inline double dist_to_torus(const Vec3& p, const Vec3& center, Vec3 normal, double radius) {
    normal = normal / norm(normal);
    Vec3 rel = p - center;
    double z = dot(rel, normal);
    Vec3 proj = rel - normal * z;
    return std::hypot(norm(proj) - radius, z);
}

static inline void compute_una_nom(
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

static void write_vec3_arr(std::ostream& os, const std::vector<Vec3>& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        os << "[" << v[i].x << "," << v[i].y << "," << v[i].z << "]" << (i + 1 < v.size() ? "," : "");
    }
    os << "]";
}

static void write_double_arr(std::ostream& os, const std::vector<double>& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) os << v[i] << (i + 1 < v.size() ? "," : "");
    os << "]";
}

static void write_obstacles(std::ostream& os, const std::vector<Obstacle>& obs) {
    os << "[";
    for (size_t i = 0; i < obs.size(); ++i) {
        const auto& o = obs[i];
        if (o.kind == Obstacle::Kind::Box) {
            os << "{\"kind\":\"box\",\"lo\":[" << o.lo.x << "," << o.lo.y << "," << o.lo.z
               << "],\"hi\":[" << o.hi.x << "," << o.hi.y << "," << o.hi.z
               << "],\"rounding\":" << o.rounding << "}";
        } else {
            os << "{\"kind\":\"cyl\",\"cx\":" << o.cx << ",\"cy\":" << o.cy
               << ",\"radius\":" << o.radius << ",\"z_lo\":" << o.z_lo << ",\"z_hi\":" << o.z_hi << "}";
        }
        if (i + 1 < obs.size()) os << ",";
    }
    os << "]";
}

struct Trace {
    std::vector<double> t, d_min, obs_min, wall_min, mean_R, E_pois, E_smc, vis_pct, ring_err, herd_d, step_ms;
    std::vector<int> crossed, herd_cap, scp_rounds;
    std::vector<std::vector<Vec3>> frames_pos;
    std::vector<std::vector<uint8_t>> frames_act;
    std::vector<double> frames_t;
};

// Generic runner for multiseed stats + optional trace export
static SeedRow run_nav(const Scenario& sc, int kind, const std::string& label, int seed,
                       double p1 = 0.0, double p2 = 0.0, Trace* tr = nullptr, int frame_stride = 2) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom(), omega0 = std::sqrt(sc.a_max / L_dom);
    const double v_term = 0.5 * std::sqrt(sc.a_max * L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> am(N);
    for (int i = 0; i < N; ++i) am[i] = sc.group_a_max(sc.group_ids[i]);
    std::vector<ForgettingMemory> g_mems(sc.n_groups);
    std::vector<std::vector<double>> g_psi(sc.n_groups), phis, rbs;
    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free), hu(grid.n_free, 0.0), hs(grid.n_free);
    std::vector<Vec3> grad_buf, a_nom(N), acc(N);
    std::vector<EdgeCons> edges;
    std::vector<LocalCons> lcons;
    std::vector<double> step_times;
    step_times.reserve(n_steps + 1);
    ExactClearance cl;
    int infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;
    double t_cross = -1.0, E_final = 0.0;
    const double kp_pd = omega0 * omega0 * 2.0, kd_pd = 2.0 * std::sqrt(kp_pd);
    const Vec3 ring_ctr{0.0, 0.0, 3.2};

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        auto sk0 = Clock::now();
        double d_now = 1e30, o_now = 1e30, w_now = 1e30, mr = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) d_now = std::min(d_now, norm(pos[i] - pos[j]));
            for (const auto& obs : grid.obstacles) o_now = std::min(o_now, obs.sdf(pos[i]) - sc.r_safe);
            for (int ax = 0; ax < 3; ++ax) {
                w_now = std::min(w_now, pos[i][ax] - (grid.lo[ax] + sc.r_safe));
                w_now = std::min(w_now, (grid.hi[ax] - sc.r_safe) - pos[i][ax]);
            }
            mr += norm(pos[i] - ring_ctr);
        }
        mr /= N;
        int cr_now = 0;
        if (sc.name == "narrow_passage" || sc.name == "maze_3d") {
            double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
            for (int i = 0; i < N; ++i) if (pos[i].x > thr) ++cr_now;
            if (t_cross < 0.0 && cr_now == N) t_cross = t;
        }
        bool need_nom = (kind == 0 || kind == 1 || kind == 3 || kind == 7 || kind == 8 || kind == 11 || sc.goals.empty());
        if (need_nom) {
            compute_una_nom(sc, grid, pos, vel, sc.group_ids, t, g_mems, g_psi, phi_buf, rho_buf, rhs_buf, grad_buf, a_nom, E_final,
                            (kind == 11 ? &phis : nullptr), (kind == 11 ? &rbs : nullptr));
        }
        auto make_pd = [&]() {
            std::vector<Vec3> out(N);
            for (int i = 0; i < N; ++i) out[i] = (sc.goals[i] - pos[i]) * kp_pd - vel[i] * kd_pd;
            return out;
        };
        int scp_r = 0;
        if (kind == 0) {
            auto er = solve_exact_certified_stop_socp(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
            acc = std::move(er.acc);
            scp_r = er.scp_rounds;
            if (er.infeasible) ++infeas;
            if (er.scp_rounds > 0) ++scp_steps;
            if (er.used_brk_ref) ++brk_steps;
            if (er.used_bisect) ++bis_steps;
        } else if (kind == 1) {
            build_stop_curve_cons(pos, vel, am, sc.d_safe, sc.r_safe, sc.dt, grid, 13,
                                  std::numeric_limits<double>::infinity(), false, edges, lcons);
            auto sr = solve_coupled_ball_socp_qoco(a_nom, am, edges_local_to_gen(edges, lcons));
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (kind == 2 || kind == 3) {
            auto sr = solve_wang_ames_cbf2017(pos, vel, (kind == 2 && !sc.goals.empty()) ? make_pd() : a_nom,
                                              am, sc.d_safe, sc.r_safe, grid, p1 > 0 ? p1 : 1.0, p2 > 0.5 ? 3 : 1);
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (kind == 4) {
            double tau = p1 > 0 ? p1 : 2.5, tau_trk = p2 > 0 ? p2 : 0.20;
            for (int i = 0; i < N; ++i) {
                Vec3 vp{};
                if (!sc.goals.empty()) {
                    Vec3 dg = sc.goals[i] - pos[i]; double d = norm(dg);
                    vp = (d > 1e-6) ? (dg * (std::min(v_term, d * 2.0 * omega0) / d)) : Vec3{};
                } else {
                    Vec3 fg = a_nom[i] + vel[i] * (2.0 * omega0); double fn = norm(fg);
                    vp = (fn > 1e-6) ? (fg * (v_term * std::tanh(fn / am[i]) / fn)) : Vec3{};
                }
                Vec3 vc = orca3d::compute_orca_vel(i, pos, vel, vp, sc.d_safe, sc.r_safe, v_term, tau, sc.dt, grid);
                acc[i] = clip_ball((vc - vel[i]) / tau_trk, am[i]);
            }
        } else if (kind == 5) {
            for (int i = 0; i < N; ++i) {
                Vec3 pdes{};
                if (!sc.goals.empty()) pdes = sc.goals[i];
                else {
                    Vec3 fg = a_nom[i] + vel[i] * (2.0 * omega0); double fn = norm(fg);
                    pdes = (fn > 1e-6) ? (pos[i] + fg * (1.2 / fn)) : pos[i];
                }
                LocalCons lc;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    Vec3 df = pos[i] - pos[j]; double d = norm(df);
                    if (d > 6.0) continue;
                    lc.rows.push_back(df / std::max(d, 1e-8)); lc.rhs.push_back(0.5 * (sc.d_safe - d));
                }
                for (const auto& obs : grid.obstacles) {
                    auto sg = obs.sdf_and_grad(pos[i]);
                    if (sg.dist > 3.0) continue;
                    lc.rows.push_back(sg.grad); lc.rhs.push_back(sc.r_safe - sg.dist);
                }
                for (int ax = 0; ax < 3; ++ax) {
                    Vec3 e0{}; e0[ax] = 1.0; lc.rows.push_back(e0); lc.rhs.push_back((grid.lo[ax] + sc.r_safe) - pos[i][ax]);
                    Vec3 e1{}; e1[ax] = -1.0; lc.rows.push_back(e1); lc.rhs.push_back(pos[i][ax] - (grid.hi[ax] - sc.r_safe));
                }
                Vec3 dp = pdes - pos[i], ds{}; double viol = 0.0;
                if (solve_local_ball_socp_qoco(dp, lc, std::max(norm(dp), 0.1), ds, viol)) { ++infeas; ds = Vec3{}; }
                acc[i] = clip_ball(ds * kp_pd - vel[i] * kd_pd, am[i]);
            }
        } else if (kind == 6 || kind == 7) {
            auto sr = solve_hocbf_2022(pos, vel, (kind == 6 && !sc.goals.empty()) ? make_pd() : a_nom,
                                       am, sc.d_safe, sc.r_safe, grid, (p1 > 0 ? p1 : 2.0) * omega0);
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (kind == 8) {
            auto sr = solve_backup_cbf_rollout(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid,
                                               p1 > 0 ? p1 : 0.80, p2 > 0 ? static_cast<int>(p2) : 8);
            acc = std::move(sr.acc);
            if (sr.infeasible) ++infeas;
        } else if (kind == 9) {
            for (int i = 0; i < N; ++i) {
                Vec3 fatt = !sc.goals.empty() ? (sc.goals[i] - pos[i]) * kp_pd : (a_nom[i] + vel[i] * (2.0 * omega0));
                acc[i] = compute_apf_acc(i, pos, vel, fatt, am[i], omega0, sc.d_safe, sc.r_safe, grid);
            }
        } else if (kind == 10) {
            Vec3 pref = (sc.name == "narrow_passage") ? Vec3{3.35, 0.0, 2.75} : Vec3{4.15, 2.2, 4.1};
            for (int i = 0; i < N; ++i)
                acc[i] = compute_olfati_saber_acc(i, pos, vel, !sc.goals.empty() ? sc.goals[i] : pref, Vec3{}, am[i], omega0, sc.d_safe, sc.r_safe, grid);
        } else if (kind == 11) {
            double alpha_diff = std::pow((p1 > 0 ? p1 : 0.10) * L_dom, 2);
            for (int id = 0; id < grid.n_free; ++id) { double e = std::max(0.0, phis[0][id] - rbs[0][id]); hs[id] = e * e; }
            solve_hedac_pde(grid, alpha_diff, hs, hu);
            grid.gradient_free(hu, grad_buf);
            std::vector<Vec3> hn(N);
            for (int i = 0; i < N; ++i) {
                Vec3 g = grid.sample_vec(grad_buf, pos[i]); double gn = norm(g);
                hn[i] = ((gn > 1e-12) ? (g * (am[i] / gn)) : Vec3{}) - vel[i] * (2.0 * omega0);
            }
            auto er = solve_exact_certified_stop_socp(pos, vel, hn, am, sc.d_safe, sc.r_safe, sc.dt, grid);
            acc = std::move(er.acc);
            scp_r = er.scp_rounds;
            if (er.infeasible) ++infeas;
            if (er.scp_rounds > 0) ++scp_steps;
            if (er.used_brk_ref) ++brk_steps;
            if (er.used_bisect) ++bis_steps;
        }
        auto sk1 = Clock::now();
        double sms = std::chrono::duration<double, std::milli>(sk1 - sk0).count();
        step_times.push_back(sms);
        if (tr) {
            tr->t.push_back(t);
            tr->d_min.push_back(d_now);
            tr->obs_min.push_back(o_now < 1e20 ? o_now : 999.0);
            tr->wall_min.push_back(w_now);
            tr->mean_R.push_back(mr);
            tr->crossed.push_back(cr_now);
            tr->scp_rounds.push_back(scp_r);
            tr->step_ms.push_back(sms);
            if (k % frame_stride == 0 || k == n_steps) {
                tr->frames_t.push_back(t);
                tr->frames_pos.push_back(pos);
            }
        }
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
    std::sort(step_times.begin(), step_times.end());
    SeedRow r;
    r.task = sc.name; r.method = label; r.seed = seed; r.calls = n_steps + 1;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0;
    r.obs_lb_mm = std::isfinite(cl.obs_lb) ? cl.obs_lb * 1000.0 : 9999.0;
    r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.N = N; r.t_cross = t_cross;
    if (sc.name == "narrow_passage" || sc.name == "maze_3d") {
        double thr = (sc.name == "narrow_passage") ? 0.5 : 2.3;
        int cnt = 0; for (int i = 0; i < N; ++i) if (pos[i].x > thr) ++cnt;
        r.crossed = cnt;
    }
    if (!sc.goals.empty()) {
        double s = 0.0; for (int i = 0; i < N; ++i) s += norm(pos[i] - sc.goals[i]);
        r.gerr = s / N;
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    double st = 0.0; for (double v : step_times) st += v;
    r.mean_step_ms = st / step_times.size();
    r.p95_step_ms = step_times[static_cast<size_t>(0.95 * (step_times.size() - 1))];
    bool safe_ok = (r.infeas == 0 && r.pair_lb_mm >= -1.0 && (r.obs_lb_mm > 9000.0 || r.obs_lb_mm >= -1.0) && r.wall_lb_mm >= -1.0);
    if (!sc.goals.empty()) r.adapted = safe_ok && (r.gerr < 0.25);
    else r.adapted = safe_ok && (r.crossed == N);
    return r;
}

static SeedRow run_cov(const Scenario& sc, int kind, const std::string& label, int seed,
                       double p1 = 0.10, double smc_lam = -1.0, Trace* tr = nullptr,
                       std::vector<double>* out_duty = nullptr) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom(), omega0 = std::sqrt(sc.a_max / L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> am(N, sc.a_max), phi_tilde;
    sc.eval_phi_batch(0, grid.free_pts, 0.0, phi_tilde);
    grid.normalize_inplace(phi_tilde);
    Smc3D smc; smc.init(grid, phi_tilde, 8);
    ForgettingMemory mem;
    std::vector<double> psi, rho_buf, rhs_buf(grid.n_free), hu(grid.n_free, 0.0), hs(grid.n_free), step_times;
    std::vector<Vec3> grad_buf, a_nom(N), centroids(N);
    std::vector<uint8_t> visited(grid.n_free, 0);
    std::vector<double> site_visits(sc.patrol_sites.size(), 0.0);
    std::vector<int> all_idx(N); for (int i = 0; i < N; ++i) all_idx[i] = i;
    double lam_task = sc.lam_fn(0, 0.0), lam_smc = (smc_lam >= 0.0) ? smc_lam : lam_task;
    double Ep = 0.0, Es = 0.0, Jsum = 0.0;
    int infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0, vis_cnt = 0;
    ExactClearance cl;

    for (int k = 0; k <= n_steps; ++k) {
        auto sk0 = Clock::now();
        grid.deposit_agents(pos, all_idx, 0.5 * sc.d_safe, rho_buf);
        const auto& rb = mem.update(rho_buf, lam_task, sc.dt);
        for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_tilde[id] - rb[id];
        grid.solve_pure_neumann_poisson(rhs_buf, psi);
        Ep = grid.compute_energy(phi_tilde, rb, psi);
        Es = smc.update_and_metric(pos, lam_smc, sc.dt);
        Jsum += compute_lloyd_centroids(grid, phi_tilde, pos, sc.group_ids, 0, centroids);
        double vis_r2 = 0.68 * 0.68;
        for (size_t q = 0; q < grid.free_pts.size(); ++q) {
            if (visited[q]) continue;
            for (int i = 0; i < N; ++i) if (norm2(grid.free_pts[q] - pos[i]) <= vis_r2) { visited[q] = 1; ++vis_cnt; break; }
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
        } else if (kind == 2) {
            for (int i = 0; i < N; ++i) {
                Vec3 B = smc.compute_B(pos[i]); double bn = norm(B);
                a_nom[i] = ((bn > 1e-12) ? (B * (-sc.a_max / bn)) : Vec3{}) - vel[i] * (2.0 * omega0);
            }
        } else if (kind == 3) {
            double alpha_diff = std::pow(p1 * L_dom, 2);
            for (int id = 0; id < grid.n_free; ++id) { double e = std::max(0.0, phi_tilde[id] - rb[id]); hs[id] = e * e; }
            solve_hedac_pde(grid, alpha_diff, hs, hu);
            grid.gradient_free(hu, grad_buf);
            for (int i = 0; i < N; ++i) {
                Vec3 g = grid.sample_vec(grad_buf, pos[i]); double gn = norm(g);
                a_nom[i] = ((gn > 1e-12) ? (g * (sc.a_max / gn)) : Vec3{}) - vel[i] * (2.0 * omega0);
            }
        } else {
            double kp = omega0 * omega0 * 2.0, kd = 2.0 * std::sqrt(kp);
            for (int i = 0; i < N; ++i) a_nom[i] = (centroids[i] - pos[i]) * kp - vel[i] * kd;
        }
        auto er = solve_exact_certified_stop_socp(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
        auto sk1 = Clock::now();
        double sms = std::chrono::duration<double, std::milli>(sk1 - sk0).count();
        step_times.push_back(sms);
        if (er.infeasible) ++infeas;
        if (er.scp_rounds > 0) ++scp_steps;
        if (er.used_brk_ref) ++brk_steps;
        if (er.used_bisect) ++bis_steps;
        if (tr) {
            tr->t.push_back(k * sc.dt);
            tr->E_pois.push_back(Ep);
            tr->E_smc.push_back(Es);
            tr->vis_pct.push_back(100.0 * vis_cnt / std::max(grid.n_free, 1));
            tr->scp_rounds.push_back(er.scp_rounds);
            tr->step_ms.push_back(sms);
            if (k % 4 == 0 || k == n_steps) { tr->frames_t.push_back(k * sc.dt); tr->frames_pos.push_back(pos); }
        }
        if (k < n_steps) {
            update_exact_step_clearance(pos, vel, er.acc, grid, sc.d_safe, sc.r_safe, sc.dt, cl);
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + er.acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + er.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }
    auto t1 = Clock::now();
    std::sort(step_times.begin(), step_times.end());
    SeedRow r;
    r.task = sc.name; r.method = label; r.seed = seed; r.calls = n_steps + 1; r.N = N;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0; r.obs_lb_mm = cl.obs_lb * 1000.0; r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.E_pois_final = Ep; r.E_smc_final = Es; r.J_cvt_avg = Jsum / (n_steps + 1);
    r.vis_pct = 100.0 * vis_cnt / std::max(grid.n_free, 1);
    if (!sc.patrol_sites.empty()) {
        double tot = 0.0, wtot = 0.0, tv = 0.0;
        for (double v : site_visits) tot += v;
        for (auto& st : sc.patrol_sites) wtot += st.weight;
        if (out_duty) out_duty->assign(sc.patrol_sites.size(), 0.0);
        for (size_t i = 0; i < sc.patrol_sites.size(); ++i) {
            double d = tot > 0 ? site_visits[i] / tot : 0.0;
            if (out_duty) (*out_duty)[i] = d;
            tv += std::abs(d - sc.patrol_sites[i].weight / wtot);
        }
        r.duty_tv = 0.5 * tv;
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    double st = 0.0; for (double v : step_times) st += v;
    r.mean_step_ms = st / step_times.size();
    r.p95_step_ms = step_times[static_cast<size_t>(0.95 * (step_times.size() - 1))];
    bool safe_ok = (r.infeas == 0 && r.pair_lb_mm >= -1.0 && r.obs_lb_mm >= -1.0 && r.wall_lb_mm >= -1.0);
    if (sc.name == "ergodic_search") r.adapted = safe_ok && (r.vis_pct >= 40.0) && (r.E_pois_final < 0.002);
    else r.adapted = safe_ok && (r.vis_pct >= 20.0) && (r.duty_tv < 0.30);
    return r;
}

static SeedRow run_dens(const Scenario& sc, int kind, const std::string& label, int seed, double p = 2.0, Trace* tr = nullptr) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int n_init = static_cast<int>(sc.init_pos.size());
    int n_join = 0; for (auto& ev : sc.pop_events) if (ev.kind == PopEvent::Kind::Join) n_join += static_cast<int>(ev.new_positions.size());
    const int n_cap = n_init + n_join;
    std::vector<Vec3> pos(n_cap), vel(n_cap);
    std::vector<uint8_t> active(n_cap, 0), triggered(sc.pop_events.size(), 0);
    std::vector<int> gids(n_cap, 0);
    for (int i = 0; i < n_init; ++i) { pos[i] = sc.init_pos[i]; active[i] = 1; gids[i] = sc.group_ids[i]; }
    int n_spawned = n_init;
    std::vector<ForgettingMemory> g_mems(sc.n_groups);
    std::vector<std::vector<double>> g_psi(sc.n_groups), phis, rbs, hus(sc.n_groups, std::vector<double>(grid.n_free, 0.0));
    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free), hs(grid.n_free), step_times;
    std::vector<Vec3> grad_buf;
    ExactClearance cl;
    Vec3 nL = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, 32.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 nR = Mat3::rot_axis_angle({0.0, 1.0, 0.0}, -32.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 n1 = Mat3::rot_axis_angle({1.0, 0.4, 0.0}, 24.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    Vec3 nDJ = Mat3::rot_axis_angle({1.0, 0.25, 0.0}, 22.0 * M_PI / 180.0) * Vec3{0.0, 0.0, 1.0};
    double Ep = 0.0, Jsum = 0.0, dual_rms = -1.0, mov_acc = 0.0, mov_end = -1.0, dj_tail = -1.0;
    int dual_inb = -1, mov_cnt = 0, infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        auto sk0 = Clock::now();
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
        std::vector<int> act_idx, g_act; std::vector<Vec3> p_act, v_act; std::vector<double> am;
        for (int i = 0; i < n_cap; ++i) if (active[i]) {
            act_idx.push_back(i); p_act.push_back(pos[i]); v_act.push_back(vel[i]);
            g_act.push_back(gids[i]); am.push_back(sc.group_a_max(gids[i]));
        }
        int N = static_cast<int>(act_idx.size());
        std::vector<Vec3> a_nom(N);
        compute_una_nom(sc, grid, p_act, v_act, g_act, t, g_mems, g_psi, phi_buf, rho_buf, rhs_buf, grad_buf, a_nom, Ep, &phis, &rbs);
        std::vector<Vec3> centroids(N); double jc = 0.0;
        for (int g = 0; g < sc.n_groups; ++g) jc += compute_lloyd_centroids(grid, phis[g], p_act, g_act, g, centroids);
        Jsum += jc;
        if (kind == 1) {
            for (int i = 0; i < N; ++i) {
                double w0 = std::sqrt(am[i] / L_dom), kp = w0 * w0 * p, kd = 2.0 * std::sqrt(kp);
                a_nom[i] = (centroids[i] - p_act[i]) * kp - v_act[i] * kd;
            }
        } else if (kind == 2) {
            double ad = std::pow(p * L_dom, 2);
            for (int g = 0; g < sc.n_groups; ++g) {
                for (int id = 0; id < grid.n_free; ++id) { double e = std::max(0.0, phis[g][id] - rbs[g][id]); hs[id] = e * e; }
                solve_hedac_pde(grid, ad, hs, hus[g]);
                grid.gradient_free(hus[g], grad_buf);
                double amg = sc.group_a_max(g), w0 = std::sqrt(amg / L_dom);
                for (int i = 0; i < N; ++i) {
                    if (g_act[i] != g) continue;
                    Vec3 gr = grid.sample_vec(grad_buf, p_act[i]); double gn = norm(gr);
                    a_nom[i] = ((gn > 1e-12) ? (gr * (amg / gn)) : Vec3{}) - v_act[i] * (2.0 * w0);
                }
            }
        }
        double cur_ring_err = 0.0;
        if (sc.name == "grand_choreography") {
            if (t < 8.2) {
                double s2 = 0.0; for (auto& q : p_act) { double d = dist_to_torus(q, {0,0,3.2}, n1, 3.3); s2 += d*d; }
                cur_ring_err = std::sqrt(s2 / N);
            } else if (t < 14.0) {
                double s2 = 0.0; int inb = 0;
                for (auto& q : p_act) {
                    double d = std::min(dist_to_torus(q, {-2.95,-0.5,3.3}, nL, 1.95), dist_to_torus(q, {2.95,0.5,3.1}, nR, 1.95));
                    s2 += d*d; if (d <= 0.48) ++inb;
                }
                cur_ring_err = std::sqrt(s2 / N);
                if (std::abs(t - 13.20) < 1e-6) { dual_inb = inb; dual_rms = cur_ring_err; }
            } else if (t >= 21.84 - 1e-6) {
                Vec3 cT = grand_choreography_target_pos(t, true);
                Vec3 nT = Mat3::rot_axis_angle({0.3,1.0,0.0}, (20.0*M_PI/180.0)*std::sin(0.6*t)) * Vec3{0,0,1};
                double s2 = 0.0, mx = 0.0;
                for (auto& q : p_act) { double d = dist_to_torus(q, cT, nT, 2.25); s2 += d*d; mx = std::max(mx, d); }
                cur_ring_err = std::sqrt(s2 / N);
                mov_acc += s2 / N; ++mov_cnt;
                if (k == n_steps) mov_end = mx;
            }
        } else if (sc.name == "dropout_join" && t >= 16.0 - 1e-6) {
            for (auto& q : p_act) dj_tail = std::max(dj_tail, dist_to_torus(q, {0,0,3.2}, nDJ, 3.25));
        }
        auto er = solve_exact_certified_stop_socp(p_act, v_act, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
        auto sk1 = Clock::now();
        double sms = std::chrono::duration<double, std::milli>(sk1 - sk0).count();
        step_times.push_back(sms);
        if (er.infeasible) ++infeas;
        if (er.scp_rounds > 0) ++scp_steps;
        if (er.used_brk_ref) ++brk_steps;
        if (er.used_bisect) ++bis_steps;
        if (tr) {
            tr->t.push_back(t);
            tr->E_pois.push_back(Ep);
            tr->ring_err.push_back(cur_ring_err);
            tr->scp_rounds.push_back(er.scp_rounds);
            tr->step_ms.push_back(sms);
            if (std::abs(t - 5.5) < 1e-6 || std::abs(t - 13.2) < 1e-6 || std::abs(t - 18.0) < 1e-6 || k == n_steps) {
                tr->frames_t.push_back(t);
                tr->frames_pos.push_back(pos);
                tr->frames_act.push_back(active);
            }
        }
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
    std::sort(step_times.begin(), step_times.end());
    SeedRow r;
    r.task = sc.name; r.method = label; r.seed = seed; r.calls = n_steps + 1; r.N = n_init;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0; r.obs_lb_mm = std::isfinite(cl.obs_lb) ? cl.obs_lb * 1000.0 : 9999.0; r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.E_pois_final = Ep; r.J_cvt_avg = Jsum / (n_steps + 1);
    r.dual_inband = dual_inb; r.dual_rms_m = dual_rms;
    r.mov_rms_m = mov_cnt > 0 ? std::sqrt(mov_acc / mov_cnt) : -1.0; r.mov_end_max_m = mov_end;
    r.dj_tail_m = dj_tail;
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    double st = 0.0; for (double v : step_times) st += v;
    r.mean_step_ms = st / step_times.size();
    r.p95_step_ms = step_times[static_cast<size_t>(0.95 * (step_times.size() - 1))];
    bool safe_ok = (r.infeas == 0 && r.pair_lb_mm >= -1.0 && (r.obs_lb_mm > 9000.0 || r.obs_lb_mm >= -1.0) && r.wall_lb_mm >= -1.0);
    if (sc.name == "grand_choreography") r.adapted = safe_ok && (r.dual_inband == 18) && (r.mov_end_max_m < 1.0);
    else if (sc.name == "dropout_join") r.adapted = safe_ok && (r.dj_tail_m < 0.35);
    else r.adapted = safe_ok && (r.E_pois_final < 0.01);
    return r;
}

static SeedRow run_herd(int kind, const std::string& label, int seed, double r_a = 0.90, Trace* tr = nullptr, std::vector<Vec3>* out_sheep = nullptr) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    Scenario sc = perturb_seed(make_herding_3d(24, 24, 12), seed);
    Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom(), omega0 = std::sqrt(sc.a_max / L_dom);
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt)), N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{}), sheep = sc.sheep_init;
    std::vector<double> am(N, sc.a_max), phi_buf, rho_buf, rhs_buf(grid.n_free), psi, step_times;
    std::vector<Vec3> grad_buf, hflux, a_nom(N);
    std::vector<int> all_idx(N); for (int i = 0; i < N; ++i) all_idx[i] = i;
    ForgettingMemory mem; ExactClearance cl;
    int infeas = 0, scp_steps = 0, brk_steps = 0, bis_steps = 0;
    for (int k = 0; k <= n_steps; ++k) {
        auto sk0 = Clock::now();
        double md = 0.0; int cap = 0;
        for (auto& sp : sheep) { double d = norm(sp - sc.herding_goal); md += d; if (d <= sc.herding_goal_radius) ++cap; }
        md /= sheep.size();
        if (kind == 0) {
            herding_phi_and_flux(grid.free_pts, sheep, sc.herding_goal, phi_buf, hflux);
            grid.normalize_inplace(phi_buf);
            grid.deposit_agents(pos, all_idx, 0.5 * sc.d_safe, rho_buf);
            const auto& rb = mem.update(rho_buf, sc.lam_fn(0, k * sc.dt), sc.dt);
            for (int id = 0; id < grid.n_free; ++id) rhs_buf[id] = phi_buf[id] - rb[id];
            grid.solve_pure_neumann_poisson(rhs_buf, psi);
            grid.gradient_free(psi, grad_buf);
            double sv = 1.0;
            for (int i = 0; i < N; ++i)
                a_nom[i] = compute_nom_vec(grid, grad_buf, 0.0, phi_buf, pos[i], vel[i], grid.sample_vec(hflux, pos[i]), sc.a_max, L_dom, false, sv, N);
        } else {
            a_nom = compute_strombom_herding_nom(pos, vel, sheep, sc.herding_goal, sc.a_max, omega0, r_a);
        }
        auto er = solve_exact_certified_stop_socp(pos, vel, a_nom, am, sc.d_safe, sc.r_safe, sc.dt, grid);
        auto sk1 = Clock::now();
        double sms = std::chrono::duration<double, std::milli>(sk1 - sk0).count();
        step_times.push_back(sms);
        if (er.infeasible) ++infeas;
        if (er.scp_rounds > 0) ++scp_steps;
        if (er.used_brk_ref) ++brk_steps;
        if (er.used_bisect) ++bis_steps;
        if (tr) { tr->t.push_back(k * sc.dt); tr->herd_d.push_back(md); tr->herd_cap.push_back(cap); tr->step_ms.push_back(sms); }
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
    if (out_sheep) *out_sheep = sheep;
    double d1 = 0.0; int cap = 0;
    for (auto& sp : sheep) { double d = norm(sp - sc.herding_goal); d1 += d; if (d <= sc.herding_goal_radius) ++cap; }
    d1 /= sheep.size();
    auto t1 = Clock::now();
    std::sort(step_times.begin(), step_times.end());
    SeedRow r;
    r.task = sc.name; r.method = label; r.seed = seed; r.calls = n_steps + 1; r.N = N;
    r.infeas = infeas; r.scp_steps = scp_steps; r.brk_ref_steps = brk_steps; r.bisect_steps = bis_steps;
    r.pair_lb_mm = cl.pair_lb * 1000.0; r.wall_lb_mm = cl.wall_lb * 1000.0;
    r.herd_d1 = d1; r.herd_cap = cap;
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rt_factor = (sc.T * 1000.0) / std::max(r.wall_ms, 1e-6);
    double st = 0.0; for (double v : step_times) st += v;
    r.mean_step_ms = st / step_times.size();
    r.p95_step_ms = step_times[static_cast<size_t>(0.95 * (step_times.size() - 1))];
    r.adapted = (r.infeas == 0 && r.pair_lb_mm >= -1.0 && r.wall_lb_mm >= -1.0 && r.herd_cap >= 5);
    return r;
}

static void save_trace_json(const std::string& path, const std::string& task, const Scenario& sc,
                            const std::vector<std::pair<std::string, Trace>>& items, bool include_frames = true) {
    std::ofstream ofs(path);
    ofs << std::setprecision(6);
    ofs << "{\"task\":\"" << task << "\",\"d_safe\":" << sc.d_safe << ",\"r_safe\":" << sc.r_safe
        << ",\"lo\":[" << sc.lo.x << "," << sc.lo.y << "," << sc.lo.z << "]"
        << ",\"hi\":[" << sc.hi.x << "," << sc.hi.y << "," << sc.hi.z << "]"
        << ",\"obstacles\":";
    write_obstacles(ofs, sc.obstacles);
    if (!sc.goals.empty()) { ofs << ",\"goals\":"; write_vec3_arr(ofs, sc.goals); }
    ofs << ",\"series\":{";
    for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& [name, tr] = items[idx];
        ofs << "\"" << name << "\":{\"t\":"; write_double_arr(ofs, tr.t);
        if (!tr.d_min.empty()) { ofs << ",\"d_min\":"; write_double_arr(ofs, tr.d_min); }
        if (!tr.obs_min.empty()) { ofs << ",\"obs_min\":"; write_double_arr(ofs, tr.obs_min); }
        if (!tr.wall_min.empty()) { ofs << ",\"wall_min\":"; write_double_arr(ofs, tr.wall_min); }
        if (!tr.mean_R.empty()) { ofs << ",\"mean_R\":"; write_double_arr(ofs, tr.mean_R); }
        if (!tr.E_pois.empty()) { ofs << ",\"E_pois\":"; write_double_arr(ofs, tr.E_pois); }
        if (!tr.E_smc.empty()) { ofs << ",\"E_smc\":"; write_double_arr(ofs, tr.E_smc); }
        if (!tr.vis_pct.empty()) { ofs << ",\"vis_pct\":"; write_double_arr(ofs, tr.vis_pct); }
        if (!tr.ring_err.empty()) { ofs << ",\"ring_err\":"; write_double_arr(ofs, tr.ring_err); }
        if (!tr.herd_d.empty()) { ofs << ",\"herd_d\":"; write_double_arr(ofs, tr.herd_d); }
        if (!tr.crossed.empty()) {
            ofs << ",\"crossed\":[";
            for (size_t i = 0; i < tr.crossed.size(); ++i) ofs << tr.crossed[i] << (i + 1 < tr.crossed.size() ? "," : "");
            ofs << "]";
        }
        if (!tr.herd_cap.empty()) {
            ofs << ",\"herd_cap\":[";
            for (size_t i = 0; i < tr.herd_cap.size(); ++i) ofs << tr.herd_cap[i] << (i + 1 < tr.herd_cap.size() ? "," : "");
            ofs << "]";
        }
        if (include_frames && !tr.frames_pos.empty()) {
            ofs << ",\"frames_t\":"; write_double_arr(ofs, tr.frames_t);
            ofs << ",\"frames_pos\":[";
            for (size_t i = 0; i < tr.frames_pos.size(); ++i) {
                write_vec3_arr(ofs, tr.frames_pos[i]);
                if (i + 1 < tr.frames_pos.size()) ofs << ",";
            }
            ofs << "]";
        }
        ofs << "}" << (idx + 1 < items.size() ? "," : "");
    }
    ofs << "}}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "outputs/paper_data";
    std::vector<int> seeds = {0, 101, 102, 103, 104, 105, 106, 107, 108, 109};
    std::vector<SeedRow> all;

    // 1. Export clean seed=0 trajectories for Astra's minimalist vector figures
    {
        auto sc = make_antipodal_swap_nocurl();
        Trace tu, tl, tb, tc;
        run_nav(sc, 0, "Una (exact-SCP)", 0, 0, 0, &tu, 2);
        run_nav(sc, 1, "Una (legacy-13pt)", 0, 0, 0, &tl, 2);
        run_nav(sc, 8, "BackupCBF-2021", 0, 0.80, 8.0, &tb, 2);
        run_nav(sc, 2, "CBF-2017 (PD,h3)", 0, 1.0, 1.0, &tc, 2);
        save_trace_json(out_dir + "/fig_swap_nocurl.json", sc.name, sc,
                        {{"una_exact", tu}, {"una_legacy", tl}, {"backup_cbf", tb}, {"cbf2017_pd", tc}}, true);
    }
    {
        auto sc = make_crossing_14();
        Trace tu, to15, to25, tbvc;
        run_nav(sc, 0, "Una (exact-SCP)", 0, 0, 0, &tu, 2);
        run_nav(sc, 4, "ORCA-3D (t=1.5)", 0, 1.5, 0.20, &to15, 2);
        run_nav(sc, 4, "ORCA-3D (t=2.5)", 0, 2.5, 0.20, &to25, 2);
        run_nav(sc, 5, "BVC-3D", 0, 0, 0, &tbvc, 2);
        save_trace_json(out_dir + "/fig_crossing14.json", sc.name, sc,
                        {{"una_exact", tu}, {"orca_1p5", to15}, {"orca_2p5", to25}, {"bvc", tbvc}}, true);
    }
    {
        auto sc = make_maze_3d(24, 24, 12);
        Trace tu, th, tb;
        run_nav(sc, 0, "Una (exact-SCP)", 0, 0, 0, &tu, 4);
        run_nav(sc, 11, "HEDAC-2017 (0.10L)", 0, 0.10, 0, &th, 4);
        run_nav(sc, 5, "BVC-3D", 0, 0, 0, &tb, 4);
        save_trace_json(out_dir + "/fig_maze3d.json", sc.name, sc,
                        {{"una_exact", tu}, {"hedac", th}, {"bvc", tb}}, true);
    }
    {
        auto sc = make_ergodic_search(24, 24, 12);
        Trace tu, th, ts, tl;
        run_cov(sc, 0, "Una (exact-SCP)", 0, 0.10, -1, &tu);
        run_cov(sc, 3, "HEDAC-2017 (0.25L)", 0, 0.25, -1, &th);
        run_cov(sc, 2, "SMC-2011 (damped)", 0, 0.10, 0.0, &ts);
        run_cov(sc, 4, "Lloyd-CVT", 0, 0.10, 0.0, &tl);
        save_trace_json(out_dir + "/fig_ergodic.json", sc.name, sc,
                        {{"una_exact", tu}, {"hedac_025", th}, {"smc_damped", ts}, {"lloyd", tl}}, true);
    }
    {
        auto sc = make_persistent_patrol(24, 24, 12);
        std::vector<double> du, dh, ds, dl;
        run_cov(sc, 0, "Una", 0, 0.10, -1, nullptr, &du);
        run_cov(sc, 3, "HEDAC", 0, 0.10, -1, nullptr, &dh);
        run_cov(sc, 2, "SMC", 0, 0.10, 0.25, nullptr, &ds);
        run_cov(sc, 4, "Lloyd", 0, 0.10, 0.25, nullptr, &dl);
        std::ofstream ofs(out_dir + "/fig_patrol_duty.json");
        ofs << "{\"target\":[0.5,0.3,0.2],\"una\":"; write_double_arr(ofs, du);
        ofs << ",\"hedac\":"; write_double_arr(ofs, dh);
        ofs << ",\"smc\":"; write_double_arr(ofs, ds);
        ofs << ",\"lloyd\":"; write_double_arr(ofs, dl);
        ofs << "}\n";
    }
    {
        auto sc = make_grand_choreography(24, 24, 12, true);
        Trace tu, th, tl;
        run_dens(sc, 0, "Una (exact-SCP)", 0, 2.0, &tu);
        run_dens(sc, 2, "HEDAC-2017 (0.10L)", 0, 0.10, &th);
        run_dens(sc, 1, "Lloyd-CVT (4w0^2)", 0, 4.0, &tl);
        save_trace_json(out_dir + "/fig_choreo.json", sc.name, sc,
                        {{"una_exact", tu}, {"hedac", th}, {"lloyd_4", tl}}, true);
    }
    {
        auto sc = make_herding_3d(24, 24, 12);
        Trace tu, ts;
        std::vector<Vec3> su, ss;
        run_herd(0, "Una (exact-SCP)", 0, 0.90, &tu, &su);
        run_herd(1, "Strombom-2014 (0.90)", 0, 0.90, &ts, &ss);
        save_trace_json(out_dir + "/fig_herding.json", sc.name, sc,
                        {{"una_exact", tu}, {"strombom", ts}}, false);
    }
    std::printf("[TRACE JSONS SAVED] %s/fig_*.json\n", out_dir.c_str());
    std::fflush(stdout);

    // 2. 10-seed cross-regime adaptability matrix across ALL 11 tasks
    for (int s : seeds) {
        std::printf("Running seed %d...\n", s); std::fflush(stdout);
        {
            auto sc = perturb_seed(make_antipodal_swap_curl(), s);
            all.push_back(run_nav(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_nav(sc, 2, "CBF-2017 (PD,h3)", s, 1.0, 1.0));
            all.push_back(run_nav(sc, 6, "HOCBF-2022 (PD,2w0)", s, 2.0));
            all.push_back(run_nav(sc, 8, "BackupCBF-2021", s, 0.80, 8.0));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=2.5)", s, 2.5, 0.20));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=1.5)", s, 1.5, 0.20));
            all.push_back(run_nav(sc, 5, "BVC-3D", s));
            all.push_back(run_nav(sc, 9, "APF-1986", s));
            all.push_back(run_nav(sc, 10, "Flock-2006", s));
        }
        {
            auto sc = perturb_seed(make_antipodal_swap_nocurl(), s);
            all.push_back(run_nav(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_nav(sc, 1, "Una (legacy-13pt)", s));
            all.push_back(run_nav(sc, 8, "BackupCBF-2021", s, 0.80, 8.0));
        }
        {
            auto sc = perturb_seed(make_crossing_14(), s);
            all.push_back(run_nav(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_nav(sc, 2, "CBF-2017 (PD,h3)", s, 1.0, 1.0));
            all.push_back(run_nav(sc, 6, "HOCBF-2022 (PD,2w0)", s, 2.0));
            all.push_back(run_nav(sc, 8, "BackupCBF-2021", s, 0.80, 8.0));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=1.5)", s, 1.5, 0.20));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=2.5)", s, 2.5, 0.20));
            all.push_back(run_nav(sc, 5, "BVC-3D", s));
        }
        {
            auto sc = perturb_seed(make_narrow_passage(24, 24, 12), s);
            all.push_back(run_nav(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_nav(sc, 2, "CBF-2017 (Pois,h3)", s, 1.0, 1.0));
            all.push_back(run_nav(sc, 6, "HOCBF-2022 (Pois,2w0)", s, 2.0));
            all.push_back(run_nav(sc, 11, "HEDAC-2017 (0.10L)", s, 0.10));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=1.5)", s, 1.5, 0.20));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=2.5)", s, 2.5, 0.20));
            all.push_back(run_nav(sc, 5, "BVC-3D", s));
        }
        {
            auto sc = perturb_seed(make_maze_3d(24, 24, 12), s);
            all.push_back(run_nav(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_nav(sc, 2, "CBF-2017 (Pois,h3)", s, 1.0, 1.0));
            all.push_back(run_nav(sc, 6, "HOCBF-2022 (Pois,2w0)", s, 2.0));
            all.push_back(run_nav(sc, 11, "HEDAC-2017 (0.10L)", s, 0.10));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=1.5)", s, 1.5, 0.20));
            all.push_back(run_nav(sc, 4, "ORCA-3D (t=2.5)", s, 2.5, 0.20));
            all.push_back(run_nav(sc, 5, "BVC-3D", s));
        }
        {
            auto sc = perturb_seed(make_ergodic_search(24, 24, 12), s);
            all.push_back(run_cov(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_cov(sc, 3, "HEDAC-2017 (0.25L)", s, 0.25));
            all.push_back(run_cov(sc, 2, "SMC-2011 (damped)", s, 0.10, 0.0));
            all.push_back(run_cov(sc, 4, "Lloyd-CVT", s));
        }
        {
            auto sc = perturb_seed(make_persistent_patrol(24, 24, 12), s);
            all.push_back(run_cov(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_cov(sc, 3, "HEDAC-2017 (0.10L)", s, 0.10));
            all.push_back(run_cov(sc, 2, "SMC-2011 (damp,0.25)", s, 0.10, 0.25));
            all.push_back(run_cov(sc, 4, "Lloyd-CVT", s));
        }
        {
            auto sc = perturb_seed(make_grand_choreography(24, 24, 12, true), s);
            all.push_back(run_dens(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_dens(sc, 2, "HEDAC-2017 (0.10L)", s, 0.10));
            all.push_back(run_dens(sc, 1, "Lloyd-CVT (4w0^2)", s, 4.0));
        }
        {
            auto sc = perturb_seed(make_dropout_join(24, 24, 12), s);
            all.push_back(run_dens(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_dens(sc, 2, "HEDAC-2017 (0.10L)", s, 0.10));
            all.push_back(run_dens(sc, 1, "Lloyd-CVT (4w0^2)", s, 4.0));
        }
        {
            auto sc = perturb_seed(make_heterogeneous_dual(24, 24, 12), s);
            all.push_back(run_dens(sc, 0, "Una (exact-SCP)", s));
            all.push_back(run_dens(sc, 2, "HEDAC-2017 (0.10L)", s, 0.10));
            all.push_back(run_dens(sc, 1, "Lloyd-CVT (4w0^2)", s, 4.0));
        }
        {
            all.push_back(run_herd(0, "Una (exact-SCP)", s));
            all.push_back(run_herd(1, "Strombom-2014 (0.90)", s, 0.90));
        }
    }

    // Save raw 10-seed JSON
    std::ofstream ofs(out_dir + "/multiseed_10.json");
    ofs << std::setprecision(6) << "[\n";
    for (size_t i = 0; i < all.size(); ++i) {
        const auto& r = all[i];
        ofs << "  {\"task\":\"" << r.task << "\",\"method\":\"" << r.method
            << "\",\"seed\":" << r.seed << ",\"calls\":" << r.calls
            << ",\"infeas\":" << r.infeas << ",\"scp_steps\":" << r.scp_steps
            << ",\"brk_ref_steps\":" << r.brk_ref_steps << ",\"bisect_steps\":" << r.bisect_steps
            << ",\"pair_lb_mm\":" << r.pair_lb_mm << ",\"obs_lb_mm\":" << r.obs_lb_mm
            << ",\"wall_lb_mm\":" << r.wall_lb_mm
            << ",\"crossed\":" << r.crossed << ",\"N\":" << r.N << ",\"t_cross\":" << r.t_cross
            << ",\"gerr\":" << r.gerr << ",\"E_pois\":" << r.E_pois_final
            << ",\"E_smc\":" << r.E_smc_final << ",\"J_cvt\":" << r.J_cvt_avg
            << ",\"vis_pct\":" << r.vis_pct << ",\"duty_tv\":" << r.duty_tv
            << ",\"dual_inband\":" << r.dual_inband << ",\"dual_rms_m\":" << r.dual_rms_m
            << ",\"mov_rms_m\":" << r.mov_rms_m << ",\"mov_end_max_m\":" << r.mov_end_max_m
            << ",\"dj_tail_m\":" << r.dj_tail_m
            << ",\"herd_d1\":" << r.herd_d1 << ",\"herd_cap\":" << r.herd_cap
            << ",\"mean_step_ms\":" << r.mean_step_ms << ",\"p95_step_ms\":" << r.p95_step_ms
            << ",\"rt_factor\":" << r.rt_factor
            << ",\"adapted\":" << (r.adapted ? "true" : "false")
            << "}" << (i + 1 < all.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    std::printf("[MULTISEED SAVED] %s/multiseed_10.json (%zu rows)\n", out_dir.c_str(), all.size());
    return 0;
}
