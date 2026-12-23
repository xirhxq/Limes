#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hg/field.hpp"
#include "hg/math3d.hpp"
#include "hg/runner.hpp"
#include "hg/scenarios.hpp"
#include "hg/socp_qoco.hpp"
#include "hg/stop_curve.hpp"

namespace {

using hg::Vec3;

std::vector<std::vector<Vec3>> trace_streamlines(
    const hg::Grid3D& grid,
    const std::vector<Vec3>& grad_free,
    const hg::Scenario& sc,
    double t,
    const std::vector<Vec3>& seeds,
    double a_max,
    double L_dom,
    double ds = 0.14,
    int max_steps = 110
) {
    const double force_scale = a_max * L_dom * L_dom;
    auto vel_dir = [&](const Vec3& p) -> Vec3 {
        Vec3 g = grid.sample_vec(grad_free, p) * force_scale;
        double gn = hg::norm(g);
        if (gn > a_max && gn > 1e-12) g = g * (a_max / gn);
        Vec3 f = sc.flux_fn(0, p, t) * (a_max * 0.65);
        Vec3 v = g + f;
        double vn = hg::norm(v);
        return (vn > 1e-6) ? (v / vn) : Vec3{};
    };

    auto inside_free = [&](const Vec3& p) -> bool {
        if (p.x < grid.lo.x + 0.12 || p.x > grid.hi.x - 0.12 ||
            p.y < grid.lo.y + 0.12 || p.y > grid.hi.y - 0.12 ||
            p.z < grid.lo.z + 0.12 || p.z > grid.hi.z - 0.12) return false;
        for (const auto& obs : grid.obstacles) {
            if (obs.sdf(p) <= 0.12) return false;
        }
        return true;
    };

    std::vector<std::vector<Vec3>> lines;
    lines.reserve(seeds.size());
    for (const Vec3& seed : seeds) {
        if (!inside_free(seed)) continue;
        std::vector<Vec3> line;
        line.reserve(max_steps + 1);
        Vec3 p = seed;
        line.push_back(p);
        for (int s = 0; s < max_steps; ++s) {
            Vec3 d1 = vel_dir(p);
            if (hg::norm2(d1) < 1e-8) break;
            Vec3 pm = p + d1 * (0.5 * ds);
            if (!inside_free(pm)) break;
            Vec3 d2 = vel_dir(pm);
            if (hg::norm2(d2) < 1e-8) break;
            Vec3 pn = p + d2 * ds;
            if (!inside_free(pn)) break;
            if (s > 10 && hg::norm(pn - line[line.size() - 8]) < 0.18 * ds) break;
            p = pn;
            line.push_back(p);
        }
        if (line.size() >= 6) lines.push_back(std::move(line));
    }
    return lines;
}

void write_vec3(std::ofstream& ofs, const Vec3& v) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "[%.4f,%.4f,%.4f]", v.x, v.y, v.z);
    ofs << buf;
}

// Collapse 3D free-node scalar field vertically onto (nx, ny) max-projection normalized to [0, 1]
std::vector<double> project_xy_norm(const hg::Grid3D& grid, const std::vector<double>& field) {
    std::vector<double> out(grid.nx * grid.ny, 0.0);
    double mx = 1e-12;
    for (int ix = 0; ix < grid.nx; ++ix) {
        for (int iy = 0; iy < grid.ny; ++iy) {
            double best = 0.0;
            for (int iz = 0; iz < grid.nz; ++iz) {
                int nid = grid.node_id[grid.flat(ix, iy, iz)];
                if (nid >= 0) best = std::max(best, field[nid]);
            }
            out[ix * grid.ny + iy] = best;
            mx = std::max(mx, best);
        }
    }
    for (double& v : out) v /= mx;
    return out;
}

void write_obstacles(std::ofstream& ofs, const std::vector<hg::Obstacle>& obstacles) {
    ofs << "  \"obstacles\":[\n";
    for (size_t oi = 0; oi < obstacles.size(); ++oi) {
        const auto& o = obstacles[oi];
        if (o.kind == hg::Obstacle::Kind::Box) {
            ofs << "    {\"kind\":\"box\",\"lo\":"; write_vec3(ofs, o.lo);
            ofs << ",\"hi\":"; write_vec3(ofs, o.hi);
            ofs << ",\"rounding\":" << o.rounding << "}";
        } else {
            ofs << "    {\"kind\":\"cylinder\",\"cx\":" << o.cx << ",\"cy\":" << o.cy
                << ",\"radius\":" << o.radius << ",\"z_lo\":" << o.z_lo << ",\"z_hi\":" << o.z_hi << "}";
        }
        ofs << (oi + 1 < obstacles.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
}

void write_grid_2d(std::ofstream& ofs, const std::vector<double>& g) {
    ofs << "[";
    for (size_t i = 0; i < g.size(); ++i) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%.3f", g[i]);
        ofs << buf << (i + 1 < g.size() ? "," : "");
    }
    ofs << "]";
}

void export_scenario(
    const hg::Scenario& sc,
    const std::string& out_path,
    int stride,
    bool use_dt2,
    const std::vector<double>& stream_times,
    const std::vector<Vec3>& stream_seeds,
    bool save_target_choreo = false,
    bool save_target_hetero = false,
    int slice_stride = 0  // >0 saves 2D projected rho_bar & phi slices every slice_stride recorded frames
) {
    hg::Grid3D grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const double L_dom = grid.L_dom();
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int n_init = static_cast<int>(sc.init_pos.size());
    int n_join = 0;
    for (const auto& ev : sc.pop_events)
        if (ev.kind == hg::PopEvent::Kind::Join) n_join += static_cast<int>(ev.new_positions.size());
    const int n_cap = n_init + n_join;
    const int n_groups = sc.n_groups;
    const double sigma = 0.5 * sc.d_safe;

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

    std::vector<hg::ForgettingMemory> g_mems(n_groups);
    std::vector<std::vector<double>> g_psi(n_groups);
    std::vector<double> phi_buf(grid.n_free), rho_buf(grid.n_free), rhs_buf(grid.n_free);
    std::vector<Vec3> grad_buf, herd_flux_grid;
    std::vector<hg::EdgeCons> edges;
    std::vector<hg::LocalCons> local_cons;

    std::vector<double> rec_t, rec_min_pair, rec_stop_max;
    std::vector<std::vector<Vec3>> rec_pos, rec_vel, rec_sheep;
    std::vector<std::vector<uint8_t>> rec_act;
    std::vector<Vec3> rec_target;
    std::vector<std::vector<double>> rec_phi_xy, rec_rb_xy, rec_site_glow;
    std::vector<double> rec_slice_t;
    double global_min_pair = 1e30;
    int closest_rec_idx = 0;

    struct StreamSnap { double t; std::vector<std::vector<Vec3>> lines; };
    std::vector<StreamSnap> stream_snaps;
    std::vector<uint8_t> captured_snap(stream_times.size(), 0);

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        for (size_t ei = 0; ei < sc.pop_events.size(); ++ei) {
            const auto& ev = sc.pop_events[ei];
            if (!triggered[ei] && t >= ev.t - 1e-9) {
                triggered[ei] = 1;
                if (ev.kind == hg::PopEvent::Kind::Drop) {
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

        double min_pair = 1e30;
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                min_pair = std::min(min_pair, hg::norm(p_act[i] - p_act[j]));

        bool has_herd = (sc.context_aware && !sheep.empty());
        if (has_herd) {
            hg::herding_phi_and_flux(grid.free_pts, sheep, sc.herding_goal, phi_buf, herd_flux_grid);
            grid.normalize_inplace(phi_buf);
        }

        std::vector<Vec3> a_nom(N);
        std::vector<Vec3> last_grad0;
        std::vector<double> last_phi0, last_rb0;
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
            grid.gradient_free(g_psi[g], grad_buf);
            if (g == 0) {
                last_grad0 = grad_buf;
                if (slice_stride > 0 || !sc.patrol_sites.empty()) {
                    last_phi0 = phi_buf;
                    last_rb0 = rb;
                }
            }
            double amg = sc.group_a_max(g);
            int n_grp = static_cast<int>(idx_g.size());
            for (int i : idx_g) {
                Vec3 vf = has_herd ? grid.sample_vec(herd_flux_grid, p_act[i]) : sc.flux_fn(g, p_act[i], t);
                double sv = 1.0;
                a_nom[i] = hg::compute_nom_vec(grid, grad_buf, 0.0, phi_buf, p_act[i], v_act[i], vf, amg, L_dom, false, sv, n_grp);
            }
        }

        for (size_t si = 0; si < stream_times.size(); ++si) {
            if (!captured_snap[si] && t >= stream_times[si] - 0.5 * sc.dt) {
                captured_snap[si] = 1;
                stream_snaps.push_back({t, trace_streamlines(grid, last_grad0, sc, t, stream_seeds, sc.a_max, L_dom)});
            }
        }

        hg::build_stop_curve_cons(p_act, v_act, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, grid, 13,
                                  std::numeric_limits<double>::infinity(), use_dt2, edges, local_cons);
        auto gen = hg::edges_local_to_gen(edges, local_cons);
        auto sr = hg::solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);

        if (k % stride == 0 || k == n_steps) {
            int rec_idx = static_cast<int>(rec_t.size());
            rec_t.push_back(t);
            rec_pos.push_back(pos);
            rec_vel.push_back(vel);
            rec_act.push_back(active);
            rec_min_pair.push_back(min_pair);
            double smax = 0.0;
            for (int i = 0; i < N; ++i) smax = std::max(smax, hg::norm2(v_act[i]) / (2.0 * a_max_vec[i]));
            rec_stop_max.push_back(smax);
            if (has_herd) rec_sheep.push_back(sheep);
            if (save_target_choreo) {
                rec_target.push_back(hg::grand_choreography_target_pos(t, true));
            } else if (save_target_hetero) {
                rec_target.push_back({2.7 * std::sin(0.38 * t), 2.1 * std::sin(0.76 * t), 3.1 + 0.8 * std::cos(0.45 * t)});
            }
            if (!sc.patrol_sites.empty() && !last_rb0.empty()) {
                std::vector<double> glows;
                for (const auto& st : sc.patrol_sites) {
                    double mx = 0.0;
                    for (int id = 0; id < grid.n_free; ++id) {
                        if (hg::norm(grid.free_pts[id] - st.center) <= st.radius * 0.9)
                            mx = std::max(mx, last_rb0[id]);
                    }
                    glows.push_back(mx);
                }
                rec_site_glow.push_back(std::move(glows));
            }
            if (slice_stride > 0 && (rec_idx % slice_stride == 0) && !last_rb0.empty()) {
                rec_slice_t.push_back(t);
                rec_phi_xy.push_back(project_xy_norm(grid, last_phi0));
                rec_rb_xy.push_back(project_xy_norm(grid, last_rb0));
            }
            if (min_pair < global_min_pair) {
                global_min_pair = min_pair;
                closest_rec_idx = rec_idx;
            }
        }

        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                int aid = act_idx[i];
                Vec3 vn = v_act[i] + sr.acc[i] * sc.dt;
                pos[aid] = p_act[i] + v_act[i] * sc.dt + sr.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[aid] = vn;
            }
            if (has_herd) hg::step_sheep(sheep, p_act, sc.lo, sc.hi, sc.dt);
        }
    }

    // Normalize site_glow globally to [0, 1]
    if (!rec_site_glow.empty()) {
        double gmx = 1e-12;
        for (const auto& v : rec_site_glow) for (double x : v) gmx = std::max(gmx, x);
        for (auto& v : rec_site_glow) for (double& x : v) x /= gmx;
    }

    std::ofstream ofs(out_path);
    ofs << "{\n";
    ofs << "  \"name\":\"" << sc.name << "\",\n";
    ofs << "  \"N\":" << n_cap << ",\"n_groups\":" << n_groups
        << ",\"nx\":" << sc.nx << ",\"ny\":" << sc.ny << ",\"nz\":" << sc.nz
        << ",\"d_safe\":" << sc.d_safe << ",\"r_safe\":" << sc.r_safe << ",\"a_max\":" << sc.a_max
        << ",\"T\":" << sc.T << ",\"dt_rec\":" << (sc.dt * stride)
        << ",\"min_pair_global\":" << global_min_pair
        << ",\"closest_rec_idx\":" << closest_rec_idx << ",\n";
    ofs << "  \"bounds\":{\"lo\":"; write_vec3(ofs, sc.lo); ofs << ",\"hi\":"; write_vec3(ofs, sc.hi); ofs << "},\n";

    ofs << "  \"group_ids\":[";
    for (int i = 0; i < n_cap; ++i) ofs << gids[i] << (i + 1 < n_cap ? "," : "");
    ofs << "],\n";

    write_obstacles(ofs, sc.obstacles);

    if (!sc.patrol_sites.empty()) {
        ofs << "  \"patrol_sites\":[";
        for (size_t i = 0; i < sc.patrol_sites.size(); ++i) {
            ofs << "{\"c\":"; write_vec3(ofs, sc.patrol_sites[i].center);
            ofs << ",\"r\":" << sc.patrol_sites[i].radius << ",\"w\":" << sc.patrol_sites[i].weight << "}"
                << (i + 1 < sc.patrol_sites.size() ? "," : "");
        }
        ofs << "],\n";
        ofs << "  \"site_glow\":[";
        for (size_t f = 0; f < rec_site_glow.size(); ++f) {
            write_grid_2d(ofs, rec_site_glow[f]);
            if (f + 1 < rec_site_glow.size()) ofs << ",";
        }
        ofs << "],\n";
    }

    if (!sc.sheep_init.empty()) {
        ofs << "  \"herding_goal\":"; write_vec3(ofs, sc.herding_goal);
        ofs << ",\"herding_goal_radius\":" << sc.herding_goal_radius << ",\n";
        ofs << "  \"sheep\":[\n";
        for (size_t f = 0; f < rec_sheep.size(); ++f) {
            ofs << "    [";
            for (size_t j = 0; j < rec_sheep[f].size(); ++j) {
                write_vec3(ofs, rec_sheep[f][j]);
                if (j + 1 < rec_sheep[f].size()) ofs << ",";
            }
            ofs << "]" << (f + 1 < rec_sheep.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";
    }

    ofs << "  \"times\":[";
    for (size_t f = 0; f < rec_t.size(); ++f) {
        char buf[32]; std::snprintf(buf, sizeof(buf), "%.3f", rec_t[f]);
        ofs << buf << (f + 1 < rec_t.size() ? "," : "");
    }
    ofs << "],\n";

    ofs << "  \"min_pair\":[";
    for (size_t f = 0; f < rec_min_pair.size(); ++f) {
        char buf[32]; std::snprintf(buf, sizeof(buf), "%.4f", rec_min_pair[f]);
        ofs << buf << (f + 1 < rec_min_pair.size() ? "," : "");
    }
    ofs << "],\n";

    ofs << "  \"stop_max\":[";
    for (size_t f = 0; f < rec_stop_max.size(); ++f) {
        char buf[32]; std::snprintf(buf, sizeof(buf), "%.4f", rec_stop_max[f]);
        ofs << buf << (f + 1 < rec_stop_max.size() ? "," : "");
    }
    ofs << "],\n";

    if (!rec_target.empty()) {
        ofs << "  \"target\":[";
        for (size_t f = 0; f < rec_target.size(); ++f) { write_vec3(ofs, rec_target[f]); if (f + 1 < rec_target.size()) ofs << ","; }
        ofs << "],\n";
    }

    ofs << "  \"active\":[";
    for (size_t f = 0; f < rec_act.size(); ++f) {
        ofs << "[";
        for (int i = 0; i < n_cap; ++i) ofs << (int)rec_act[f][i] << (i + 1 < n_cap ? "," : "");
        ofs << "]" << (f + 1 < rec_act.size() ? "," : "");
    }
    ofs << "],\n";

    ofs << "  \"pos\":[\n";
    for (size_t f = 0; f < rec_pos.size(); ++f) {
        ofs << "    [";
        for (int i = 0; i < n_cap; ++i) { write_vec3(ofs, rec_pos[f][i]); if (i + 1 < n_cap) ofs << ","; }
        ofs << "]" << (f + 1 < rec_pos.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"vel\":[\n";
    for (size_t f = 0; f < rec_vel.size(); ++f) {
        ofs << "    [";
        for (int i = 0; i < n_cap; ++i) { write_vec3(ofs, rec_vel[f][i]); if (i + 1 < n_cap) ofs << ","; }
        ofs << "]" << (f + 1 < rec_vel.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    if (!rec_slice_t.empty()) {
        ofs << "  \"slice_t\":[";
        for (size_t i = 0; i < rec_slice_t.size(); ++i) {
            char buf[24]; std::snprintf(buf, sizeof(buf), "%.2f", rec_slice_t[i]);
            ofs << buf << (i + 1 < rec_slice_t.size() ? "," : "");
        }
        ofs << "],\n  \"phi_xy\":[";
        for (size_t i = 0; i < rec_phi_xy.size(); ++i) { write_grid_2d(ofs, rec_phi_xy[i]); if (i + 1 < rec_phi_xy.size()) ofs << ","; }
        ofs << "],\n  \"rb_xy\":[";
        for (size_t i = 0; i < rec_rb_xy.size(); ++i) { write_grid_2d(ofs, rec_rb_xy[i]); if (i + 1 < rec_rb_xy.size()) ofs << ","; }
        ofs << "],\n";
    }

    ofs << "  \"streamlines\":[\n";
    for (size_t si = 0; si < stream_snaps.size(); ++si) {
        ofs << "    {\"t\":" << stream_snaps[si].t << ",\"lines\":[\n";
        const auto& lines = stream_snaps[si].lines;
        for (size_t li = 0; li < lines.size(); ++li) {
            ofs << "      [";
            for (size_t pi = 0; pi < lines[li].size(); ++pi) {
                write_vec3(ofs, lines[li][pi]);
                if (pi + 1 < lines[li].size()) ofs << ",";
            }
            ofs << "]" << (li + 1 < lines.size() ? "," : "") << "\n";
        }
        ofs << "    ]}" << (si + 1 < stream_snaps.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";

    std::printf(
        "[EXPORT] %-20s -> %s | frames=%zu N=%d min_pair=%.4f slices=%zu snaps=%zu\n",
        sc.name.c_str(), out_path.c_str(), rec_t.size(), n_cap, global_min_pair, rec_slice_t.size(), stream_snaps.size()
    );
}

void export_unknown_maze(const std::string& out_path, double R_sens = 3.0) {
    hg::Scenario sc = hg::make_maze_3d(24, 24, 12);
    sc.T = 26.0;
    hg::Grid3D true_grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, sc.obstacles);
    const int total = sc.nx * sc.ny * sc.nz;
    std::vector<uint8_t> true_occ(total, 0), known_occ(total, 0);
    std::vector<double> disc_t(total, -1.0);
    for (int id = 0; id < total; ++id) if (!true_grid.free_mask[id]) true_occ[id] = 1;

    hg::Grid3D belief_grid(sc.lo, sc.hi, sc.nx, sc.ny, sc.nz, {});
    std::vector<double> psi_prev, phi_buf, rho_buf, rhs_buf;
    std::vector<Vec3> grad_buf;
    hg::ForgettingMemory mem;
    const int n_steps = static_cast<int>(std::llround(sc.T / sc.dt));
    const int N = static_cast<int>(sc.init_pos.size());
    std::vector<Vec3> pos = sc.init_pos, vel(N, Vec3{});
    std::vector<double> a_max_vec(N, sc.a_max);
    const double sigma = 0.5 * sc.d_safe;
    const double rs2 = R_sens * R_sens;

    std::vector<hg::EdgeCons> edges;
    std::vector<hg::LocalCons> local_cons;
    std::vector<double> rec_t;
    std::vector<std::vector<Vec3>> rec_pos, rec_vel;

    for (int k = 0; k <= n_steps; ++k) {
        double t = k * sc.dt;
        bool changed = false;
        for (int ix = 0; ix < sc.nx; ++ix) {
            for (int iy = 0; iy < sc.ny; ++iy) {
                for (int iz = 0; iz < sc.nz; ++iz) {
                    int id = true_grid.flat(ix, iy, iz);
                    if (!true_occ[id] || known_occ[id]) continue;
                    Vec3 vp{true_grid.xs[ix], true_grid.ys[iy], true_grid.zs[iz]};
                    for (int i = 0; i < N; ++i) {
                        if (hg::norm2(vp - pos[i]) <= rs2) {
                            known_occ[id] = 1;
                            disc_t[id] = t;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }
        if (changed) belief_grid.rebuild_from_occ(known_occ, psi_prev, mem.initialized ? &mem.rho_bar : nullptr);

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
        belief_grid.gradient_free(psi_prev, grad_buf);

        std::vector<Vec3> a_nom(N);
        double sv = 1.0;
        for (int i = 0; i < N; ++i)
            a_nom[i] = hg::compute_nom_vec(belief_grid, grad_buf, 0.0, phi_buf, pos[i], vel[i], Vec3{}, sc.a_max, L_dom, false, sv, N);

        std::vector<std::vector<uint8_t>> smask(true_grid.obstacles.size(), std::vector<uint8_t>(N, 0));
        for (size_t oi = 0; oi < true_grid.obstacles.size(); ++oi)
            for (int i = 0; i < N; ++i)
                smask[oi][i] = (true_grid.obstacles[oi].sdf(pos[i]) <= R_sens) ? 1 : 0;

        hg::build_stop_curve_cons(pos, vel, a_max_vec, sc.d_safe, sc.r_safe, sc.dt, true_grid, 13,
                                  std::numeric_limits<double>::infinity(), true, edges, local_cons, &smask);
        auto gen = hg::edges_local_to_gen(edges, local_cons);
        auto sr = hg::solve_coupled_ball_socp_qoco(a_nom, a_max_vec, gen);

        if (k % 2 == 0 || k == n_steps) {
            rec_t.push_back(t);
            rec_pos.push_back(pos);
            rec_vel.push_back(vel);
        }
        if (k < n_steps) {
            for (int i = 0; i < N; ++i) {
                Vec3 vn = vel[i] + sr.acc[i] * sc.dt;
                pos[i] = pos[i] + vel[i] * sc.dt + sr.acc[i] * (0.5 * sc.dt * sc.dt);
                vel[i] = vn;
            }
        }
    }

    // Export obstacle discovery timestamps for compact crystallization effect in Blender
    std::ofstream ofs(out_path);
    ofs << "{\n  \"name\":\"unknown_maze\",\"N\":" << N << ",\"T\":" << sc.T << ",\"dt_rec\":0.08,\n";
    ofs << "  \"goal_center\":[4.15,2.2,4.1],\"goal_ring_r\":1.35,\n";
    ofs << "  \"bounds\":{\"lo\":"; write_vec3(ofs, sc.lo); ofs << ",\"hi\":"; write_vec3(ofs, sc.hi); ofs << "},\n";
    write_obstacles(ofs, sc.obstacles);
    ofs << "  \"vox_size\":[" << true_grid.dx << "," << true_grid.dy << "," << true_grid.dz << "],\n";
    ofs << "  \"voxels\":[";
    bool first = true;
    for (int ix = 0; ix < sc.nx; ++ix) {
        for (int iy = 0; iy < sc.ny; ++iy) {
            for (int iz = 0; iz < sc.nz; ++iz) {
                int id = true_grid.flat(ix, iy, iz);
                if (!true_occ[id]) continue;
                if (!first) ofs << ",";
                first = false;
                char buf[96];
                std::snprintf(buf, sizeof(buf), "[%.3f,%.3f,%.3f,%.2f]",
                              true_grid.xs[ix], true_grid.ys[iy], true_grid.zs[iz], disc_t[id]);
                ofs << buf;
            }
        }
    }
    ofs << "],\n  \"times\":[";
    for (size_t f = 0; f < rec_t.size(); ++f) {
        char buf[24]; std::snprintf(buf, sizeof(buf), "%.3f", rec_t[f]);
        ofs << buf << (f + 1 < rec_t.size() ? "," : "");
    }
    ofs << "],\n  \"pos\":[\n";
    for (size_t f = 0; f < rec_pos.size(); ++f) {
        ofs << "    [";
        for (int i = 0; i < N; ++i) { write_vec3(ofs, rec_pos[f][i]); if (i + 1 < N) ofs << ","; }
        ofs << "]" << (f + 1 < rec_pos.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n  \"vel\":[\n";
    for (size_t f = 0; f < rec_vel.size(); ++f) {
        ofs << "    [";
        for (int i = 0; i < N; ++i) { write_vec3(ofs, rec_vel[f][i]); if (i + 1 < N) ofs << ","; }
        ofs << "]" << (f + 1 < rec_vel.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    std::printf("[EXPORT] %-20s -> %s | frames=%zu\n", "unknown_maze", out_path.c_str(), rec_t.size());
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : "film/data";
    std::string mode = (argc > 2) ? argv[2] : "all";
    std::filesystem::create_directories(out_dir);

    if (mode == "all" || mode == "heroes") {
        std::vector<Vec3> seeds;
        for (double y : {-3.6, -2.6, -1.7, -0.9, -0.25, 0.25, 0.9, 1.7, 2.6, 3.6})
            for (double z : {1.25, 2.15, 3.05})
                seeds.push_back({-4.4, y, z});
        for (int k = 0; k < 10; ++k) {
            double ang = 2.0 * M_PI * k / 10.0;
            seeds.push_back({1.2, 0.55 * std::cos(ang), 2.15 + 0.55 * std::sin(ang)});
        }
        export_scenario(hg::make_narrow_passage(24, 24, 12), out_dir + "/narrow_passage.json", 2, true, {2.0, 4.8, 9.5}, seeds);

        export_scenario(hg::make_crossing_14(), out_dir + "/crossing_14.json", 1, true, {}, {});

        std::vector<Vec3> cseeds;
        for (int k = 0; k < 12; ++k) {
            double ang = 2.0 * M_PI * k / 12.0;
            cseeds.push_back({3.25 * std::cos(ang), 3.25 * std::sin(ang), 3.1});
            cseeds.push_back({-2.95 + 1.85 * std::cos(ang), -0.5 + 1.85 * std::sin(ang), 3.3});
            cseeds.push_back({2.95 + 1.85 * std::cos(ang), 0.5 + 1.85 * std::sin(ang), 3.1});
        }
        export_scenario(hg::make_grand_choreography(24, 24, 12), out_dir + "/grand_choreography.json", 2, true, {4.5, 10.8, 24.5}, cseeds, true, false, 6);
    }

    if (mode == "all" || mode == "rest") {
        export_unknown_maze(out_dir + "/unknown_maze.json", 3.0);
        export_scenario(hg::make_ergodic_search(24, 24, 12), out_dir + "/ergodic_search.json", 2, true, {}, {}, false, false, 4);
        export_scenario(hg::make_persistent_patrol(24, 24, 12), out_dir + "/persistent_patrol.json", 2, true, {}, {}, false, false, 6);
        export_scenario(hg::make_dropout_join(24, 24, 12), out_dir + "/dropout_join.json", 2, true, {}, {});
        export_scenario(hg::make_heterogeneous_dual(24, 24, 12), out_dir + "/heterogeneous_dual.json", 2, true, {}, {}, false, true, 0);
        export_scenario(hg::make_herding_3d(24, 24, 12), out_dir + "/herding_3d.json", 2, true, {}, {}, false, false, 8);
    }
    return 0;
}
