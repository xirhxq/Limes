#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hg/runner.hpp"

namespace {

void print_row(const hg::RunResult& r) {
    std::printf(
        "[%-12s] %-21s | %-12s%s%s | inf=%2d/%3d cap=%2d v>1e-3=%2d max=%.5f (%.2fmm) ball=%.1e | d=%.4f/%.2f obs=%7.4f | wall=%7.1fms (%5.2fms/st, %4.1fxRT)",
        r.suite.c_str(), r.scenario.c_str(), r.mode.c_str(),
        r.dt2_margin ? "+dt2" : "", r.global_conservative ? "+sglob" : "",
        r.infeas, r.calls, r.cap_steps, r.viol_gt1e3, r.max_viol, r.max_viol_m * 1000.0, r.max_ball_excess,
        r.d_min, r.d_safe, std::isfinite(r.obs_min) ? r.obs_min : 999.0,
        r.total_wall_ms, r.avg_ms_per_step, r.rt_factor
    );
    if (r.crossed >= 0) std::printf(" | cross=%d/%d", r.crossed, r.N);
    if (r.true_gerr >= 0.0) std::printf(" | gerr=%.3f", r.true_gerr);
    if (!r.duty.empty()) std::printf(" | duty=[%.3f,%.3f,%.3f]", r.duty[0], r.duty[1], r.duty[2]);
    if (r.herd_cap >= 0) std::printf(" | herd=%.2f->%.2f(%d/%d)", r.herd_d0, r.herd_d1, r.herd_cap, r.herd_total);
    if (r.discovered_pct >= 0.0) std::printf(" | disc=%.1f%% reb=%d", r.discovered_pct, r.rebuilds);
    if (r.pct_connected >= 0.0) std::printf(" | lam2=%.3f conn=%.1f%%", r.lam2_min, r.pct_connected);
    if (r.avg_deg >= 0.0) std::printf(" | deg=%.1f comps=%.2f", r.avg_deg, r.mean_comps);
    if (r.act_steps > 0) std::printf(" | it=%.1f", r.mean_iter);
    if (r.global_conservative || r.suite == "sat_cmp") std::printf(" | s=%.3f/%.3f E=%.5f", r.mean_s, r.min_s, r.E_final);
    std::printf("\n");
    std::fflush(stdout);
}

void write_json(const std::string& path, const std::vector<hg::RunResult>& rows) {
    std::ofstream ofs(path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open output JSON: %s\n", path.c_str());
        return;
    }
    ofs << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "  {\"suite\":\"" << r.suite << "\",\"scenario\":\"" << r.scenario
            << "\",\"mode\":\"" << r.mode << "\",\"dt2_margin\":" << (r.dt2_margin ? "true" : "false")
            << ",\"global_conservative\":" << (r.global_conservative ? "true" : "false")
            << ",\"calls\":" << r.calls << ",\"infeas\":" << r.infeas
            << ",\"cap_steps\":" << r.cap_steps << ",\"viol_gt1e3\":" << r.viol_gt1e3
            << ",\"act_steps\":" << r.act_steps << ",\"mean_iter\":" << r.mean_iter
            << ",\"max_iter_seen\":" << r.max_iter_seen
            << ",\"max_viol\":" << r.max_viol << ",\"max_viol_m\":" << r.max_viol_m
            << ",\"max_ball_excess\":" << r.max_ball_excess
            << ",\"d_min\":" << r.d_min << ",\"d_safe\":" << r.d_safe << ",\"obs_min\":";
        if (std::isfinite(r.obs_min)) ofs << r.obs_min; else ofs << "null";
        ofs << ",\"v_max\":" << r.v_max << ",\"mean_s\":" << r.mean_s << ",\"min_s\":" << r.min_s
            << ",\"E_init\":" << r.E_init << ",\"E_final\":" << r.E_final << ",\"E_min\":" << r.E_min
            << ",\"crossed\":" << r.crossed << ",\"N\":" << r.N << ",\"true_gerr\":" << r.true_gerr
            << ",\"duty\":[";
        for (size_t d = 0; d < r.duty.size(); ++d) ofs << r.duty[d] << (d + 1 < r.duty.size() ? "," : "");
        ofs << "],\"herd_d0\":" << r.herd_d0 << ",\"herd_d1\":" << r.herd_d1
            << ",\"herd_cap\":" << r.herd_cap << ",\"herd_total\":" << r.herd_total
            << ",\"discovered_pct\":" << r.discovered_pct << ",\"rebuilds\":" << r.rebuilds
            << ",\"avg_deg\":" << r.avg_deg << ",\"max_comps\":" << r.max_comps
            << ",\"mean_comps\":" << r.mean_comps << ",\"lam2_min\":" << r.lam2_min
            << ",\"lam2_final\":" << r.lam2_final << ",\"pct_connected\":" << r.pct_connected
            << ",\"mean_solve_us\":" << r.mean_solve_us << ",\"total_wall_ms\":" << r.total_wall_ms
            << ",\"avg_ms_per_step\":" << r.avg_ms_per_step << ",\"rt_factor\":" << r.rt_factor
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    std::printf("[C++ FULL SUITE SAVED] %s (%zu runs)\n", path.c_str(), rows.size());
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "outputs/cpp_full/summary.json";
    std::vector<hg::RunResult> rows;
    auto push = [&](hg::RunResult r) { print_row(r); rows.push_back(std::move(r)); };

    hg::RunOptions coupled_opt;
    coupled_opt.mode = "coupled_qoco";

    // 1. All 11 core scenarios under unified zero-heuristic coupled QOCO (zero Python!)
    push(hg::run_scenario_full(hg::make_narrow_passage(24, 24, 12), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_maze_3d(24, 24, 12), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_antipodal_swap_curl(), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_antipodal_swap_nocurl(), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_crossing_14(), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_persistent_patrol(24, 24, 12), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_grand_choreography(24, 24, 12, true), coupled_opt, "core"));
    {
        auto gc_stress = hg::make_grand_choreography(24, 24, 12, false);
        gc_stress.name = "grand_choreography_orig_speed";
        push(hg::run_scenario_full(gc_stress, coupled_opt, "stress"));
    }
    push(hg::run_scenario_full(hg::make_ergodic_search(24, 24, 12), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_heterogeneous_dual(24, 24, 12), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_herding_3d(24, 24, 12), coupled_opt, "core"));
    push(hg::run_scenario_full(hg::make_dropout_join(24, 24, 12), coupled_opt, "core"));

    // 2. Extended suites: unknown_maze, gossip, connectivity (dt2=false & dt2=true on grazing cases)
    for (double R : {2.0, 3.0, 4.5, std::numeric_limits<double>::infinity()})
        push(hg::run_unknown_maze_cpp(R, false));
    push(hg::run_unknown_maze_cpp(2.0, true));

    for (double R : {2.5, 4.0, 6.0, std::numeric_limits<double>::infinity()})
        push(hg::run_gossip_cpp(R, false, false, false));
    push(hg::run_gossip_cpp(2.5, true, false, false));

    push(hg::run_connectivity_cpp(false, false));
    push(hg::run_connectivity_cpp(true, false));
    push(hg::run_connectivity_cpp(true, true));

    // 3. Stage 8C exact O(dt^2) check on antipodal_swap_nocurl + heterogeneous_dual + S7 ergodic R2.5
    hg::RunOptions dt2_opt = coupled_opt;
    dt2_opt.dt2_margin = true;
    push(hg::run_scenario_full(hg::make_antipodal_swap_nocurl(), dt2_opt, "dt2_check"));
    push(hg::run_scenario_full(hg::make_heterogeneous_dual(24, 24, 12), dt2_opt, "dt2_check"));
    push(hg::run_gossip_cpp(2.5, false, true, true));
    push(hg::run_gossip_cpp(2.5, true, true, true));

    // 4. Full distributed ADMM warm-start with exact meter-unit cap residual diagnostics
    hg::RunOptions warm_opt;
    warm_opt.mode = "admm_warm";
    push(hg::run_scenario_full(hg::make_antipodal_swap_curl(), warm_opt, "admm_diag"));
    push(hg::run_scenario_full(hg::make_crossing_14(), warm_opt, "admm_diag"));
    push(hg::run_scenario_full(hg::make_narrow_passage(18, 18, 10), warm_opt, "admm_diag"));
    push(hg::run_scenario_full(hg::make_maze_3d(18, 18, 10), warm_opt, "admm_diag"));

    // 5. Stage 8D global conservative s_glob comparison
    hg::RunOptions sglob_opt = coupled_opt;
    sglob_opt.global_conservative = true;
    push(hg::run_scenario_full(hg::make_narrow_passage(24, 24, 12), sglob_opt, "sat_cmp"));
    push(hg::run_scenario_full(hg::make_maze_3d(24, 24, 12), sglob_opt, "sat_cmp"));
    push(hg::run_scenario_full(hg::make_antipodal_swap_curl(), sglob_opt, "sat_cmp"));
    push(hg::run_scenario_full(hg::make_grand_choreography(24, 24, 12), sglob_opt, "sat_cmp"));

    write_json(out_json, rows);
    return 0;
}
