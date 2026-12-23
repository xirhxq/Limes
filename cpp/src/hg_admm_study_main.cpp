#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hg/runner.hpp"

namespace {

struct StudyRow {
    std::string scenario;
    std::string variant;
    int K = 200;
    double alpha = 1.0;
    std::string adapt;
    bool dt2 = false;
    bool warm = true;
    hg::RunResult r;
};

const char* adapt_name(hg::AdmmAdaptMode m) {
    if (m == hg::AdmmAdaptMode::Edge) return "edge";
    if (m == hg::AdmmAdaptMode::Global) return "global";
    return "none";
}

void print_study(const StudyRow& sr) {
    const auto& r = sr.r;
    std::printf(
        "[ADMM] %-20s | %-12s K=%3d a=%.1f rho=%-6s dt2=%d | cap=%2d/%2d v>1e-3=%2d max=%.5f (%6.2fmm) ball=%.1e | d=%.4f/%.2f obs=%7.4f | it=%5.1f",
        sr.scenario.c_str(), sr.variant.c_str(), sr.K, sr.alpha, sr.adapt.c_str(), sr.dt2 ? 1 : 0,
        r.cap_steps, r.act_steps, r.viol_gt1e3, r.max_viol, r.max_viol_m * 1000.0, r.max_ball_excess,
        r.d_min, r.d_safe, std::isfinite(r.obs_min) ? r.obs_min : 999.0, r.mean_iter
    );
    if (r.true_gerr >= 0.0) std::printf(" | gerr=%.3f", r.true_gerr);
    if (r.crossed >= 0) std::printf(" | cross=%d/%d", r.crossed, r.N);
    std::printf(" | solve=%.1fus\n", r.mean_solve_us);
    std::fflush(stdout);
}

void write_json(const std::string& path, const std::vector<StudyRow>& rows) {
    std::ofstream ofs(path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        return;
    }
    ofs << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& sr = rows[i];
        const auto& r = sr.r;
        ofs << "  {\"scenario\":\"" << sr.scenario << "\",\"variant\":\"" << sr.variant
            << "\",\"K\":" << sr.K << ",\"alpha\":" << sr.alpha
            << ",\"adapt\":\"" << sr.adapt << "\",\"dt2\":" << (sr.dt2 ? "true" : "false")
            << ",\"warm\":" << (sr.warm ? "true" : "false")
            << ",\"act_steps\":" << r.act_steps << ",\"cap_steps\":" << r.cap_steps
            << ",\"viol_gt1e3\":" << r.viol_gt1e3 << ",\"mean_iter\":" << r.mean_iter
            << ",\"max_viol\":" << r.max_viol << ",\"max_viol_m\":" << r.max_viol_m
            << ",\"max_ball_excess\":" << r.max_ball_excess
            << ",\"d_min\":" << r.d_min << ",\"d_safe\":" << r.d_safe << ",\"obs_min\":";
        if (std::isfinite(r.obs_min)) ofs << r.obs_min; else ofs << "null";
        ofs << ",\"crossed\":" << r.crossed << ",\"N\":" << r.N
            << ",\"true_gerr\":" << r.true_gerr
            << ",\"mean_solve_us\":" << r.mean_solve_us
            << ",\"total_wall_ms\":" << r.total_wall_ms
            << ",\"rt_factor\":" << r.rt_factor
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    std::printf("[ADMM STUDY SAVED] %s (%zu runs)\n", path.c_str(), rows.size());
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "outputs/cpp_admm_study/summary.json";
    bool only_edge_dt2 = (argc > 2 && std::string(argv[2]) == "--edge-dt2");
    std::vector<StudyRow> rows;

    auto run_cfg = [&](const hg::Scenario& sc, const std::string& variant, int K, double alpha, hg::AdmmAdaptMode adapt, bool warm, bool dt2) {
        hg::RunOptions opt;
        opt.mode = warm ? "admm_warm" : "admm_cold";
        opt.admm_max_iter = K;
        opt.admm_alpha = alpha;
        opt.admm_adapt = adapt;
        opt.dt2_margin = dt2;
        StudyRow sr{sc.name, variant, K, alpha, adapt_name(adapt), dt2, warm, hg::run_scenario_full(sc, opt, "admm_study")};
        print_study(sr);
        rows.push_back(std::move(sr));
    };

    if (only_edge_dt2) {
        for (int K : {20, 30, 50}) {
            run_cfg(hg::make_antipodal_swap_curl(), "edge+dt2", K, 1.0, hg::AdmmAdaptMode::Edge, true, true);
            run_cfg(hg::make_crossing_14(), "edge+dt2", K, 1.0, hg::AdmmAdaptMode::Edge, true, true);
            run_cfg(hg::make_narrow_passage(18, 18, 10), "edge+dt2", K, 1.0, hg::AdmmAdaptMode::Edge, true, true);
            run_cfg(hg::make_maze_3d(18, 18, 10), "edge+dt2", K, 1.0, hg::AdmmAdaptMode::Edge, true, true);
        }
        write_json(out_json, rows);
        return 0;
    }

    struct Variant { const char* name; double alpha; hg::AdmmAdaptMode adapt; bool warm; };
    const std::vector<Variant> swap_vars = {
        {"warm_std",     1.0, hg::AdmmAdaptMode::None,   true},
        {"warm_or16",    1.6, hg::AdmmAdaptMode::None,   true},
        {"warm_edge",    1.0, hg::AdmmAdaptMode::Edge,   true},
        {"warm_edge_or", 1.6, hg::AdmmAdaptMode::Edge,   true},
        {"warm_glob_or", 1.6, hg::AdmmAdaptMode::Global, true},
    };

    // 1. Contention stress tests: full K sweep {5, 10, 20, 50, 200}
    for (int K : {5, 10, 20, 50, 200}) {
        for (const auto& v : swap_vars) {
            run_cfg(hg::make_antipodal_swap_curl(), v.name, K, v.alpha, v.adapt, v.warm, false);
            run_cfg(hg::make_crossing_14(), v.name, K, v.alpha, v.adapt, v.warm, false);
        }
    }

    // 2. Cold vs warm sanity check at low budget K=10, 20 on swap
    for (int K : {10, 20}) {
        run_cfg(hg::make_antipodal_swap_curl(), "cold_std", K, 1.0, hg::AdmmAdaptMode::None, false, false);
        run_cfg(hg::make_crossing_14(), "cold_std", K, 1.0, hg::AdmmAdaptMode::None, false, false);
    }

    // 3. Obstacle/portal scenarios at low budget K in {5, 10, 20, 200}
    for (int K : {5, 10, 20, 200}) {
        run_cfg(hg::make_narrow_passage(18, 18, 10), "warm_std", K, 1.0, hg::AdmmAdaptMode::None, true, false);
        run_cfg(hg::make_narrow_passage(18, 18, 10), "warm_edge_or", K, 1.6, hg::AdmmAdaptMode::Edge, true, false);
        run_cfg(hg::make_maze_3d(18, 18, 10), "warm_std", K, 1.0, hg::AdmmAdaptMode::None, true, false);
        run_cfg(hg::make_maze_3d(18, 18, 10), "warm_edge_or", K, 1.6, hg::AdmmAdaptMode::Edge, true, false);
    }

    // 4. Check best decentralized scheme + O(dt^2) margin at K=20 on both swaps
    run_cfg(hg::make_antipodal_swap_curl(), "edge_or+dt2", 20, 1.6, hg::AdmmAdaptMode::Edge, true, true);
    run_cfg(hg::make_crossing_14(), "edge_or+dt2", 20, 1.6, hg::AdmmAdaptMode::Edge, true, true);

    write_json(out_json, rows);
    return 0;
}
