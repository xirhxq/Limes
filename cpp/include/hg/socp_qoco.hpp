#pragma once

#include <vector>

#include "hg/math3d.hpp"
#include "hg/stop_curve.hpp"

namespace hg {

struct SocpResult {
    std::vector<Vec3> acc;
    bool infeasible = false;
    double max_viol = 0.0;
    int qoco_iters = 0;
};

// Direct ANSI-C QOCO quadratic-objective SOCP wrapper (zero Python overhead).
SocpResult solve_coupled_ball_socp_qoco(
    const std::vector<Vec3>& a_nom,
    const std::vector<double>& a_max_vec,
    const std::vector<GenRow>& gen_rows
);

bool solve_local_ball_socp_qoco(
    const Vec3& a_nom,
    const LocalCons& lc,
    double a_max,
    Vec3& out_a,
    double& out_viol
);

}  // namespace hg
