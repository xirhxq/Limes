#include "hg/socp_qoco.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "qoco_api.h"
}

namespace hg {

namespace {

struct NormRow {
    std::vector<int> agents;
    std::vector<Vec3> coeffs;
    double rhs = 0.0;
};

static inline double eval_row(const NormRow& row, const std::vector<Vec3>& x) {
    double s = 0.0;
    for (size_t k = 0; k < row.agents.size(); ++k) s += dot(row.coeffs[k], x[row.agents[k]]);
    return s;
}

static inline double max_row_viol(const std::vector<NormRow>& rows, const std::vector<Vec3>& x) {
    double mv = 0.0;
    for (const auto& r : rows) {
        mv = std::max(mv, r.rhs - eval_row(r, x));
    }
    return mv;
}

static inline void project_balls_inplace(std::vector<Vec3>& x, const std::vector<double>& a_max_vec) {
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = clip_ball(x[i], a_max_vec[i]);
    }
}

static inline bool solve_qoco_once(
    QOCOInt n_var,
    QOCOInt m_lin,
    QOCOInt n_soc,
    const std::vector<double>& p_diag,
    std::vector<double>& c_vec,
    std::vector<double>& Gx,
    std::vector<QOCOInt>& Gp,
    std::vector<QOCOInt>& Gi,
    std::vector<double>& h_vec,
    std::vector<QOCOInt>& q_dims,
    std::vector<double>& out_x,
    QOCOInt& out_status,
    int& out_iters
) {
    const QOCOInt m_tot = m_lin + 4 * n_soc;
    std::vector<double> Px(n_var);
    std::vector<QOCOInt> Pp(n_var + 1);
    std::vector<QOCOInt> Pi(n_var);
    for (QOCOInt j = 0; j < n_var; ++j) {
        Pp[j] = j;
        Pi[j] = j;
        Px[j] = p_diag[j];
    }
    Pp[n_var] = n_var;

    QOCOCscMatrix P{};
    QOCOCscMatrix G{};
    qoco_set_csc(&P, n_var, n_var, n_var, Px.data(), Pp.data(), Pi.data());
    qoco_set_csc(&G, m_tot, n_var, static_cast<QOCOInt>(Gx.size()), Gx.data(), Gp.data(), Gi.data());

    QOCOSettings settings{};
    set_default_settings(&settings);
    settings.verbose = 0;

    QOCOSolver* solver = static_cast<QOCOSolver*>(std::calloc(1, sizeof(QOCOSolver)));
    if (!solver) {
        out_status = QOCO_UNSOLVED;
        out_iters = 0;
        return false;
    }
    QOCOInt err = qoco_setup(
        solver, n_var, m_tot, 0,
        &P, c_vec.data(),
        nullptr, nullptr,
        &G, h_vec.data(),
        m_lin, n_soc, q_dims.data(),
        &settings
    );
    if (err != QOCO_NO_ERROR) {
        std::free(solver);
        out_status = QOCO_UNSOLVED;
        out_iters = 0;
        return false;
    }

    QOCOInt exitflag = qoco_solve(solver);
    out_status = solver->sol ? solver->sol->status : exitflag;
    out_iters = solver->sol ? static_cast<int>(solver->sol->iters) : 0;

    bool ok = false;
    if (solver->sol && solver->sol->x) {
        out_x.resize(n_var);
        ok = true;
        for (QOCOInt j = 0; j < n_var; ++j) {
            double v = static_cast<double>(solver->sol->x[j]);
            if (!std::isfinite(v)) {
                ok = false;
                break;
            }
            out_x[j] = v;
        }
    }
    qoco_cleanup(solver);  // Also frees `solver` itself (qoco_api.c:629).
    return ok;
}

static inline void build_primary_G(
    int N,
    const std::vector<NormRow>& rows,
    const std::vector<double>& a_max_vec,
    bool add_slack_col,
    std::vector<double>& Gx,
    std::vector<QOCOInt>& Gp,
    std::vector<QOCOInt>& Gi,
    std::vector<double>& h_vec
) {
    const int m_lin = static_cast<int>(rows.size());
    const int m_lin_eff = add_slack_col ? (m_lin + 1) : m_lin;
    const int n_var = add_slack_col ? (3 * N + 1) : (3 * N);

    // Collect sparse column entries for the 3N agent variables in strictly ascending row order.
    std::vector<std::vector<std::pair<QOCOInt, double>>> cols(3 * N);
    for (int r = 0; r < m_lin; ++r) {
        const auto& row = rows[r];
        for (size_t k = 0; k < row.agents.size(); ++k) {
            int ag = row.agents[k];
            for (int d = 0; d < 3; ++d) {
                double v = -row.coeffs[k][d];
                if (v != 0.0) {
                    cols[3 * ag + d].emplace_back(static_cast<QOCOInt>(r), v);
                }
            }
        }
    }
    // Append ball SOC rows: ||a_i||_2 <= a_max_i => [0; -I_3] a_i + s_soc = [a_max_i; 0; 0; 0]
    for (int i = 0; i < N; ++i) {
        const int base = m_lin_eff + 4 * i;
        for (int d = 0; d < 3; ++d) {
            cols[3 * i + d].emplace_back(static_cast<QOCOInt>(base + 1 + d), -1.0);
        }
    }

    size_t nnz = 0;
    for (const auto& col : cols) nnz += col.size();
    if (add_slack_col) nnz += static_cast<size_t>(m_lin + 1);

    Gx.clear();
    Gi.clear();
    Gx.reserve(nnz);
    Gi.reserve(nnz);
    Gp.resize(n_var + 1);

    QOCOInt cur = 0;
    for (int j = 0; j < 3 * N; ++j) {
        Gp[j] = cur;
        for (const auto& kv : cols[j]) {
            Gi.push_back(kv.first);
            Gx.push_back(kv.second);
            ++cur;
        }
    }
    if (add_slack_col) {
        Gp[3 * N] = cur;
        for (int r = 0; r < m_lin_eff; ++r) {
            Gi.push_back(static_cast<QOCOInt>(r));
            Gx.push_back(-1.0);
            ++cur;
        }
    }
    Gp[n_var] = cur;

    h_vec.assign(m_lin_eff + 4 * N, 0.0);
    for (int r = 0; r < m_lin; ++r) h_vec[r] = -rows[r].rhs;
    if (add_slack_col) h_vec[m_lin] = 0.0;
    for (int i = 0; i < N; ++i) h_vec[m_lin_eff + 4 * i] = a_max_vec[i];
}

}  // namespace

SocpResult solve_coupled_ball_socp_qoco(
    const std::vector<Vec3>& a_nom,
    const std::vector<double>& a_max_vec,
    const std::vector<GenRow>& gen_rows
) {
    const int N = static_cast<int>(a_nom.size());
    SocpResult res;
    res.acc.resize(N);
    for (int i = 0; i < N; ++i) res.acc[i] = clip_ball(a_nom[i], a_max_vec[i]);

    if (gen_rows.empty()) return res;

    // Normalize non-degenerate rows (||row||_2 = 1)
    std::vector<NormRow> rows;
    rows.reserve(gen_rows.size());
    for (const auto& gr : gen_rows) {
        const size_t nt = gr.agents.size();
        if (nt == 0 || gr.coeffs.size() != nt) continue;
        double nrm2 = 0.0;
        for (size_t k = 0; k < nt; ++k) nrm2 += norm2(gr.coeffs[k]);
        double nrm = std::sqrt(nrm2);
        if (nrm <= 1e-12) continue;
        NormRow nr;
        nr.agents.resize(nt);
        nr.coeffs.resize(nt);
        for (size_t k = 0; k < nt; ++k) {
            nr.agents[k] = gr.agents[k];
            nr.coeffs[k] = gr.coeffs[k] / nrm;
        }
        nr.rhs = gr.rhs / nrm;
        rows.push_back(std::move(nr));
    }

    if (rows.empty()) return res;

    // Fast path: clipped nominal already satisfies all halfspaces
    if (max_row_viol(rows, res.acc) <= 1e-7) return res;

    const QOCOInt n_var = 3 * N;
    const QOCOInt m_lin = static_cast<QOCOInt>(rows.size());

    std::vector<double> p_diag(n_var, 1.0);
    std::vector<double> c_vec(n_var);
    for (int i = 0; i < N; ++i) {
        c_vec[3 * i + 0] = -a_nom[i].x;
        c_vec[3 * i + 1] = -a_nom[i].y;
        c_vec[3 * i + 2] = -a_nom[i].z;
    }

    std::vector<double> Gx, h_vec, x_sol;
    std::vector<QOCOInt> Gp, Gi;
    std::vector<QOCOInt> q_dims(N, 4);
    build_primary_G(N, rows, a_max_vec, false, Gx, Gp, Gi, h_vec);

    QOCOInt status = QOCO_UNSOLVED;
    int iters = 0;
    bool finite = solve_qoco_once(n_var, m_lin, N, p_diag, c_vec, Gx, Gp, Gi, h_vec, q_dims, x_sol, status, iters);
    res.qoco_iters = iters;

    if (finite && (status == QOCO_SOLVED || status == QOCO_SOLVED_INACCURATE)) {
        std::vector<Vec3> X(N);
        double max_ball_excess = -1e30;
        for (int i = 0; i < N; ++i) {
            X[i] = {x_sol[3 * i + 0], x_sol[3 * i + 1], x_sol[3 * i + 2]};
            max_ball_excess = std::max(max_ball_excess, norm(X[i]) - a_max_vec[i]);
        }
        if (max_ball_excess <= 1e-3) {
            project_balls_inplace(X, a_max_vec);
            double viol = max_row_viol(rows, X);
            if (viol <= 1e-3) {
                res.acc = std::move(X);
                res.infeasible = false;
                res.max_viol = viol;
                return res;
            }
        }
    }

    // Least-slack diagnostic SOCP strictly inside ||a_i||_2 <= a_max_i
    const QOCOInt n_aug = n_var + 1;
    std::vector<double> p_aug(n_aug, 1.0);
    p_aug[n_var] = 2e4;
    std::vector<double> c_aug(n_aug);
    for (int j = 0; j < n_var; ++j) c_aug[j] = c_vec[j];
    c_aug[n_var] = 1e3;

    build_primary_G(N, rows, a_max_vec, true, Gx, Gp, Gi, h_vec);
    QOCOInt status2 = QOCO_UNSOLVED;
    int iters2 = 0;
    std::vector<double> x_aug;
    bool finite2 = solve_qoco_once(n_aug, m_lin + 1, N, p_aug, c_aug, Gx, Gp, Gi, h_vec, q_dims, x_aug, status2, iters2);
    res.qoco_iters += iters2;

    std::vector<Vec3> Xfb(N, Vec3{});
    if (finite2 && static_cast<QOCOInt>(x_aug.size()) >= n_var) {
        for (int i = 0; i < N; ++i) {
            Xfb[i] = {x_aug[3 * i + 0], x_aug[3 * i + 1], x_aug[3 * i + 2]};
        }
    }
    project_balls_inplace(Xfb, a_max_vec);
    res.acc = std::move(Xfb);
    res.infeasible = true;
    res.max_viol = max_row_viol(rows, res.acc);
    return res;
}

bool solve_local_ball_socp_qoco(
    const Vec3& a_nom,
    const LocalCons& lc,
    double a_max,
    Vec3& out_a,
    double& out_viol
) {
    if (lc.rows.empty()) {
        out_a = clip_ball(a_nom, a_max);
        out_viol = 0.0;
        return false;
    }
    std::vector<GenRow> gen;
    gen.reserve(lc.rows.size());
    for (size_t k = 0; k < lc.rows.size(); ++k) {
        gen.push_back({{0}, {lc.rows[k]}, lc.rhs[k]});
    }
    auto sr = solve_coupled_ball_socp_qoco({a_nom}, {a_max}, gen);
    out_a = sr.acc[0];
    out_viol = sr.max_viol;
    return sr.infeasible;
}

}  // namespace hg
