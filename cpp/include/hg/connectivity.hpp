#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "hg/math3d.hpp"

namespace hg {

struct GraphStats {
    double avg_deg = 0.0;
    int n_comp = 0;
    std::vector<std::vector<uint8_t>> adj;
};

inline GraphStats graph_stats(const std::vector<Vec3>& pos, double r_comm) {
    const int N = static_cast<int>(pos.size());
    GraphStats st;
    st.adj.assign(N, std::vector<uint8_t>(N, 0));
    double rc2 = r_comm * r_comm;
    double deg_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (norm2(pos[i] - pos[j]) < rc2) {
                st.adj[i][j] = st.adj[j][i] = 1;
                deg_sum += 2.0;
            }
        }
    }
    st.avg_deg = N > 0 ? deg_sum / N : 0.0;
    std::vector<uint8_t> seen(N, 0);
    std::vector<int> stack;
    for (int i = 0; i < N; ++i) {
        if (seen[i]) continue;
        ++st.n_comp;
        seen[i] = 1;
        stack.push_back(i);
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            for (int v = 0; v < N; ++v) {
                if (st.adj[u][v] && !seen[v]) {
                    seen[v] = 1;
                    stack.push_back(v);
                }
            }
        }
    }
    return st;
}

// Classical symmetric Jacobi eigendecomposition (library-free, machine precision for small N).
inline void jacobi_eigh(int n, std::vector<double>& A, std::vector<double>& evals, std::vector<double>& V) {
    V.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0;

    const int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off = std::max(off, std::abs(A[p * n + q]));
        if (off < 1e-13) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (std::abs(apq) < 1e-15) continue;
                double app = A[p * n + p];
                double aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p];
                    double arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[r * n + p];
                    double vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

// Differentiable proximity-graph algebraic connectivity lambda_2(L) and exact gradient wrt pos.
// Matches stage33_distributed_and_conn.py:_smooth_lambda2_and_grad.
inline std::pair<double, std::vector<Vec3>> smooth_lambda2_and_grad(
    const std::vector<Vec3>& pos, double r_c, double w_s = 0.45
) {
    const int N = static_cast<int>(pos.size());
    std::vector<Vec3> grad(N, Vec3{});
    if (N < 2) return {0.0, grad};

    std::vector<double> L(N * N, 0.0);
    std::vector<double> dW(N * N, 0.0);
    std::vector<double> dsafe(N * N, 1.0);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double d = norm(pos[i] - pos[j]);
            double ds = std::max(d, 1e-8);
            double th = std::tanh((d - r_c) / w_s);
            double w = 0.5 * (1.0 - th);
            double dw = -0.5 * (1.0 - th * th) / w_s;
            L[i * N + j] = L[j * N + i] = -w;
            L[i * N + i] += w;
            L[j * N + j] += w;
            dW[i * N + j] = dW[j * N + i] = dw;
            dsafe[i * N + j] = dsafe[j * N + i] = ds;
        }
    }

    std::vector<double> evals, V;
    jacobi_eigh(N, L, evals, V);

    std::vector<int> ord(N);
    for (int i = 0; i < N; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals[a] < evals[b]; });
    int idx2 = ord[1];
    double lam2 = evals[idx2];
    std::vector<double> v2(N);
    for (int i = 0; i < N; ++i) v2[i] = V[i * N + idx2];

    for (int i = 0; i < N; ++i) {
        Vec3 gi{};
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double dv = v2[i] - v2[j];
            double coeff = (dv * dv) * dW[i * N + j] / dsafe[i * N + j];
            gi += (pos[i] - pos[j]) * coeff;
        }
        grad[i] = gi;
    }
    return {lam2, grad};
}

}  // namespace hg
