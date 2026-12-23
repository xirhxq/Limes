#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hg/math3d.hpp"

namespace hg {

struct SdfSample {
    double dist = 0.0;
    Vec3 grad{};
};

struct Obstacle {
    enum class Kind { Box, Cylinder };
    Kind kind = Kind::Box;
    Vec3 lo{};
    Vec3 hi{};
    double rounding = 0.08;
    // Cylinder fields
    double cx = 0.0, cy = 0.0, radius = 0.0, z_lo = -1.0, z_hi = 10.0;

    static Obstacle make_box(Vec3 lo_, Vec3 hi_, double rounding_ = 0.08) {
        Obstacle o;
        o.kind = Kind::Box;
        o.lo = lo_;
        o.hi = hi_;
        o.rounding = rounding_;
        return o;
    }

    static Obstacle make_cylinder(double cx_, double cy_, double r_, double zlo, double zhi) {
        Obstacle o;
        o.kind = Kind::Cylinder;
        o.cx = cx_;
        o.cy = cy_;
        o.radius = r_;
        o.z_lo = zlo;
        o.z_hi = zhi;
        return o;
    }

    SdfSample sdf_and_grad(const Vec3& p) const {
        if (kind == Kind::Box) {
            Vec3 center = (lo + hi) * 0.5;
            Vec3 half = {
                std::max(0.5 * (hi.x - lo.x) - rounding, 1e-4),
                std::max(0.5 * (hi.y - lo.y) - rounding, 1e-4),
                std::max(0.5 * (hi.z - lo.z) - rounding, 1e-4),
            };
            Vec3 rel = p - center;
            Vec3 sgn = {rel.x >= 0.0 ? 1.0 : -1.0, rel.y >= 0.0 ? 1.0 : -1.0, rel.z >= 0.0 ? 1.0 : -1.0};
            Vec3 q = {std::abs(rel.x) - half.x, std::abs(rel.y) - half.y, std::abs(rel.z) - half.z};
            Vec3 qp = {std::max(q.x, 0.0), std::max(q.y, 0.0), std::max(q.z, 0.0)};
            double out_n = norm(qp);
            Vec3 g{};
            if (out_n > 1e-9) {
                g = {qp.x * sgn.x / out_n, qp.y * sgn.y / out_n, qp.z * sgn.z / out_n};
            } else {
                int idx = 0;
                double qm = q.x;
                if (q.y > qm) { qm = q.y; idx = 1; }
                if (q.z > qm) { idx = 2; }
                g[idx] = sgn[idx];
            }
            double maxq = std::max({q.x, q.y, q.z});
            double d = out_n + std::min(maxq, 0.0) - rounding;
            return {d, g};
        }
        // Capped vertical cylinder
        double dx = p.x - cx;
        double dy = p.y - cy;
        double r = std::hypot(dx, dy);
        double d_rad = r - radius;
        double zc = 0.5 * (z_lo + z_hi);
        double zh = 0.5 * (z_hi - z_lo);
        double dz = p.z - zc;
        double d_z = std::abs(dz) - zh;
        double qr = std::max(d_rad, 0.0);
        double qz = std::max(d_z, 0.0);
        double out = std::hypot(qr, qz);
        double ins = std::min(std::max(d_rad, d_z), 0.0);
        double r_safe = std::max(r, 1e-8);
        double ux = dx / r_safe, uy = dy / r_safe;
        double uz = dz >= 0.0 ? 1.0 : -1.0;
        Vec3 g{};
        if (out > 1e-9) {
            g = {qr * ux / out, qr * uy / out, qz * uz / out};
        } else if (d_rad >= d_z) {
            g = {ux, uy, 0.0};
        } else {
            g = {0.0, 0.0, uz};
        }
        return {out + ins, g};
    }

    double sdf(const Vec3& p) const { return sdf_and_grad(p).dist; }
};

class Grid3D {
public:
    Vec3 lo{}, hi{};
    int nx = 0, ny = 0, nz = 0;
    double dx = 0.0, dy = 0.0, dz = 0.0, dV = 0.0;
    std::vector<Obstacle> obstacles;

    std::vector<double> xs, ys, zs;
    std::vector<uint8_t> free_mask;  // size nx*ny*nz
    std::vector<int> node_id;        // -1 if occupied, else [0, n_free)
    std::vector<Vec3> free_pts;      // size n_free
    int n_free = 0;

    // Sparse Neumann Laplacian + 1e-8*I gauge pin stored in compact CSR (7-point stencil)
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> vals;
    std::vector<double> inv_diag;

    Grid3D(Vec3 lo_, Vec3 hi_, int nx_, int ny_, int nz_, std::vector<Obstacle> obs)
        : lo(lo_), hi(hi_), nx(nx_), ny(ny_), nz(nz_), obstacles(std::move(obs)) {
        dx = (hi.x - lo.x) / nx;
        dy = (hi.y - lo.y) / ny;
        dz = (hi.z - lo.z) / nz;
        dV = dx * dy * dz;

        xs.resize(nx); ys.resize(ny); zs.resize(nz);
        for (int i = 0; i < nx; ++i) xs[i] = lo.x + (i + 0.5) * dx;
        for (int j = 0; j < ny; ++j) ys[j] = lo.y + (j + 0.5) * dy;
        for (int k = 0; k < nz; ++k) zs[k] = lo.z + (k + 0.5) * dz;

        const int total = nx * ny * nz;
        free_mask.assign(total, 1);
        node_id.assign(total, -1);
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    Vec3 p = {xs[i], ys[j], zs[k]};
                    int id = flat(i, j, k);
                    for (const auto& o : obstacles) {
                        if (o.sdf(p) <= 0.0) { free_mask[id] = 0; break; }
                    }
                    if (free_mask[id]) {
                        node_id[id] = n_free++;
                        free_pts.push_back(p);
                    }
                }
            }
        }
        build_laplacian();
    }

    int flat(int i, int j, int k) const { return (i * ny + j) * nz + k; }
    double free_volume() const { return static_cast<double>(n_free) * dV; }
    double L_dom() const { return std::cbrt(free_volume()); }

    // Rebuild free-space graph from a new occupancy mask (1 = occupied, 0 = free),
    // remapping per-free-node fields (`psi_io`, optional `rho_bar_io`) cleanly.
    void rebuild_from_occ(const std::vector<uint8_t>& occ_mask,
                          std::vector<double>& psi_io,
                          std::vector<double>* rho_bar_io = nullptr) {
        const std::vector<int> old_id = node_id;
        const std::vector<double> old_psi = psi_io;
        const std::vector<double> old_rb = rho_bar_io ? *rho_bar_io : std::vector<double>{};
        const bool has_psi = (old_psi.size() == static_cast<size_t>(n_free));
        const bool has_rb = (rho_bar_io && old_rb.size() == static_cast<size_t>(n_free));

        const int total = nx * ny * nz;
        free_mask.assign(total, 0);
        node_id.assign(total, -1);
        free_pts.clear();
        n_free = 0;
        std::vector<double> new_psi, new_rb;

        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    int id = flat(i, j, k);
                    if (occ_mask[id]) continue;
                    free_mask[id] = 1;
                    int nid = n_free++;
                    node_id[id] = nid;
                    free_pts.push_back({xs[i], ys[j], zs[k]});
                    int oid = old_id[id];
                    if (has_psi) new_psi.push_back(oid >= 0 ? old_psi[oid] : 0.0);
                    if (has_rb) new_rb.push_back(oid >= 0 ? old_rb[oid] : 0.0);
                }
            }
        }
        if (has_psi) psi_io.swap(new_psi);
        else psi_io.assign(n_free, 0.0);
        if (has_rb) {
            double mass = 0.0;
            for (double v : new_rb) mass += std::max(v, 0.0);
            mass *= dV;
            if (mass > 1e-15) {
                double inv = 1.0 / mass;
                for (double& v : new_rb) v = std::max(v, 0.0) * inv;
            }
            rho_bar_io->swap(new_rb);
        }
        build_laplacian();
    }

    void normalize_inplace(std::vector<double>& f) const {
        double mass = 0.0;
        for (int id = 0; id < n_free; ++id) {
            double v = std::max(f[id], 0.0);
            f[id] = v;
            mass += v;
        }
        mass *= dV;
        if (mass <= 1e-15) {
            double u = 1.0 / free_volume();
            std::fill(f.begin(), f.end(), u);
        } else {
            double inv = 1.0 / mass;
            for (double& v : f) v *= inv;
        }
    }

    // Normalized instantaneous Gaussian occupancy density on free nodes (matches hg/field.py)
    void deposit_agents(const std::vector<Vec3>& positions, const std::vector<int>& indices,
                        double sigma, std::vector<double>& out_rho) const {
        out_rho.assign(n_free, 0.0);
        if (indices.empty()) {
            double u = 1.0 / free_volume();
            std::fill(out_rho.begin(), out_rho.end(), u);
            return;
        }
        const double inv2s2 = 1.0 / (2.0 * sigma * sigma);
        std::vector<double> kbuf(n_free);
        for (int idx : indices) {
            const Vec3& p = positions[idx];
            double s = 0.0;
            for (int n = 0; n < n_free; ++n) {
                double d2 = norm2(free_pts[n] - p);
                double kv = std::exp(-d2 * inv2s2);
                kbuf[n] = kv;
                s += kv;
            }
            s *= dV;
            if (s > 1e-15) {
                double inv = 1.0 / s;
                for (int n = 0; n < n_free; ++n) out_rho[n] += kbuf[n] * inv;
            }
        }
        double inv_n = 1.0 / static_cast<double>(indices.size());
        for (double& v : out_rho) v *= inv_n;
    }

    // Pure Neumann Poisson (-Delta + 1e-8*I) psi = rhs, zero-mean, Jacobi-PCG
    int solve_pure_neumann_poisson(const std::vector<double>& rhs_in,
                                   std::vector<double>& psi,
                                   double rtol = 1e-4,
                                   double atol = 1e-9,
                                   int maxiter = 250) const {
        // Scratch vectors
        std::vector<double> b(n_free), r(n_free), z(n_free), p(n_free), Ap(n_free);
        double mean_b = 0.0;
        for (int i = 0; i < n_free; ++i) mean_b += rhs_in[i];
        mean_b /= static_cast<double>(n_free);
        double bnorm2 = 0.0;
        for (int i = 0; i < n_free; ++i) {
            b[i] = rhs_in[i] - mean_b;
            bnorm2 += b[i] * b[i];
        }
        const double bnorm = std::sqrt(bnorm2);
        const double tol = std::max(atol, rtol * bnorm);

        if (psi.size() != static_cast<size_t>(n_free)) {
            psi.assign(n_free, 0.0);
        } else {
            double mx = 0.0;
            for (double v : psi) mx += v;
            mx /= static_cast<double>(n_free);
            for (double& v : psi) v -= mx;
        }

        // r = b - A * psi
        double rnorm2 = 0.0;
        for (int i = 0; i < n_free; ++i) {
            double s = 0.0;
            for (int e = row_ptr[i]; e < row_ptr[i + 1]; ++e) s += vals[e] * psi[col_idx[e]];
            r[i] = b[i] - s;
            rnorm2 += r[i] * r[i];
        }
        if (std::sqrt(rnorm2) <= tol) return 0;

        auto apply_M = [&](const std::vector<double>& in, std::vector<double>& out) {
            double m = 0.0;
            for (int i = 0; i < n_free; ++i) m += in[i];
            m /= static_cast<double>(n_free);
            for (int i = 0; i < n_free; ++i) out[i] = inv_diag[i] * (in[i] - m);
        };

        apply_M(r, z);
        p = z;
        double rz = 0.0;
        for (int i = 0; i < n_free; ++i) rz += r[i] * z[i];

        int it = 0;
        for (; it < maxiter; ++it) {
            double pAp = 0.0;
            for (int i = 0; i < n_free; ++i) {
                double s = 0.0;
                for (int e = row_ptr[i]; e < row_ptr[i + 1]; ++e) s += vals[e] * p[col_idx[e]];
                Ap[i] = s;
                pAp += p[i] * s;
            }
            if (pAp <= 1e-30) break;
            double alpha = rz / pAp;
            double rn2 = 0.0;
            for (int i = 0; i < n_free; ++i) {
                psi[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                rn2 += r[i] * r[i];
            }
            if (std::sqrt(rn2) <= tol) { ++it; break; }
            apply_M(r, z);
            double rz_new = 0.0;
            for (int i = 0; i < n_free; ++i) rz_new += r[i] * z[i];
            if (std::abs(rz) <= 1e-30) break;
            double beta = rz_new / rz;
            for (int i = 0; i < n_free; ++i) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }
        double mx = 0.0;
        for (double v : psi) mx += v;
        mx /= static_cast<double>(n_free);
        for (double& v : psi) v -= mx;
        return it;
    }

    // Obstacle-aware finite-difference gradient on free nodes
    void gradient_free(const std::vector<double>& psi, std::vector<Vec3>& grad) const {
        grad.assign(n_free, Vec3{});
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    int c = node_id[flat(i, j, k)];
                    if (c < 0) continue;
                    double pc = psi[c];
                    // X
                    {
                        int m = (i > 0) ? node_id[flat(i - 1, j, k)] : -1;
                        int p = (i < nx - 1) ? node_id[flat(i + 1, j, k)] : -1;
                        if (m >= 0 && p >= 0) grad[c].x = (psi[p] - psi[m]) / (2.0 * dx);
                        else if (p >= 0) grad[c].x = (psi[p] - pc) / dx;
                        else if (m >= 0) grad[c].x = (pc - psi[m]) / dx;
                    }
                    // Y
                    {
                        int m = (j > 0) ? node_id[flat(i, j - 1, k)] : -1;
                        int p = (j < ny - 1) ? node_id[flat(i, j + 1, k)] : -1;
                        if (m >= 0 && p >= 0) grad[c].y = (psi[p] - psi[m]) / (2.0 * dy);
                        else if (p >= 0) grad[c].y = (psi[p] - pc) / dy;
                        else if (m >= 0) grad[c].y = (pc - psi[m]) / dy;
                    }
                    // Z
                    {
                        int m = (k > 0) ? node_id[flat(i, j, k - 1)] : -1;
                        int p = (k < nz - 1) ? node_id[flat(i, j, k + 1)] : -1;
                        if (m >= 0 && p >= 0) grad[c].z = (psi[p] - psi[m]) / (2.0 * dz);
                        else if (p >= 0) grad[c].z = (psi[p] - pc) / dz;
                        else if (m >= 0) grad[c].z = (pc - psi[m]) / dz;
                    }
                }
            }
        }
    }

    // Masked trilinear interpolation at point p (matches hg/field.py:sample_vector_field)
    Vec3 sample_vec(const std::vector<Vec3>& grad_free_vec, const Vec3& p) const {
        double ux = clamp_d((p.x - xs[0]) / dx, 0.0, nx - 1.0 - 1e-9);
        double uy = clamp_d((p.y - ys[0]) / dy, 0.0, ny - 1.0 - 1e-9);
        double uz = clamp_d((p.z - zs[0]) / dz, 0.0, nz - 1.0 - 1e-9);
        int i0 = static_cast<int>(std::floor(ux));
        int j0 = static_cast<int>(std::floor(uy));
        int k0 = static_cast<int>(std::floor(uz));
        double fx = ux - i0, fy = uy - j0, fz = uz - k0;

        Vec3 out{};
        double wsum = 0.0;
        for (int ox = 0; ox < 2; ++ox) {
            double wx = ox ? fx : (1.0 - fx);
            int ix = std::min(i0 + ox, nx - 1);
            for (int oy = 0; oy < 2; ++oy) {
                double wy = oy ? fy : (1.0 - fy);
                int iy = std::min(j0 + oy, ny - 1);
                for (int oz = 0; oz < 2; ++oz) {
                    double wz = oz ? fz : (1.0 - fz);
                    int iz = std::min(k0 + oz, nz - 1);
                    int nid = node_id[flat(ix, iy, iz)];
                    if (nid < 0) continue;
                    double w = wx * wy * wz;
                    out += grad_free_vec[nid] * w;
                    wsum += w;
                }
            }
        }
        return (wsum > 1e-12) ? (out / wsum) : Vec3{};
    }

    // Masked trilinear scalar interpolation at point p (matches sample_vec stencil)
    double sample_scalar(const std::vector<double>& field, const Vec3& p) const {
        double ux = clamp_d((p.x - xs[0]) / dx, 0.0, nx - 1.0 - 1e-9);
        double uy = clamp_d((p.y - ys[0]) / dy, 0.0, ny - 1.0 - 1e-9);
        double uz = clamp_d((p.z - zs[0]) / dz, 0.0, nz - 1.0 - 1e-9);
        int i0 = static_cast<int>(std::floor(ux));
        int j0 = static_cast<int>(std::floor(uy));
        int k0 = static_cast<int>(std::floor(uz));
        double fx = ux - i0, fy = uy - j0, fz = uz - k0;

        double out = 0.0;
        double wsum = 0.0;
        for (int ox = 0; ox < 2; ++ox) {
            double wx = ox ? fx : (1.0 - fx);
            int ix = std::min(i0 + ox, nx - 1);
            for (int oy = 0; oy < 2; ++oy) {
                double wy = oy ? fy : (1.0 - fy);
                int iy = std::min(j0 + oy, ny - 1);
                for (int oz = 0; oz < 2; ++oz) {
                    double wz = oz ? fz : (1.0 - fz);
                    int iz = std::min(k0 + oz, nz - 1);
                    int nid = node_id[flat(ix, iy, iz)];
                    if (nid < 0) continue;
                    double w = wx * wy * wz;
                    out += field[nid] * w;
                    wsum += w;
                }
            }
        }
        return (wsum > 1e-12) ? (out / wsum) : 0.0;
    }

    double compute_energy(const std::vector<double>& phi, const std::vector<double>& rb, const std::vector<double>& psi) const {
        double s = 0.0;
        for (int i = 0; i < n_free; ++i) s += (phi[i] - rb[i]) * psi[i];
        return 0.5 * s * dV;
    }

private:
    void build_laplacian() {
        const double wx = 1.0 / (dx * dx);
        const double wy = 1.0 / (dy * dy);
        const double wz = 1.0 / (dz * dz);
        row_ptr.assign(n_free + 1, 0);
        inv_diag.assign(n_free, 0.0);
        col_idx.reserve(n_free * 7);
        vals.reserve(n_free * 7);

        int cur = 0;
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    int a = node_id[flat(i, j, k)];
                    if (a < 0) continue;
                    row_ptr[a] = static_cast<int>(col_idx.size());
                    double diag = 1e-8;  // microscopic gauge pin
                    auto try_nb = [&](int ni, int nj, int nk, double w) {
                        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny || nk < 0 || nk >= nz) return;
                        int b = node_id[flat(ni, nj, nk)];
                        if (b >= 0) {
                            col_idx.push_back(b);
                            vals.push_back(-w);
                            diag += w;
                        }
                    };
                    // Diagonal included in row
                    try_nb(i - 1, j, k, wx);
                    try_nb(i + 1, j, k, wx);
                    try_nb(i, j - 1, k, wy);
                    try_nb(i, j + 1, k, wy);
                    try_nb(i, j, k - 1, wz);
                    try_nb(i, j, k + 1, wz);
                    col_idx.push_back(a);
                    vals.push_back(diag);
                    inv_diag[a] = 1.0 / std::max(diag, 1e-12);
                    ++cur;
                }
            }
        }
        row_ptr[n_free] = static_cast<int>(col_idx.size());
        (void)cur;
    }
};

// Exact ZOH forgetting memory (matches patched hg/field.py:ForgettingMemory)
struct ForgettingMemory {
    std::vector<double> rho_bar;
    double Z = 0.0;
    bool initialized = false;

    const std::vector<double>& update(const std::vector<double>& rho, double lam, double dt) {
        if (!initialized) {
            rho_bar = rho;
            initialized = true;
            if (lam >= 1e4) Z = 0.0;
            else if (lam <= 0.0) Z = dt;
            else Z = (1.0 - std::exp(-lam * dt)) / lam;
            return rho_bar;
        }
        double eta = 1.0;
        if (lam >= 1e4) {
            eta = 1.0;
            Z = 0.0;
        } else if (lam <= 0.0) {
            double z_new = Z + dt;
            eta = dt / z_new;
            Z = z_new;
        } else {
            double e = std::exp(-lam * dt);
            double w_new = (1.0 - e) / lam;
            double z_new = Z * e + w_new;
            eta = w_new / z_new;
            Z = z_new;
        }
        double omp = 1.0 - eta;
        for (size_t i = 0; i < rho_bar.size(); ++i) {
            rho_bar[i] = omp * rho_bar[i] + eta * rho[i];
        }
        return rho_bar;
    }
};

}  // namespace hg
