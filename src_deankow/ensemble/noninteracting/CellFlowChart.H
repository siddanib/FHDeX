#ifndef CELL_FLOW_CHART_H_
#define CELL_FLOW_CHART_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Random.H>
#include <AMReX_REAL.H>
#include <cmath>

// Geometry and base noise of the cell outflow model (flux_mode = ml_cell; FHDeX ML_runs/run_20,
// cell_geometry.py and binomial_base.py). The departure fractions f = (f_L, f_R, f_stay) of a cell
// are the unit vector y = sqrt(f) on the sphere; the model works in the tangent coordinates (a, s)
// at the fixed centre mu0 = sqrt(p0, p0, 1 - 2 p0):
//     e_s = stay axis projected onto the tangent plane at mu0, normalized;   e_a = mu0 x e_s
// Component order everywhere: 0 = left, 1 = right, 2 = stay. All arithmetic in double.

struct CellFlowChart
{
    double p0 = 0.0;
    double p[3] = {0.0, 0.0, 0.0};
    double mu[3] = {0.0, 0.0, 0.0};
    double ea[3] = {0.0, 0.0, 0.0};
    double es[3] = {0.0, 0.0, 0.0};
    // x sqrt(M) = A (d_L, d_R) for the centred departures d of the base, and the diagonal of
    // A A^T / 12 (the extra covariance of the uniform jitter, removed by whitening)
    double A[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    double Kd[2] = {0.0, 0.0};
};

// Host: the chart at mu0 for the free crossing probability p0.
inline CellFlowChart MakeCellFlowChart (double p0)
{
    CellFlowChart c;
    c.p0 = p0;
    c.p[0] = p0; c.p[1] = p0; c.p[2] = 1.0 - 2.0*p0;
    for (int k = 0; k < 3; ++k) { c.mu[k] = std::sqrt(c.p[k]); }
    const double stay_dot_mu = c.mu[2];
    double nrm = 0.0;
    for (int k = 0; k < 3; ++k) {
        c.es[k] = ((k == 2) ? 1.0 : 0.0) - stay_dot_mu*c.mu[k];
        nrm += c.es[k]*c.es[k];
    }
    nrm = std::sqrt(nrm);
    for (int k = 0; k < 3; ++k) { c.es[k] /= nrm; }
    c.ea[0] = c.mu[1]*c.es[2] - c.mu[2]*c.es[1];
    c.ea[1] = c.mu[2]*c.es[0] - c.mu[0]*c.es[2];
    c.ea[2] = c.mu[0]*c.es[1] - c.mu[1]*c.es[0];
    const double* E[2] = {c.ea, c.es};
    for (int r = 0; r < 2; ++r) {
        for (int j = 0; j < 2; ++j) {
            // (d_L, d_R) -> (d_L, d_R, d_stay = -d_L - d_R), then e_k / sqrt(p_k)
            c.A[r][j] = E[r][j]/std::sqrt(c.p[j]) - E[r][2]/std::sqrt(c.p[2]);
        }
        c.Kd[r] = (c.A[r][0]*c.A[r][0] + c.A[r][1]*c.A[r][1])/12.0;
    }
    return c;
}

// Binomial(n, q) by inversion (expected n q + 1 iterations); normal approximation for very large n,
// where (1 - q)^n would underflow.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
double cell_flow_binomial (double n, double q, amrex::RandomEngine const& engine)
{
    if (n <= 0.0 || q <= 0.0) { return 0.0; }
    if (q >= 1.0) { return n; }
    if (n*q > 1000.0) {
        double b = std::round(n*q + std::sqrt(n*q*(1.0 - q))*amrex::RandomNormal(0.0, 1.0, engine));
        return amrex::min(amrex::max(b, 0.0), n);
    }
    const double u = amrex::Random(engine);
    const double r = q/(1.0 - q);
    double pk = std::pow(1.0 - q, n);
    double cdf = pk;
    double k = 0.0;
    while (u > cdf && k < n) {
        pk *= r*(n - k)/(k + 1.0);
        k += 1.0;
        cdf += pk;
    }
    return k;
}

// Base sample x0 = (a, s) for a cell of (effective) count N: the free multinomial of M = floor(N + 1/2)
// particles over (left, right, stay) with probabilities (p0, p0, 1 - 2 p0), uniformly jittered, centred,
// mapped into the chart and whitened (mean 0, covariance I); N(0, I) for M = 0.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void cell_flow_base (double N, CellFlowChart const& c, amrex::RandomEngine const& engine,
                     double& x_a, double& x_s)
{
    const double M = std::floor(amrex::max(N, 0.0) + 0.5);
    if (M <= 0.0) {
        x_a = amrex::RandomNormal(0.0, 1.0, engine);
        x_s = amrex::RandomNormal(0.0, 1.0, engine);
        return;
    }
    const double bL = cell_flow_binomial(M, c.p0, engine);
    const double bR = cell_flow_binomial(M - bL, c.p0/(1.0 - c.p0), engine);
    const double dL = bL + (amrex::Random(engine) - 0.5) - M*c.p0;
    const double dR = bR + (amrex::Random(engine) - 0.5) - M*c.p0;
    const double sM = std::sqrt(M);
    x_a = (c.A[0][0]*dL + c.A[0][1]*dR)/sM/std::sqrt(1.0 + c.Kd[0]/M);
    x_s = (c.A[1][0]*dL + c.A[1][1]*dR)/sM/std::sqrt(1.0 + c.Kd[1]/M);
}

// Departures (d_L, d_R) of a cell of (effective) count N > 0 from the flow sample x1 = (a, s):
// f = Exp_mu0(x1 / (2 sqrt N))^2, d = N f_{L,R}; 0 <= d_L + d_R <= N by construction.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void cell_flow_departures (double N, double x_a, double x_s, CellFlowChart const& c,
                           double& d_L, double& d_R)
{
    if (!(N > 0.0)) { d_L = 0.0; d_R = 0.0; return; }
    const double h = 0.5/std::sqrt(amrex::max(N, 1.0e-12));
    double v[3], y[3];
    double r2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        v[k] = h*(x_a*c.ea[k] + x_s*c.es[k]);
        r2 += v[k]*v[k];
    }
    const double r = std::sqrt(r2);
    const double sinc = (r > 1.0e-12) ? std::sin(r)/r : 1.0;
    for (int k = 0; k < 3; ++k) { y[k] = std::cos(r)*c.mu[k] + sinc*v[k]; }
    d_L = N*y[0]*y[0];
    d_R = N*y[1]*y[1];
}

#endif
