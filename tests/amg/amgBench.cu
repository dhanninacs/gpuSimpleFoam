// amgBench: gsAmg against AmgX (gpuSimpleFoam's default pressure
// configuration) on OpenFOAM-signed Poisson matrices (negative diagonal).
//
//   amgBench N [stretch] [mode]
//     N        cells per direction (N^3 cells)
//     stretch  geometric cell growth in y (1: uniform)
//     mode     dirichlet: fixed value on x = 0
//              ref:       closed domain, reference cell 0 (diagonal doubled)
//
// Build: nvcc -O3 -std=c++14 -arch=sm_89 -I../../src/gpuSimpleFoam \
//        -I$AMGX_DIR/include amgBench.cu -L$AMGX_DIR/lib -lamgxsh -o amgBench

#include "gsAmg.cuh"

#include <amgx_c.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s\n", cudaGetErrorString(e)); std::exit(1); } } while (0)
#define AX(x) do { AMGX_RC r = (x); if (r != AMGX_RC_OK) { char b[256]; AMGX_get_error_string(r, b, 256); std::printf("AmgX %s\n", b); std::exit(1); } } while (0)

static const char* amgxCfg =
    "config_version=2, exception_handling=1, "
    "solver(main)=PCG, "
    "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
    "main:monitor_residual=1, main:print_solve_stats=0, "
    "main:preconditioner(amg)=AMG, "
    "amg:algorithm=CLASSICAL, amg:selector=PMIS, amg:interpolator=D2, "
    "amg:smoother(sm)=JACOBI_L1, "
    "amg:presweeps=1, amg:postsweeps=1, amg:max_iters=1, "
    "amg:cycle=V, amg:max_levels=50, "
    "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
    "amg:min_coarse_rows=32, main:max_iters=1000, main:tolerance=1e-6";

static double l1res
(
    const int n, const std::vector<int>& rp, const std::vector<int>& ci,
    const std::vector<double>& v, const std::vector<double>& b,
    const std::vector<double>& x
)
{
    double s = 0;
    for (int i = 0; i < n; i++)
    {
        double r = b[i];
        for (int k = rp[i]; k < rp[i+1]; k++) r -= v[k]*x[ci[k]];
        s += std::fabs(r);
    }
    return s;
}

int main(int argc, char** argv)
{
    const int N = argc > 1 ? std::atoi(argv[1]) : 64;
    const double stretch = argc > 2 ? std::atof(argv[2]) : 1.0;
    const bool dirichlet = !(argc > 3 && std::strcmp(argv[3], "ref") == 0);
    const int n = N*N*N;

    // cell widths in y: geometric growth
    std::vector<double> hy(N);
    {
        double h = 1, s = 0;
        for (int j = 0; j < N; j++) { hy[j] = h; s += h; h *= stretch; }
        for (int j = 0; j < N; j++) hy[j] /= s;
    }
    const double hx = 1.0/N;
    auto id = [N](int i, int j, int k) { return i + N*(j + N*k); };

    std::vector<int> rp(n + 1, 0), ci;
    std::vector<double> v;
    ci.reserve(7*size_t(n));
    v.reserve(7*size_t(n));
    for (int k = 0; k < N; k++)
    for (int j = 0; j < N; j++)
    for (int i = 0; i < N; i++)
    {
        const int c = id(i, j, k);
        double d = 0;
        struct E { int c; double g; };
        E e[6];
        int ne = 0;
        // face coefficient = area / distance
        const double axz = hx*hx;
        if (i > 0)     { const double g = hy[j]*hx/hx; e[ne++] = {id(i-1, j, k), g}; }
        if (i < N - 1) { const double g = hy[j]*hx/hx; e[ne++] = {id(i+1, j, k), g}; }
        if (j > 0)     { const double g = axz/(0.5*(hy[j] + hy[j-1])); e[ne++] = {id(i, j-1, k), g}; }
        if (j < N - 1) { const double g = axz/(0.5*(hy[j] + hy[j+1])); e[ne++] = {id(i, j+1, k), g}; }
        if (k > 0)     { const double g = hy[j]*hx/hx; e[ne++] = {id(i, j, k-1), g}; }
        if (k < N - 1) { const double g = hy[j]*hx/hx; e[ne++] = {id(i, j, k+1), g}; }
        for (int q = 0; q < ne; q++) d -= e[q].g;
        if (dirichlet && i == 0) d -= 2*hy[j]*hx/hx;
        if (!dirichlet && c == 0) d *= 2;
        // CSR row sorted by column
        std::vector<std::pair<int, double>> row;
        for (int q = 0; q < ne; q++) row.push_back({e[q].c, e[q].g});
        row.push_back({c, d});
        std::sort(row.begin(), row.end());
        for (auto& p : row) { ci.push_back(p.first); v.push_back(p.second); }
        rp[c + 1] = int(ci.size());
    }
    const int nnz = int(ci.size());
    std::vector<double> b(n);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> U(-1, 1);
    double mean = 0;
    for (int i = 0; i < n; i++) { b[i] = U(rng); mean += b[i]; }
    mean /= n;
    for (int i = 0; i < n; i++) b[i] -= mean;

    int *dRp, *dCi;
    double *dV, *dB, *dX;
    CK(cudaMalloc(&dRp, (n + 1)*sizeof(int)));
    CK(cudaMalloc(&dCi, nnz*sizeof(int)));
    CK(cudaMalloc(&dV, nnz*sizeof(double)));
    CK(cudaMalloc(&dB, n*sizeof(double)));
    CK(cudaMalloc(&dX, n*sizeof(double)));
    CK(cudaMemcpy(dRp, rp.data(), (n + 1)*sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dCi, ci.data(), nnz*sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, v.data(), nnz*sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, b.data(), n*sizeof(double), cudaMemcpyHostToDevice));

    std::printf("cells %d  nnz %d  stretch %.3g (max/min %.3g)  %s\n", n, nnz, stretch,
        hy[N-1]/hy[0], dirichlet ? "fixed value on x = 0" : "closed, reference cell");

    std::vector<double> x(n);
    const double r0 = l1res(n, rp, ci, v, b, std::vector<double>(n, 0.0));
    const double rel = 1e-6;

    // ---- gsAmg
    try
    {
        gsamg::Options o;
        if (const char* s = std::getenv("SWEEPS")) o.sweeps = std::atoi(s);
        if (const char* s = std::getenv("OMEGA")) o.omega = float(std::atof(s));
        if (const char* s = std::getenv("MBETA")) o.matchBeta = std::atof(s);
        if (const char* s = std::getenv("KCYCLE")) o.kcycle = std::atoi(s) != 0;
        if (const char* s = std::getenv("KLEV")) o.kcycleLevels = std::atoi(s);
        if (const char* s = std::getenv("DPASS")) o.deepPasses = std::atoi(s);
        if (const char* s = std::getenv("DFROM")) o.deepFrom = std::atoi(s);
        if (const char* s = std::getenv("CMAX")) o.coarseMax = std::atoi(s);
        if (const char* s = std::getenv("CSCALE")) { o.coarseScale = float(std::atof(s)); o.adaptive = false; }
        gsamg::Solver amg(o);
        CK(cudaDeviceSynchronize());
        auto t0 = clk::now();
        amg.setup(n, nnz, dRp, dCi, dV);
        auto t1 = clk::now();
        amg.refresh();
        auto t2 = clk::now();
        std::printf("gsAmg   levels %d:", amg.levels());
        for (int l = 0; l < amg.levels(); l++) std::printf(" %d", amg.rows(l));
        std::printf("  (coarsest %s)\n", amg.denseCoarsest() ? "dense" : "Jacobi");
        std::printf("gsAmg   setup %.1f ms, refresh %.2f ms\n", ms(t0, t1), ms(t1, t2));
        for (int rep = 0; rep < 3; rep++)
        {
            CK(cudaMemset(dX, 0, n*sizeof(double)));
            CK(cudaDeviceSynchronize());
            auto a = clk::now();
            const gsamg::Result r = amg.solve(dB, dX, rel*r0, 1000);
            auto bb = clk::now();
            CK(cudaMemcpy(x.data(), dX, n*sizeof(double), cudaMemcpyDeviceToHost));
            if (rep == 2 && std::getenv("GSAMG_PROFILE")) amg.profile(dX);
            std::printf("gsAmg   solve %.2f ms, %d its, |r|1/|r0|1 = %.2e (host check %.2e)%s\n",
                ms(a, bb), r.iters, r.r/r0, l1res(n, rp, ci, v, b, x)/r0,
                r.converged ? "" : "  NOT CONVERGED");
        }
    }
    catch (const std::string& e)
    {
        std::printf("gsAmg error: %s\n", e.c_str());
    }

    // ---- AmgX
    {
        AMGX_config_handle cfg, rc;
        AMGX_resources_handle rs;
        AMGX_matrix_handle A;
        AMGX_vector_handle vb, vx;
        AMGX_solver_handle sl;
        AX(AMGX_initialize());
        AX(AMGX_config_create(&rc, "config_version=2"));
        AX(AMGX_resources_create_simple(&rs, rc));
        AX(AMGX_config_create(&cfg, amgxCfg));
        AX(AMGX_matrix_create(&A, rs, AMGX_mode_dDDI));
        AX(AMGX_vector_create(&vb, rs, AMGX_mode_dDDI));
        AX(AMGX_vector_create(&vx, rs, AMGX_mode_dDDI));
        AX(AMGX_solver_create(&sl, rs, AMGX_mode_dDDI, cfg));
        AX(AMGX_matrix_upload_all(A, n, nnz, 1, 1, dRp, dCi, dV, nullptr));
        AX(AMGX_vector_upload(vb, n, 1, dB));
        CK(cudaDeviceSynchronize());
        auto t0 = clk::now();
        AX(AMGX_solver_setup(sl, A));
        CK(cudaDeviceSynchronize());
        auto t1 = clk::now();
        std::printf("AmgX    setup %.1f ms\n", ms(t0, t1));
        for (int rep = 0; rep < 3; rep++)
        {
            CK(cudaMemset(dX, 0, n*sizeof(double)));
            AX(AMGX_vector_upload(vx, n, 1, dX));
            CK(cudaDeviceSynchronize());
            auto a = clk::now();
            AX(AMGX_solver_solve(sl, vb, vx));
            CK(cudaDeviceSynchronize());
            auto bb = clk::now();
            int its = 0;
            AMGX_solver_get_iterations_number(sl, &its);
            AX(AMGX_vector_download(vx, x.data()));
            std::printf("AmgX    solve %.2f ms, %d its (L2 rel 1e-6), |r|1/|r0|1 = %.2e\n",
                ms(a, bb), its, l1res(n, rp, ci, v, b, x)/r0);
        }
        AMGX_solver_destroy(sl);
        AMGX_vector_destroy(vx);
        AMGX_vector_destroy(vb);
        AMGX_matrix_destroy(A);
        AMGX_resources_destroy(rs);
        AMGX_config_destroy(cfg);
        AMGX_config_destroy(rc);
        AMGX_finalize();
    }
    return 0;
}
