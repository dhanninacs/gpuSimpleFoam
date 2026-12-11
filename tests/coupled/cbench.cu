// Replays a coupled p-U block system dumped by gpuSimpleFoam (GS_COUPLED_DUMP)
// through AmgX with a given configuration and reports setup and solve time,
// iterations and the true relative residual.
//
//   cbench <dumpdir> "<amgx config>" [repeats]
#include <amgx_c.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

template<class T> std::vector<T> load(const std::string& f, size_t n)
{
    std::vector<T> v(n);
    FILE* fp = std::fopen(f.c_str(), "rb");
    if (!fp || std::fread(v.data(), sizeof(T), n, fp) != n)
    {
        std::fprintf(stderr, "cannot read %s\n", f.c_str());
        std::exit(2);
    }
    std::fclose(fp);
    return v;
}

static double resid
(
    int nC, const std::vector<int>& rp, const std::vector<int>& ci,
    const std::vector<double>& v, const std::vector<double>& b, const std::vector<double>& x
)
{
    double s = 0;
    for (int i = 0; i < nC; i++)
    {
        double r[4] = {b[4*i], b[4*i + 1], b[4*i + 2], b[4*i + 3]};
        for (int k = rp[i]; k < rp[i + 1]; k++)
        {
            const double* a = &v[16*size_t(k)];
            const double* xj = &x[4*size_t(ci[k])];
            for (int p = 0; p < 4; p++)
            {
                r[p] -= a[4*p]*xj[0] + a[4*p + 1]*xj[1] + a[4*p + 2]*xj[2] + a[4*p + 3]*xj[3];
            }
        }
        for (int p = 0; p < 4; p++) s += r[p]*r[p];
    }
    return std::sqrt(s);
}

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "cbench <dir> <config> [repeats]\n");
        return 2;
    }
    const std::string d = argv[1];
    const int reps = argc > 3 ? std::atoi(argv[3]) : 2;
    auto n = load<int>(d + "/size", 2);
    const int nC = n[0], nnz = n[1];
    auto rp = load<int>(d + "/rowPtr", nC + 1);
    auto ci = load<int>(d + "/colIdx", nnz);
    auto v = load<double>(d + "/vals", size_t(nnz)*16);
    auto b = load<double>(d + "/rhs", size_t(nC)*4);
    auto x0 = load<double>(d + "/x0", size_t(nC)*4);

    AMGX_SAFE_CALL(AMGX_initialize());
    AMGX_config_handle cfg;
    AMGX_resources_handle rs;
    AMGX_SAFE_CALL(AMGX_config_create(&cfg, argv[2]));
    AMGX_SAFE_CALL(AMGX_resources_create_simple(&rs, cfg));
    AMGX_matrix_handle A;
    AMGX_vector_handle vb, vx;
    AMGX_solver_handle slv;
    AMGX_matrix_create(&A, rs, AMGX_mode_dDDI);
    AMGX_vector_create(&vb, rs, AMGX_mode_dDDI);
    AMGX_vector_create(&vx, rs, AMGX_mode_dDDI);
    AMGX_matrix_upload_all(A, nC, nnz, 4, 4, rp.data(), ci.data(), v.data(), nullptr);
    AMGX_vector_upload(vb, nC, 4, b.data());
    const double r0 = resid(nC, rp, ci, v, b, x0);
    std::vector<double> x(size_t(nC)*4);
    using clk = std::chrono::steady_clock;
    for (int r = 0; r < reps; r++)
    {
        AMGX_solver_create(&slv, rs, AMGX_mode_dDDI, cfg);
        cudaDeviceSynchronize();
        auto t0 = clk::now();
        AMGX_SAFE_CALL(AMGX_solver_setup(slv, A));
        cudaDeviceSynchronize();
        auto t1 = clk::now();
        AMGX_vector_upload(vx, nC, 4, x0.data());
        AMGX_solver_solve(slv, vb, vx);
        cudaDeviceSynchronize();
        auto t2 = clk::now();
        AMGX_SOLVE_STATUS st;
        AMGX_solver_get_status(slv, &st);
        int its = 0;
        AMGX_solver_get_iterations_number(slv, &its);
        AMGX_vector_download(vx, x.data());
        const double rr = resid(nC, rp, ci, v, b, x)/r0;
        std::printf
        (
            "rep %d: setup %7.1f ms  solve %7.1f ms  its %4d  status %d  |r|/|r0| %.2e\n", r,
            1e3*std::chrono::duration<double>(t1 - t0).count(),
            1e3*std::chrono::duration<double>(t2 - t1).count(), its, int(st), rr
        );
        AMGX_solver_destroy(slv);
    }
    AMGX_vector_destroy(vx);
    AMGX_vector_destroy(vb);
    AMGX_matrix_destroy(A);
    AMGX_resources_destroy(rs);
    AMGX_config_destroy(cfg);
    AMGX_finalize();
    return 0;
}
