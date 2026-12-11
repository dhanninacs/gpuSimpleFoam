// Replays a dumped coupled p-U block system through gsBlockAmg.
//   bbench <dumpdir> [sweeps omega passes coarseMax relTol]
#include "../../src/gpuSimpleFoam/gsBlockAmg.cuh"
#include <chrono>
#include <cstdlib>

template<class T> std::vector<T> load(const std::string& f, size_t n)
{
    std::vector<T> v(n);
    FILE* fp = std::fopen(f.c_str(), "rb");
    if (!fp || std::fread(v.data(), sizeof(T), n, fp) != n) { std::fprintf(stderr, "cannot read %s\n", f.c_str()); std::exit(2); }
    std::fclose(fp);
    return v;
}
template<class T> T* dev(const std::vector<T>& h)
{
    T* d = nullptr; cudaMalloc(&d, h.size()*sizeof(T));
    cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

int main(int argc, char** argv)
{
    const std::string d = argv[1];
    gsbamg::Options o;
    if (argc > 2) o.sweeps = std::atoi(argv[2]);
    if (argc > 3) o.omega = float(std::atof(argv[3]));
    if (argc > 4) o.passes = std::atoi(argv[4]);
    if (argc > 5) o.coarseMax = std::atoi(argv[5]);
    const double relTol = argc > 6 ? std::atof(argv[6]) : 1e-6;
    if (argc > 7) o.coarseScale = float(std::atof(argv[7]));
    if (argc > 8) o.kcycleLevels = std::atoi(argv[8]);
    if (argc > 9) o.symmetricStrength = std::atoi(argv[9]) != 0;
    if (argc > 10) o.restart = std::atoi(argv[10]);
    if (argc > 11) o.strengthComponent = std::atoi(argv[11]);
    auto n = load<int>(d + "/size", 2);
    const int nC = n[0], nnz = n[1];
    auto rp = load<int>(d + "/rowPtr", nC + 1);
    auto ci = load<int>(d + "/colIdx", nnz);
    auto v = load<double>(d + "/vals", size_t(nnz)*16);
    auto b = load<double>(d + "/rhs", size_t(nC)*4);
    auto x0 = load<double>(d + "/x0", size_t(nC)*4);
    {
        double bb = 0, r00 = 0;
        for (double x : b) bb += x*x;
        std::printf("|b| %.3e\n", std::sqrt(bb));
        (void)r00;
    }
    if (const char* pc = std::getenv("PIN"))
    {
        // scale the pinned row (identity 1) to the pressure diagonal of the next row
        const int c = std::atoi(pc);
        double sc = 1;
        for (int k = rp[c+1]; k < rp[c+2]; k++) if (ci[k] == c+1) sc = std::fabs(v[16*size_t(k)+15]);
        for (int k = rp[c]; k < rp[c+1]; k++) for (int j = 12; j < 16; j++) v[16*size_t(k)+j] *= sc;
        b[4*c+3] *= sc;
        std::printf("pin row %d scaled by %.3e\n", c, sc);
    }
    int* drp = dev(rp); int* dci = dev(ci); double* dv = dev(v); double* db = dev(b); double* dx = dev(x0);
    using clk = std::chrono::steady_clock;
    try
    {
        gsbamg::Solver s(o);
        for (int rep = 0; rep < 3; rep++)
        {
            cudaMemcpy(dx, x0.data(), x0.size()*sizeof(double), cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            auto t0 = clk::now();
            if (rep == 0) s.setup(nC, nnz, drp, dci, dv); else s.refresh();
            cudaDeviceSynchronize();
            auto t1 = clk::now();
            auto r = s.solve(db, dx, relTol, 500);
            cudaDeviceSynchronize();
            auto t2 = clk::now();
            std::printf("|r0| %.3e |r| %.3e  ", r.r0, r.r);
            std::printf("%s: %7.1f ms  solve %7.1f ms  its %4d  conv %d  |r|/|r0| %.2e  levels %d (coarsest %d)\n",
                rep == 0 ? "setup  " : "refresh",
                1e3*std::chrono::duration<double>(t1 - t0).count(),
                1e3*std::chrono::duration<double>(t2 - t1).count(), r.iters, int(r.converged), r.r/r.r0,
                s.levels(), s.rows(s.levels() - 1));
        }
        std::printf("levels:");
        for (int l = 0; l < s.levels(); l++) std::printf(" %d", s.rows(l));
        std::printf("\n");
    }
    catch (const std::string& e) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    return 0;
}
