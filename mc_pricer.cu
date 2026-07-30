/*
 * GPU-Accelerated Monte Carlo European Call Pricer (CUDA C++)
 *
 * Simulates N independent GBM paths in parallel, prices a European call,
 * and compares against a CPU baseline and closed-form Black-Scholes.
 *
 * Build (Colab T4 / Turing):
 *   nvcc -O3 -arch=sm_75 mc_pricer.cu -o mc_pricer
 *   nvcc -O3 -arch=sm_75 -DPARALLEL_REDUCE mc_pricer.cu -o mc_pricer_reduce
 *
 * Run:
 *   ./mc_pricer 10000000
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <numeric>
#include <string>

// ---- Market / model parameters (ATM European call) ----
static constexpr double S0    = 100.0;  // spot
static constexpr double K     = 100.0;  // strike
static constexpr double R     = 0.05;   // risk-free rate
static constexpr double SIGMA = 0.20;   // volatility
static constexpr double T     = 1.0;    // years to expiry

static constexpr int BLOCK = 256;

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// ---- Black-Scholes closed form (European call) ----
static double norm_cdf(double x) {
  return 0.5 * erfc(-x * M_SQRT1_2);
}

static double black_scholes_call(double S, double strike, double r, double sigma,
                                 double t) {
  double vol_sqrt_t = sigma * sqrt(t);
  double d1 = (log(S / strike) + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t;
  double d2 = d1 - vol_sqrt_t;
  return S * norm_cdf(d1) - strike * exp(-r * t) * norm_cdf(d2);
}

// ---- CPU Monte Carlo (serial, Box-Muller via curand-equivalent randn) ----
static double cpu_mc_price(long long N, double &elapsed_ms) {
  // Simple LCG + Box-Muller for a fair-ish CPU baseline (no external deps).
  auto t0 = std::chrono::high_resolution_clock::now();

  const double drift = (R - 0.5 * SIGMA * SIGMA) * T;
  const double vol   = SIGMA * sqrt(T);
  const double disc  = exp(-R * T);

  uint64_t state = 42ull;
  auto next_u01 = [&]() -> double {
    state = state * 6364136223846793005ull + 1ull;
    return (state >> 11) * (1.0 / 9007199254740992.0); // [0,1)
  };

  double sum = 0.0;
  for (long long i = 0; i < N; ++i) {
    double u1 = next_u01();
    double u2 = next_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    double ST = S0 * exp(drift + vol * z);
    double payoff = ST > K ? (ST - K) : 0.0;
    sum += payoff;
  }

  auto t1 = std::chrono::high_resolution_clock::now();
  elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return disc * (sum / static_cast<double>(N));
}

// ---- GPU: one thread = one path; write discounted payoff ----
__global__ void mc_paths_kernel(double *payoffs, long long N, unsigned long long seed) {
  long long i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  curandStatePhilox4_32_10_t state;
  curand_init(seed, i, 0, &state);

  double z = curand_normal_double(&state);
  double drift = (R - 0.5 * SIGMA * SIGMA) * T;
  double vol   = SIGMA * sqrt(T);
  double ST    = S0 * exp(drift + vol * z);
  double payoff = ST > K ? (ST - K) : 0.0;
  payoffs[i] = exp(-R * T) * payoff;
}

#ifdef PARALLEL_REDUCE
// Shared-memory parallel reduction: sum of payoffs -> one partial per block
__global__ void reduce_sum_kernel(const double *in, double *block_sums, long long N) {
  __shared__ double smem[BLOCK];

  long long tid = threadIdx.x;
  long long i = blockIdx.x * blockDim.x + threadIdx.x;

  smem[tid] = (i < N) ? in[i] : 0.0;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }

  if (tid == 0) block_sums[blockIdx.x] = smem[0];
}
#endif

static void gpu_mc_price(long long N, double &price, double &kernel_ms,
                         double &e2e_ms) {
  double *d_payoffs = nullptr;
  CUDA_CHECK(cudaMalloc(&d_payoffs, N * sizeof(double)));

  int grid = static_cast<int>((N + BLOCK - 1) / BLOCK);

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  auto wall0 = std::chrono::high_resolution_clock::now();

  CUDA_CHECK(cudaEventRecord(start));
  mc_paths_kernel<<<grid, BLOCK>>>(d_payoffs, N, 1234ull);
  CUDA_CHECK(cudaGetLastError());

#ifdef PARALLEL_REDUCE
  // Parallel reduction on device; final tiny sum on host
  int n_blocks = grid;
  double *d_partial = nullptr;
  CUDA_CHECK(cudaMalloc(&d_partial, n_blocks * sizeof(double)));
  reduce_sum_kernel<<<n_blocks, BLOCK>>>(d_payoffs, d_partial, N);
  CUDA_CHECK(cudaGetLastError());

  // Second-level reduction if many blocks
  while (n_blocks > BLOCK) {
    int next = (n_blocks + BLOCK - 1) / BLOCK;
    double *d_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_next, next * sizeof(double)));
    reduce_sum_kernel<<<next, BLOCK>>>(d_partial, d_next, n_blocks);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(d_partial));
    d_partial = d_next;
    n_blocks = next;
  }

  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float kernel_ms_f = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&kernel_ms_f, start, stop));
  kernel_ms = kernel_ms_f;

  std::vector<double> partial(n_blocks);
  CUDA_CHECK(cudaMemcpy(partial.data(), d_partial, n_blocks * sizeof(double),
                        cudaMemcpyDeviceToHost));
  double sum = std::accumulate(partial.begin(), partial.end(), 0.0);
  CUDA_CHECK(cudaFree(d_partial));
#else
  // MVP: copy all payoffs back and sum on CPU
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float kernel_ms_f = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&kernel_ms_f, start, stop));
  kernel_ms = kernel_ms_f;

  std::vector<double> h_payoffs(N);
  CUDA_CHECK(cudaMemcpy(h_payoffs.data(), d_payoffs, N * sizeof(double),
                        cudaMemcpyDeviceToHost));
  double sum = std::accumulate(h_payoffs.begin(), h_payoffs.end(), 0.0);
#endif

  auto wall1 = std::chrono::high_resolution_clock::now();
  e2e_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();

  price = sum / static_cast<double>(N);

  CUDA_CHECK(cudaFree(d_payoffs));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

static const char *reduction_mode() {
#ifdef PARALLEL_REDUCE
  return "shared-memory parallel reduction";
#else
  return "MVP host-side reduction (cudaMemcpy + CPU sum)";
#endif
}

int main(int argc, char **argv) {
  long long N = 10000000;
  if (argc > 1) N = std::atoll(argv[1]);
  if (N <= 0) {
    fprintf(stderr, "Usage: %s <num_paths>\n", argv[0]);
    return 1;
  }

  int device = 0;
  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  double bs = black_scholes_call(S0, K, R, SIGMA, T);

  printf("=== GPU Monte Carlo European Call Pricer ===\n");
  printf("GPU:            %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
  printf("Reduction:      %s\n", reduction_mode());
  printf("Params:         S0=%.1f K=%.1f r=%.2f sigma=%.2f T=%.1f\n", S0, K, R,
         SIGMA, T);
  printf("Paths N:        %lld\n", N);
  printf("Black-Scholes:  %.6f\n", bs);
  printf("\n");

  // Warm-up (exclude from timings)
  {
    double dummy_p, dummy_k, dummy_e;
    long long warm = N < 100000 ? N : 100000;
    gpu_mc_price(warm, dummy_p, dummy_k, dummy_e);
  }

  double cpu_ms = 0.0;
  // Cap CPU baseline so 100M doesn't take forever; scale estimate if capped
  long long cpu_N = N;
  const long long CPU_CAP = 2000000;
  bool cpu_scaled = false;
  if (cpu_N > CPU_CAP) {
    cpu_N = CPU_CAP;
    cpu_scaled = true;
  }
  double cpu_price = cpu_mc_price(cpu_N, cpu_ms);
  if (cpu_scaled) {
    // Linear extrapolation of wall time to full N
    cpu_ms *= static_cast<double>(N) / static_cast<double>(cpu_N);
  }

  double gpu_price = 0.0, kernel_ms = 0.0, e2e_ms = 0.0;
  gpu_mc_price(N, gpu_price, kernel_ms, e2e_ms);

  double speedup_kernel = cpu_ms / kernel_ms;
  double speedup_e2e = cpu_ms / e2e_ms;
  double err_pct = fabs(gpu_price - bs) / bs * 100.0;

  printf("--- Results ---\n");
  printf("CPU MC price:     %.6f%s\n", cpu_price,
         cpu_scaled ? " (from capped N, time extrapolated)" : "");
  printf("GPU MC price:     %.6f\n", gpu_price);
  printf("BS %% error:       %.4f%%\n", err_pct);
  printf("CPU time:         %.3f ms%s\n", cpu_ms,
         cpu_scaled ? " (extrapolated)" : "");
  printf("GPU kernel time:  %.3f ms\n", kernel_ms);
  printf("GPU e2e time:     %.3f ms (kernel + transfer/reduce)\n", e2e_ms);
  printf("Speedup (kernel): %.2fx\n", speedup_kernel);
  printf("Speedup (e2e):    %.2fx\n", speedup_e2e);

  // Machine-readable line for notebooks / resume scraping
  printf("\nCSV: N,cpu_ms,gpu_kernel_ms,gpu_e2e_ms,speedup_kernel,speedup_e2e,"
         "gpu_price,bs_price,err_pct,gpu_name,reduction\n");
  printf("CSV: %lld,%.3f,%.3f,%.3f,%.2f,%.2f,%.6f,%.6f,%.4f,%s,%s\n", N, cpu_ms,
         kernel_ms, e2e_ms, speedup_kernel, speedup_e2e, gpu_price, bs, err_pct,
         prop.name,
#ifdef PARALLEL_REDUCE
         "parallel"
#else
         "mvp"
#endif
  );

  return 0;
}
