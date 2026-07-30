# GPU-Accelerated Monte Carlo European Call Pricer

CUDA C++: millions of independent GBM paths on the GPU, European call vs CPU baseline and closed-form Black-Scholes.

## Run on Colab (T4) — ~5 min

This Mac has no NVIDIA GPU. Use free Colab T4:

1. Follow **[COLAB.md](COLAB.md)** (one cell: build MVP + parallel reduction, bench 1M / 10M / 100M)
2. Paste the **RESUME TABLE** into [results.md](results.md) (or back into chat for resume bullets)

Or upload `colab_benchmark.ipynb` → Runtime → **T4 GPU** → Run all.

## Local (Linux + NVIDIA + CUDA)

```bash
nvcc -O3 -arch=sm_75 mc_pricer.cu -o mc_pricer
nvcc -O3 -arch=sm_75 -DPARALLEL_REDUCE mc_pricer.cu -o mc_pricer_reduce
./mc_pricer 10000000
./mc_pricer_reduce 10000000
```

## Interview talking points

- European call under GBM; only \(S_T\) matters → one Philox RNG draw per path
- Risk-neutral drift \((r - \tfrac12\sigma^2)T\), discount \(e^{-rT}\)
- Correctness: MC converges to Black-Scholes as \(N\) grows
- Speedup grows with \(N\) (amortize kernel launch + PCIe)
- Stretch: shared-memory parallel reduction vs host `cudaMemcpy` + CPU sum

## Files

| File | Purpose |
|------|---------|
| `mc_pricer.cu` | Pricer (MVP host reduce; `-DPARALLEL_REDUCE` for GPU reduce) |
| `COLAB.md` | One-paste Colab cell |
| `colab_benchmark.ipynb` | Same flow as a notebook |
| `results.md` | Measured numbers for resume bullets |

## Parameters

ATM call: S0=100, K=100, r=5%, σ=20%, T=1y
