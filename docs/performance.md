# Performance and numerical rules

## Reference machines

- Intel Core i3-2375M (Sandy Bridge, 2011): AVX without AVX2, FMA or VNNI,
  3 MB L3, 1.5 GHz. This is the machine a change has to help.
- Intel Core i5-13400: AVX2, FMA, AVX-VNNI, hybrid P/E cores. Measure on a P-core.
- AMD Ryzen 7 5700U: AVX2 and FMA without VNNI, the second machine of the
  [VoxLock](voxlock.md) figures, which the i3 cannot run.
- The [VoxLock](voxlock.md) and [Voice Isolator](voice-isolator.md) figures also name
  an AMD Ryzen 5 5600H (AVX2 and FMA without VNNI) and, for Vulkan, an NVIDIA
  GTX 1660 Ti.

## Current cost

The cost table is in the [README](../README.md#cpu-cost). Its input is one minute
of noisy speech at 48 kHz for the denoisers (`dfn3_cli`,
`dpdfnet-enhance --threads 1`) and two minutes of 16 kHz microphone and loopback
signals for the AEC (`aec_run` with `AEC_STREAM=1`).

## Measuring

```sh
taskset -c 4 perf stat -e task-clock,cycles:u,instructions:u -- <command>
```

- Pin the process to one core and compare user-space cycles, not wall time; the
  i5 is often busy with other work.
- Alternate the two builds (A B A B) and repeat until the spread is smaller than
  the effect.
- A change to the numerics must keep the output bit-identical (compare the md5
  of the raw f32 output) unless it states why not and passes the engine's quality
  gate.
- `perf record` + `perf annotate` locates the hot loop; check it for scalar
  `ss`/`sd` instructions, `xmm` where `ymm` is available, and bounds checks.
- Sampling needs `kernel.perf_event_paranoid` ≤ 1 for user space.

## Build rules

- **No `target-cpu`.** The packages run on any x86-64, except `voxlock-native`
  and `voice-isolator-native`, whose engines refuse a CPU without AVX2 and FMA. Wider SIMD is reached only
  through `#[target_feature]` functions chosen at runtime by `simd_tier()`
  (0 scalar, 1 SSE4.1, 2 AVX, 3 AVX2+FMA), which is resolved once and cached.
  The 8-bit products ask `simd_levels()` for AVX-VNNI besides, with AVX2.
  The diagnostic features `force-sse41` and `force-avx1` cap that tier, to
  compare tiers on one machine; packages never enable them.
- **f32 reductions do not autovectorize** without fast-math, so every dot
  product that matters has an explicit kernel.
- **Bit identity across tiers:** exact kernels use separate multiply and add
  (no FMA) and the scalar loop's summation order. The int8 × int16 products
  accumulate exactly in `i32` and have no such restriction.
- **Unwinding** in the release profile: every plugin catches panics at its C
  ABI (`plugin-guard` refuses `panic = "abort"`). A bounds check that can unwind
  after a store keeps a loop scalar, which made the GTCRN-AEC DAF 18% slower in
  instructions; its update loops cut their slices to length before the loop.
- Benchmark the release build only. The dev profile, which `cargo test` uses,
  is optimized just enough to run the suite and keeps the overflow checks.

## Measured and rejected

| Idea | Result |
|---|---|
| int8 activations (W8A8) | Not exact on AVX ([DeepFilterNet3](deepfilternet3.md#signal-path)). |
| int4 DPDFNet weights | Loses quality for little gain ([DPDFNet](dpdfnet.md#why-int8-and-not-int4)). |
| int8 GTCRN-AEC GRUs | About 2% to gain ([GTCRN-AEC](gtcrn-aec.md#network)). |
| `vzeroupper` fixes | `other_assists.avx_to_sse` reads zero; there is no AVX→SSE transition penalty to remove. |
| Branchless Kalman select in the DAF | No change in cycles. |
