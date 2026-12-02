# linear-srgb benchmarks — methodology & reproduction

How to run linear-srgb's benchmarks fairly, and how to read the committed result
files. These are **internal** A/B benchmarks: every contender is one of
linear-srgb's own conversion strategies, plus an in-file imageflow-style
reference baseline. No third-party crate is timed, so there are no external
competitor versions to pin — the only dev-dependency is the
[zenbench](https://github.com/imazen/zenbench) harness (`0.1.11`, via its
`criterion-compat` API).

[`baseline.csv`](baseline.csv) records the 0.6.13 PQ review on Zen 4.
Both runs used Rust 1.99.1, Archmage and Magetypes 0.9.33, and
Magemath 0.1.1 for the candidate. Each arm timed the in-place conversion
of 2,097,152 samples with a 997-value repeating ramp in the listed interval.
The input copy was outside the timed region. These paired measurements
ran for 30 rounds on each of two cores and showed scheduling variability.

## 0.6.14 release comparison

On December 2, 2026, Zenbench 0.1.11 interleaved the published 0.6.13 crate and
candidate [`753830ca`](https://github.com/imazen/linear-srgb/commit/753830ca4b8a30e518785328a1fd7896f4c829c4).
Both used Rust 1.99.1 (`58cf8f9c3`), Archmage and Magetypes 0.9.33, and
Magemath 0.1.1. The harness times public entry points with `std,transfer` and
excludes the input copy. Each row contains 16,384 f32 samples except the
15-pixel RGBA case. Sparse sRGB rows send 1 in 256 samples past the fit.
Mixed PQ rows send 1 in 32 samples through the near-black formula.

Linux (Ubuntu 26.04.1, 29 GiB) ran AVX2 on one pinned Ryzen 9 7900X logical
CPU for 30–45 rounds. macOS 27.2 (16 GiB) ran NEON for 30 rounds with the OS
selecting placement. Neither build set `target-cpu`. The table shows median
wall time in microseconds per row. [`baseline.csv`](baseline.csv) records mean
wall time in milliseconds. Some Ryzen means include scheduling outliers.

| Conversion | Ryzen 7900X, µs before → after | Apple M6, µs before → after |
| --- | ---: | ---: |
| Clamped scalar decode | 26.26 → 22.11 | 19.66 → 4.49 |
| Clamped RGBA decode, 15 pixels | 0.202 → 0.041 | 0.029 → 0.029 |
| Extended slice decode, sparse | 12.40 → 13.46 | 5.10 → 5.10 |
| Extended slice encode, sparse | 14.25 → 15.48 | 5.31 → 5.42 |
| Extended `precise` decode, all out of fit | 60.89 → 70.39 | 35.78 → 34.15 |
| Extended `precise` encode, all out of fit | 79.85 → 65.25 | 34.58 → 32.02 |
| PQ decode, mixed | 113.45 → 27.51 | 15.85 → 14.51 |
| PQ encode, mixed | 120.64 → 28.27 | 16.29 → 15.27 |
| Gamma 2.2 decode | 16.93 → 11.80 | 12.21 → 12.20 |

To reproduce from the release checkout, put
[`release_0_6_14.rs`](../tools/precision-review/release_0_6_14.rs) in
`src/main.rs` in a separate Cargo package. Use this manifest with `after` set
to the release checkout.

```toml
[package]
name = "linear-srgb-release-bench"
version = "0.0.0"
edition = "2024"

[dependencies]
before = { package = "linear-srgb", version = "=0.6.13", default-features = false, features = ["std", "transfer"] }
after = { package = "linear-srgb", path = "/path/to/linear-srgb", default-features = false, features = ["std", "transfer"] }
archmage = "=0.9.33"
magetypes = "=0.9.33"
magemath = "=0.1.1"
zenbench = { version = "=0.1.11", features = ["cpu-time"] }
```

Run `cargo +1.99.1 run --release -- --rounds=45 --format=csv`. Pin the
process to one logical CPU on Linux. Add `--cpu-policy=unrestricted` on
macOS, where Zenbench cannot enforce placement.

## Extended sRGB before and after

December 2, 2026. The before revision (`f8767ea`) uses the platform `powf`
beyond the rational fits. The after revision (`e1ef883`) uses portable Magemath
Highp, with bounded fixed-exponent profiles for normal bases and results.
On x86, the outlier loop runs inside the selected tier's FMA feature context,
so the scalar power graph uses inline hardware FMA.
Both revisions run through the public extended slice functions with default
features, Rust 1.99.1, Archmage and Magetypes 0.9.33, and Magemath 0.1.1.

Zenbench 0.1.11 interleaved the measurements and recorded mean thread CPU
time per 16,384-float row, excluding the input copy. RGBA rows hold 12,288
color samples and alpha stays at 0.5. Fallback magnitudes span roughly 8–256
in decode and 64–2048 in encode. The Ryzen 9 7900X ran AVX-512 for 36–45 rounds
on one pinned logical CPU. Apple M6 ran NEON for 30 rounds with the OS
selecting the core. The benchmark process peaked at 0.11 GiB RSS on Ryzen
and 0.02 GiB on M6. The measured portable revision (`2935de3`) emits the
same x86 fallback instructions as the current `try_v3()` implementation.

| All color samples use power | Ryzen 7900X, µs before → after | Apple M6, µs before → after |
| --- | ---: | ---: |
| Plain decode | 220.14 → 222.10 | 51.30 → 53.91 |
| Plain encode | 224.56 → 221.05 | 52.14 → 54.81 |
| RGBA decode | 204.85 → 207.70 | 47.00 → 39.76 |
| RGBA encode | 212.54 → 218.32 | 44.62 → 40.64 |

| One fallback color sample in 256 | Ryzen 7900X, µs before → after | Apple M6, µs before → after |
| --- | ---: | ---: |
| Plain decode | 14.25 → 14.77 | 5.27 → 5.24 |
| Plain encode | 15.35 → 16.56 | 5.49 → 5.60 |
| RGBA decode | 10.39 → 11.02 | 5.45 → 5.44 |
| RGBA encode | 11.85 → 12.34 | 5.69 → 5.69 |

### Midp experiment

The candidate changes the two bounded profiles in the after revision from
`.highp()` to `.midp()`.
It uses the same bounds, exponents, rounding after the power, slice dispatch,
and full-domain Highp fallback for infinity and potential decode overflow.

| All color samples use power | Ryzen 7900X, µs Highp → Midp | Apple M6, µs Highp → Midp |
| --- | ---: | ---: |
| Plain decode | 222.10 → 436.12 | 53.91 → 47.91 |
| Plain encode | 221.05 → 423.78 | 54.81 → 46.79 |
| RGBA decode | 207.70 → 360.15 | 39.76 → 37.16 |
| RGBA encode | 218.32 → 364.60 | 40.64 → 35.91 |

Both CPUs produced the same error statistics. The dense sweep covers every
positive `f32` in `(8, 256]` for decode and `(64, 2048]` for encode, or
41,943,040 inputs in each direction. The wide sweep starts at the first input
above each fit and samples every 509th positive `f32` through the finite
range. It includes 829,455 finite decode results and 2,010,630 finite encode
results.

| Midp error against Highp | Dense sweep | Wide sweep |
| --- | ---: | ---: |
| Decode max | 19 ULP / 1.1774 ppm | 98 ULP / 5.8904 ppm |
| Encode max | 6 ULP / 0.4830 ppm | 40 ULP / 2.5451 ppm |
| Decode results differing | 37,502,514 | 765,729 |
| Encode results differing | 27,072,646 | 1,847,249 |

596,594 dense decode results exceeded 10 ULP. All dense encode results
stayed within 6 ULP. Both directions had zero decreases between consecutive
tested inputs. Highp gives the same power results across scalar and native
paths and has lower fallback-heavy slice costs on Ryzen.

### Reproduce the comparison

The [preparation script](../tools/precision-review/extended_power.sh) stages
the public baseline, the selected revision, and the two-line Midp variant
in a new directory. The
[Rust harness](../tools/precision-review/extended_power.rs) runs the sweeps
and times all three candidates through their public slice entry points.
The script defaults to the checked-out revision for the portable profiles
and accepts an optional revision argument.

```sh
mkdir -p "$HOME/tmp"
review_dir=$(mktemp -d "$HOME/tmp/extended-srgb-review.XXXXXX")/review
bash tools/precision-review/extended_power.sh "$review_dir"
cd "$review_dir"
cargo +1.99.1 run --release -- --accuracy
cargo +1.99.1 run --release -- --rounds=45 --format=csv
```

## What is compared

The benches answer "which of our own paths is fastest for this conversion, and
did a code change help or hurt?" The arms are:

- **`scalar_powf`** — the exact `powf`-based scalar curve, per element.
- **rational polynomial** (`srgb_to_linear` / `linear_to_srgb`) — the
  C0-continuous fast scalar, no `powf`.
- **LUT** — `lut8` / `lut12` / `lut16` table lookups (with and without
  interpolation).
- **SIMD slice** — the dispatched `*_slice` functions (AVX-512 / AVX2 / SSE4.1 /
  NEON / WASM128 via archmage `incant!`).
- **`imageflow_*`** — a reference baseline replicating the classic imageflow
  powf / LUT approach, coded directly in the bench file for an honest
  in-process comparison.

## Fairness guarantees

`benches/*.rs` are built so the numbers mean something:

- **Interleaved (paired) measurement.** zenbench runs contenders round-robin,
  not "all of A then all of B," so each sees the same thermal state, turbo
  residency, and OS scheduling — systematic drift cancels in the paired delta.
- **No I/O in the timed region.** Inputs are synthesized into `Vec<u8>` /
  `Vec<u16>` / `Vec<f32>` once, before timing starts. The timed closure only
  calls the conversion. Output is fed to `std::hint::black_box` so it isn't
  optimized away.
- **Single-thread vs single-thread.** linear-srgb has no internal threading (no
  rayon, no thread pool) — every path runs on the calling thread, so all arms
  are inherently apples-to-apples.
- **No `-C target-cpu=native`.** Builds use runtime SIMD dispatch (archmage
  `incant!`), which is what ships. Native builds bake in ISA extensions and give
  misleading numbers. Do not set `RUSTFLAGS=-C target-cpu=native` when
  reproducing.

## Reproduce

```sh
git clone https://github.com/imazen/linear-srgb && cd linear-srgb
git checkout <commit>          # the commit named in the result file you're reproducing

cargo bench --bench benchmarks                    # throughput by type / strategy
cargo bench --features transfer --bench tf_bench  # BT.709 / PQ / HLG dispatch A/B
cargo bench --bench rgba_approach                 # RGBA alpha-handling strategies
```

The three `[[bench]]` targets are `harness = false` (zenbench's criterion-compat
shim); `tf_bench` requires the `transfer` feature. Pass a filter to scope a run,
e.g. `cargo bench --features transfer --bench tf_bench -- tf_dispatch`.

## Result files

Each committed run lands as `benchmarks/<topic>_<YYYY-MM-DD>.md` and **must**
state, in its header: the git commit, the CPU/RAM/OS, `rustc -V`, the exact
command, the element count, and whether `target-cpu` was pinned. Current files:

- **`arm_neoverse_n1_baseline_2026-05-31.md`** — ARM Neoverse-N1 (Ampere Altra,
  Hetzner CAX21) throughput baseline for the f32/u8/u16 slice paths, captured
  both runtime-dispatch and `-C target-cpu=neoverse-n1`; an x86 (Ryzen 9 7950X)
  cross-check; the slice-tail curve fix (tail elements were on the wrong
  transfer curve); and two falsified optimization hypotheses (FDIV→recip,
  small-slice scalar fast-path).
- **`tf_dispatch_2026-04-23.md`** — BT.709 / PQ / HLG slice dispatch A/B (issue
  #10): old `#[autoversion]` scalar loop vs the `incant!` SIMD dispatcher vs the
  direct `tokens::x8` rite, plain and RGBA variants, on a Ryzen 9 7950X.

Do not commit numbers you didn't generate, and don't extrapolate one size or
host to another — measure each. Memory claims need heaptrack / `time -v`, not
estimates.

## Charts (what to plot for which decision)

| Question | Chart |
|----------|-------|
| "Which strategy is fastest?" | horizontal **bar**, sorted by throughput (Mops/s or µs per N) |
| "How does it scale with slice length?" | **line** (x = elements, log); fit `total = α + β·N` and report both the fixed per-call overhead and the per-element slope (the small-N crossover in the ARM file is exactly this α term) |
| "Is the A/B delta real / how noisy?" | **violin** or PDF of per-call times, or zenbench's paired 95% CI |

For new charts, prefer [zenbench](https://github.com/imazen/zenbench) directly —
it does the interleaving and emits a sorted throughput **bar chart**, a
self-contained **SVG** report (`--format=html`), and violin/PDF/regression plots
(plotters.rs).
