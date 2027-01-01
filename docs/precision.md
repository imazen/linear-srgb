# Precision review

For the scalar and SIMD math dependencies, see the
[transcendental inventory](transcendentals.md).

## Continuous sRGB to u8

The default scalar and slice encoders round to the nearest byte on the
continuous sRGB curve. The RGBA functions use the same rule for RGB.
Unpremultiplication first multiplies by the f32 reciprocal of alpha above
the visibility threshold. Alpha is scaled linearly in f64.

The 4 KiB table stores 1,024 little-endian words. The top bits of
`x + 1/128` select narrower cells near black. Each cell contains at most
one rounding transition. Adding the biased low bits of the original input
to its table word carries into the high byte exactly at that transition.
Using the original input preserves distinctions lost in the addition.
The generator checks cell boundaries, residual wrap and all 255 cuts.
Run `cargo run --release --example generate_all_luts` to verify both tables.
Only `--write` replaces them. Compilation decodes the bytes to native words
and requires no transcendental evaluation or runtime initialization.

Run `cargo run --release --example u8_encode_accuracy -- --exhaustive`
to compare all 1,065,353,217 nonnegative f32 inputs through one against the
forward f64 formula. The packed encoder has zero differences. The previous
12-bit grid differed by one code at 13,317,766 inputs. Existing output
hashes containing u8 RGB can therefore change. The curve and u16 paths
are unchanged. The u16 polynomial can still miss the nearest code for
arbitrary f32 input.

## November 2026 reference checks

Measured against f64 formula evaluations with the crate's continuous sRGB
constants on x86-64 and ARM Neoverse-N1. The grid has 4,194,304 uniform linear
values and 1,048,576 dark log-spaced values. Integer domains are exhaustive.
See the [encode experiments](../benchmarks/u8_encode_2026-11-05.md).

| Function / family | Result | Precision choice |
|---|---|---|
| Previous `linear_to_srgb_u8`, slice and RGBA RGB | 64,806 / 4,194,304 uniform and 84,213 / 1,048,576 dark inputs differ by one code | 12-bit index into a 4 KiB table |
| `linear_to_srgb_u16_slice` | 44,579 / 5,242,880 differ by one code | f32 rational polynomial and quantization |
| `srgb_u8_to_linear` | 0 / 256 differ from f64 rounded to f32 | 256-entry f32 table |
| `srgb_u16_to_linear` | 59,538 / 65,536 differ, maximum 9 ULP | Reciprocal normalization and polynomial table generation |
| u8 / u16 decode→encode | 0 / 256 and 0 / 65,536 differences | Round-trip property only |
| 8/10/12/14-bit codes through canonical u16 and linear | Every code returns | Does not test values between codes |

Clamped `default` f32 scalar and slice conversions evaluate the same f32
polynomial and agree under the same fusion policy. The clamped `precise`
functions use platform `powf` and can differ across libm implementations.
Extended `precise` f32 sRGB uses the same portable power as the extended
slice functions above magnitude 8 on decode or 64 on encode. Generic
`lut` tables and interpolation add index and interpolation error.

## Row and tier fixes

Compared with 0.6.12, plain slices and direct token slice hooks process
tails with the same arithmetic as complete vectors. HDR RGBA paths preserve
alpha around the plain kernels, including the corrected near-black PQ
formula. u16 decode tails use their slice's f32 polynomial; RGBA u16 encoding
shares the plain encoder. AVX-512 PQ hooks use the shared corrected kernel.

Trailing f32 samples, scalar-tier output, near-black PQ output, and some u16
RGBA samples change. Consumers with output digests must review and regenerate
them after the dependency update. No digest fixtures were relaxed.

The BT.709, PQ and HLG single-value and slice kernels use the same
arithmetic policy. Held native proofs use hardware fusion, and the scalar
tier uses portable fusion on native. Strict WASM uses separate operations
unless `precise-portable` requests fused arithmetic. Default relaxed SIMD
follows the engine's rounding mode. Libm-based sRGB formulas retain their
own precision contract.

| Curve | NaN | Negative infinity | Positive infinity |
| --- | --- | --- | --- |
| Clamped sRGB and IEC sRGB | +0 | +0 | 1 |
| Extended sRGB | NaN | −∞ | +∞ |
| Gamma | NaN | +0 | 1 |
| BT.709 | NaN | −∞ | +∞ |
| PQ | NaN | +0 | 1 |
| HLG | +0 | +0 | +∞ |

Clamped sRGB, gamma, PQ and HLG return positive zero for either input zero.
Extended sRGB and BT.709 keep the sign of zero. NaN payloads can vary.
Gamma's scalar and slice paths share the subnormal policy. PQ OETF uses
the reference formula for positive inputs below 1e-7 and the small
rational fit from 1e-7 up to its segment boundary.

The extended sRGB encoder retains its fit through magnitude 64. On native
x86-64, the output is 5.913036 at 64 and 5.9130306 at the next f32 input,
a downward step of about 5.25e-6 at the switch to the analytic curve.

## `precise-portable` usage audit (2026-11-10)

The feature is off by default. It changes the WASM `Mla` implementation from
`mul_add_relaxed` to `mul_add_fused`; native targets select fused arithmetic
regardless. It does not replace platform scalar power or establish a portable
implementation of every math operation. The empty Cargo feature declaration
still enables the corresponding Rust `cfg`.

The explicit strict-WASM precise mode runs in
[the numerical golden workflow](../.github/workflows/numerical-goldens.yml).
It was also exercised in the earlier
[zenpixels tier-bit study](https://github.com/imazen/zenpixels/blob/3286169c7ef5b1e66ac841c3d8204eb54e390f8c/benchmarks/tier-bits/README.md).
The downstream
[zenpixels-convert feature](https://github.com/imazen/zenpixels/blob/3286169c7ef5b1e66ac841c3d8204eb54e390f8c/zenpixels-convert/Cargo.toml)
forwards to `linear-srgb/precise-portable`, but its defaults do not enable it.
Searching accessible imazen default-branch Cargo manifests found no other
explicit downstream enablement. This does not establish production usage or
exclude command-line feature selection, private builds or unindexed branches.

## Other precision policies

- Integer output saturates. Extended f32 functions preserve signs and permit
  out-of-range values; clamped functions do not.
- Unpremultiplication zeros RGB at alpha ≤ `UNPREMUL_ALPHA_THRESHOLD`
  (1/1024). This deliberately differs from division for every positive alpha.
- Continuous and textbook sRGB differ across the power branch; see
  [the constant comparison](iec.md). ICC transforms must honor profile TRCs.
- Continuous BT.709 constants differ from rounded broadcast constants. HLG
  inverse OETF is not a full display EOTF including an OOTF.
- Changing polynomial degree, FMA or normalization changes bits even when
  integer round trips pass. Preserve reference-port math in metric and codec
  crates instead of substituting an approximate curve.

## Recommendation

A wider uniform table alone still leaves rounding errors. The packed u8
table above supersedes the earlier table-plus-threshold prototype.

Keep the curve for this patch; evaluate textbook sRGB as the next default
with an explicit continuous compatibility policy. Leave matrices, luma,
display modeling and reference-exact transcendentals with their numerical
owners. Unused workspace table types are API-review candidates, not
authorization to remove public functions.

Float LUT interpolation now evaluates `lower + fraction * (upper - lower)`
with one fused operation. The earlier two-product form lost near-black
precision and differed by target FMA availability (63,274 / 160,800 sampled
`SrgbConverter` results differed across x86/ARM, up to 3,226,306 ULP near zero).
The revision fixes cancellation; `precise`/IEC powf paths still inherit platform
libm rounding and are not a cross-platform bit-exact API. NaN sign/payload
and out-of-domain transcendental results are not portable contracts.

The 5,242,880-point uniform/dark grid measures default scalar decode/encode
maxima of 8/10 ULP and dispatched slice maxima of 11/12 ULP against C0
f64→f32. The `precise` paths measure 6/3 ULP; the converter's interpolated
encode reaches 4367 ULP (absolute error 1.6270163367089474e-5), and the
sqrt-indexed u16 fast table differs at 1,177,899 samples, max one code.
These grid results replace the unsupported README SIMD 4/5-ULP summary.

Clamping is API-specific: ordinary sRGB/gamma functions and integer outputs
clamp, while BT.709 preserves its linear negative branch and HDR transfer
functions do not apply a common upper-unit clamp. Their valid transfer domain
and display-light normalization must be chosen by the caller.

Extended sRGB fits measure 8/7 ULP maxima over the same unit-range grid.
BT.709 decode/encode measure scalar maxima 69/30 ULP and slice maxima 69/29;
HLG 4/6 ULP at both; PQ scalar 955/61 ULP and slice 1662/61 ULP. PQ decode's
slice maximum relative error is 1.0241151287345248e-4 on this grid, while its
maximum absolute normalized error is 0.33144092779103906 u16-code units.
See [full float measurements](../benchmarks/precision_f32_2026-11-05.md)
for domains, counts and separate relative/absolute errors. The near-black
formula fallback remains approximate f32 arithmetic, not exact rounding.

Replaying the same dense oracle against0.6.12 confirms that the measured
sRGB polynomial maxima already applied to the release. The released PQ
vector decode reaches369.12907035951235 normalized u16-code units of
absolute error; the corrected near-black path measures0.33144092779103906.
The existing79-code historical note understated the denser sampled error.
