# Velox Aggregate v3 ABI notes

Status: synchronized with the current `aggregate_v3.h` and
`aggregate_v3_provider.h`.

The current ABI contains all required SUM, COUNT, int64 MIN/MAX, decimal SUM,
SoA decimal merge, and decimal partial-extract provider entries. The Velox
integration is synchronized to this finalized surface.

Implementation notes:

- Decimal merge uses `OmniSubOpDecimalSumSoAMergeBatch` and
  `omni_subop_decimal_sum_soa_merge_v3`; the previous AoS partial array is gone.
- Decimal intermediate extraction uses
  `OmniSubOpDecimalSumPartialExtractBatch` and
  `omni_subop_decimal_sum_partial_extract_v3`; the adapter-local state
  extraction is gone.
- Decimal128 values and boolean flags use additive native-I128 and bit-packed
  U8 layouts directly; the former row-aligned SoA scratch bridge is removed.
- The Velox adapter still synchronizes the engine group null bit after decimal
  provider updates so native fallback and native publication remain coherent.
- Provider plans are created at aggregate construction and released with the
  aggregate object.

- Lazy detection recursively traverses ROW children and
  constant/dictionary/sequence wrappers, including decimal partial
  `ROW(sum, isEmpty)` inputs.
- Dictionary/null ROW partial merge input mapping is covered by a dedicated
  adapter contract test.

## Native Decimal128/I64 and bit-packed flag layouts

The additive ABI is adopted directly:

- `OMNI_SUBOP_VALUE_FLAT_NATIVE_I128`
- `OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I128`
- `OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I128`
- `OMNI_SUBOP_VALUE_FLAT_BITPACKED_U8`
- `OMNI_SUBOP_VALUE_DICTIONARY_BITPACKED_U8`
- `OMNI_SUBOP_VALUE_FLAT_NATIVE_I64`
- `OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I64`
- `OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I64`

Decimal128 raw input points at Velox host-native `int128_t` values. The
adapter preserves flat, constant, and dictionary mappings and never creates a
row-aligned `OmniSubOpDecimalValueI128` array on the normal path.

Decimal SoA merge points at the input row's native sum child and boolean
`isEmpty` child. Boolean values use Velox's raw bit words plus decoded
dictionary indices; no byte-per-row flag array or temporary sum-null words are
created. A 4-bit slice starting at element 3 is covered by the adapter contract
test to confirm that Velox normalizes the borrowed bit pointer and residual bit
offset correctly.

`decimalScratch_` remains only for an explicit scale-rescaling conversion.
There is no `sumScratch_`: short-decimal intermediate sums borrow native int64
elements through the native-I64 SoA layouts and the kernel sign-extends them.
Instrumented tests cover both int128 and reachable int64 intermediate sums and
assert zero materialized scratch bytes while v3 update calls execute.

## Final P1-03/P1-13 reviewer evidence

`containsLazyInput` is recursive through ROW children and
constant/dictionary/sequence wrappers. The final integration test set includes:

- `lazyInputPrefersNativePushdown`: flat lazy scalar, nested ROW, decimal
  partial `ROW(sum, isEmpty)`, and dictionary/constant/sequence wrappers;
- `lazyRawEntrypointsHonorPushdown`: grouped and single raw entry points for
  SUM, COUNT, MIN, and MAX, with `mayPushdown` true and false;
- `lazyDecimalRowMergeHonorsPushdown`: grouped and single decimal merge with a
  lazy sum child, with `mayPushdown` true and false;
- `dictionaryNullRowPartialMergeContract`: dictionary-wrapped ROW with outer
  nulls and nullable sum/empty children, including a real kernel update.

Final velox-10.3 evidence (GCC 10.3.1):

- focused ON: `21/21` PASS;
- full ON: `144/144` PASS;
- full OFF: `125/125` PASS;
- ON cache: `OMNI_SUBOP_INSTALL_PREFIX=/work/aggregate-v3-build/omni-subop-install-gcc10`,
  `OMNI_SUBOP_INCLUDE_DIR=<prefix>/include`,
  `OMNI_SUBOP_ENABLE_AGGREGATE_V3=ON`,
  `VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3=ON`;
- `build.ninja` contains the installed include path;
- installed `aggregate_v3.h` SHA-256:
  `0d7e7ff5011a4c8fcf81e45987b02e17934b87f095653c20cfe1213cd1ed8855`;
- logs: `/work/aggregate-v3-velox/final-review-focused-on.log`,
  `final-review-full-on.log`, `final-review-full-off.log`,
  `final-review-build-on.log`, `final-review-build-off.log`.

## P0-05/P1-14 closure

Decimal partial extraction now consumes the partial-extract overflow delta,
adjusts it with `DecimalUtil::adjustSumForOverflow`, validates the result with
`DecimalUtil::valueInPrecisionRange`, and applies an explicit `int64_t` range
check when `TSumType=int64_t`. Recoverable overflow publishes the adjusted
sum; nonrecoverable overflow and out-of-precision results publish a null sum
with `isEmpty=false`.

Checked int64 SUM and strict-null decimal SUM require all relevant plan
creators at construction. A missing creator, unsupported plan, or
`INVALID_BATCH`/`UNSUPPORTED_BEFORE_WRITE` runtime status fails explicitly for
those policies rather than falling back to native. Ordinary wrap/default
policies continue to use native fallback. Lazy pushdown remains allowed for
the ordinary path.

Because Velox `AggregateInfo` maps intermediate phases to `kPartial`, the
adapter binds raw, merge, partial-extract, and final-extract entries together
for SUM/decimal aggregate objects so intermediate execution cannot silently
lose the required merge or partial-extract plan.

Final ON/OFF evidence:
- focused ON `25/25` PASS;
- full ON `148/148` PASS;
- full OFF `125/125` PASS;
- logs and source hashes are recorded in `TASKS.md`.

Checked int64 SUM and strict-null decimal SUM now reject lazy native pushdown when
mayPushdown=true; default wrap/wrap-track policies retain lazy native fallback
semantics. Grouped/single raw and merge tests cover both policy classes.
