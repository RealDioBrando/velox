/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3

#include <atomic>
#include <glog/logging.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <unordered_set>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/buffer/Buffer.h"
#include "velox/common/base/Exceptions.h"
#include "velox/exec/Aggregate.h"
#include "velox/exec/OmniSubOpAggregateV3.h"
#include "velox/type/DecimalUtil.h"
#include "velox/type/HugeInt.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::functions::aggregate::v3 {

inline bool containsLazyInput(const BaseVector* vector) {
  if (vector == nullptr) {
    return false;
  }
  if (vector->isLazy()) {
    return true;
  }
  switch (vector->encoding()) {
    case VectorEncoding::Simple::CONSTANT:
    case VectorEncoding::Simple::DICTIONARY:
    case VectorEncoding::Simple::SEQUENCE:
      return containsLazyInput(vector->valueVector().get());
    case VectorEncoding::Simple::ROW: {
      const auto* row = vector->asUnchecked<RowVector>();
      for (vector_size_t child = 0; child < row->childrenSize(); ++child) {
        if (containsLazyInput(row->childAt(child).get())) {
          return true;
        }
      }
      return false;
    }
    default:
      return false;
  }
}

inline bool containsLazyInput(const VectorPtr& vector) {
  return containsLazyInput(vector.get());
}

inline bool preferNativeLazyPushdown(
    const std::vector<VectorPtr>& args,
    bool mayPushdown) {
  return mayPushdown && !args.empty() && containsLazyInput(args[0]);
}

inline OmniSubOpRowWindow makeRowWindow(
    const SelectivityVector& rows) {
  OmniSubOpRowWindow window{};
  window.begin = rows.begin();
  window.end = rows.end();
  window.value_row_offset = 0;
  window.selected_bits = rows.isAllSelected() ? nullptr : rows.allBits();
  return window;
}

inline void fillI64ColumnInner(
    DecodedVector& decoded,
    const VectorPtr& vector,
    OmniSubOpValueLayout& layout,
    const int64_t*& values,
    int32_t& valueCount,
    const int32_t*& dictionary,
    int32_t& dictionaryCount) {
  values = decoded.data<int64_t>();
  if (decoded.isConstantMapping()) {
    layout = OMNI_SUBOP_VALUE_CONSTANT;
    valueCount = 1;
    return;
  }
  valueCount = static_cast<int32_t>(decoded.base()->size());
  if (decoded.isIdentityMapping()) {
    layout = OMNI_SUBOP_VALUE_FLAT;
    return;
  }
  layout = OMNI_SUBOP_VALUE_DICTIONARY;
  dictionary = decoded.indices();
  dictionaryCount = static_cast<int32_t>(vector->size());
}

inline void fillI64Column(
    DecodedVector& decoded,
    const VectorPtr& vector,
    OmniSubOpI64Column& column) {
  column = {};
  fillI64ColumnInner(
      decoded,
      vector,
      column.layout,
      column.values,
      column.value_count,
      column.dictionary,
      column.dictionary_count);
}

inline void fillI64PartialColumn(
    DecodedVector& decoded,
    const VectorPtr& vector,
    OmniSubOpI64PartialColumn& column) {
  column = {};
  fillI64ColumnInner(
      decoded,
      vector,
      column.layout,
      column.values,
      column.value_count,
      column.dictionary,
      column.dictionary_count);
}

inline bool fillDecimalI64Column(
    DecodedVector& decoded,
    const VectorPtr& vector,
    OmniSubOpDecimalI64Column& column,
    int32_t rowLimit = -1) {
  column = {};
  const auto* values = decoded.data<int64_t>();
  if (values == nullptr) {
    // DecodedVector deliberately leaves data() null for all-null flat input.
    // Let the caller select the native path before any pointer is dereferenced.
    return false;
  }
  column.values = values;
  if (decoded.isConstantMapping()) {
    column.layout = OMNI_SUBOP_VALUE_CONSTANT;
    column.value_count = 1;
    return true;
  }
  column.value_count = static_cast<int32_t>(decoded.base()->size());
  if (decoded.isIdentityMapping()) {
    if (rowLimit >= 0) {
      column.value_count = std::min(column.value_count, rowLimit);
    }
    column.layout = OMNI_SUBOP_VALUE_FLAT;
    return true;
  }
  column.layout = OMNI_SUBOP_VALUE_DICTIONARY;
  column.dictionary = decoded.indices();
  column.dictionary_count = static_cast<int32_t>(vector->size());
  return true;
}

inline std::atomic<uint64_t>& scratchBytesMaterializedCounter() {
  static std::atomic<uint64_t> counter{0};
  return counter;
}

inline void noteScratchBytesMaterialized(size_t bytes) {
  scratchBytesMaterializedCounter().fetch_add(
      bytes, std::memory_order_relaxed);
}

inline uint64_t scratchBytesMaterialized() {
  return scratchBytesMaterializedCounter().load(std::memory_order_relaxed);
}

inline void resetScratchBytesMaterialized() {
  scratchBytesMaterializedCounter().store(0, std::memory_order_relaxed);
}

inline bool fillDecimalI128Column(
    DecodedVector& decoded,
    const VectorPtr& vector,
    int128_t& constantStorage,
    OmniSubOpDecimalI128Column& column,
    int32_t rowLimit = -1) {
  column = {};
  const auto* nativeValues = decoded.data<int128_t>();
  const BaseVector* base = decoded.base();
  const bool constantBase =
      base->encoding() == VectorEncoding::Simple::CONSTANT;
  if (decoded.isConstantMapping() || constantBase || nativeValues == nullptr) {
    constantStorage = nativeValues == nullptr
        ? int128_t(0)
        : nativeValues[decoded.index(0)];
    column.layout = OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I128;
    column.values = reinterpret_cast<const OmniSubOpDecimalValueI128*>(
        &constantStorage);
    column.value_count = 1;
    return true;
  }

  column.values = reinterpret_cast<const OmniSubOpDecimalValueI128*>(
      nativeValues);
  column.value_count = static_cast<int32_t>(base->size());
  if (decoded.isIdentityMapping()) {
    if (rowLimit >= 0) {
      column.value_count = std::min(column.value_count, rowLimit);
    }
    column.layout = OMNI_SUBOP_VALUE_FLAT_NATIVE_I128;
    return true;
  }
  column.layout = OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I128;
  column.dictionary = decoded.indices();
  column.dictionary_count = static_cast<int32_t>(vector->size());
  return true;
}

inline bool fillDecimalI64AsNativeSumColumn(
    DecodedVector& decoded,
    const VectorPtr& vector,
    int64_t& constantStorage,
    OmniSubOpDecimalI128Column& column,
    int32_t rowLimit = -1) {
  column = {};
  const auto* nativeValues = decoded.data<int64_t>();
  const BaseVector* base = decoded.base();
  const bool constantBase =
      base->encoding() == VectorEncoding::Simple::CONSTANT;
  if (decoded.isConstantMapping() || constantBase || nativeValues == nullptr) {
    constantStorage = nativeValues == nullptr
        ? int64_t(0)
        : nativeValues[decoded.index(0)];
    column.layout = OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I64;
    column.values = reinterpret_cast<const OmniSubOpDecimalValueI128*>(
        &constantStorage);
    column.value_count = 1;
    return true;
  }

  column.values = reinterpret_cast<const OmniSubOpDecimalValueI128*>(
      nativeValues);
  column.value_count = static_cast<int32_t>(base->size());
  if (decoded.isIdentityMapping()) {
    if (rowLimit >= 0) {
      column.value_count = std::min(column.value_count, rowLimit);
    }
    column.layout = OMNI_SUBOP_VALUE_FLAT_NATIVE_I64;
    return true;
  }
  column.layout = OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I64;
  column.dictionary = decoded.indices();
  column.dictionary_count = static_cast<int32_t>(vector->size());
  return true;
}
inline bool fillBitpackedU8Column(
    DecodedVector& decoded,
    const VectorPtr& vector,
    uint8_t& constantStorage,
    OmniSubOpU8Column& column,
    int32_t rowLimit = -1) {
  column = {};
  const BaseVector* base = decoded.base();
  if (decoded.isConstantMapping() ||
      base->encoding() == VectorEncoding::Simple::CONSTANT) {
    bool value = false;
    if (base->encoding() == VectorEncoding::Simple::CONSTANT) {
      value = base->asUnchecked<ConstantVector<bool>>()->valueAt(0);
    } else if (base->encoding() == VectorEncoding::Simple::FLAT) {
      const auto* words =
          base->asUnchecked<FlatVector<bool>>()->rawValues<uint64_t>();
      value = words != nullptr &&
          bits::isBitSet(words, decoded.index(0));
    }
    constantStorage = value ? 1 : 0;
    column.layout = OMNI_SUBOP_VALUE_CONSTANT;
    column.values = &constantStorage;
    column.value_count = 1;
    return true;
  }

  if (base->encoding() != VectorEncoding::Simple::FLAT) {
    return false;
  }
  const auto* words =
      base->asUnchecked<FlatVector<bool>>()->rawValues<uint64_t>();
  if (words == nullptr) {
    constantStorage = 0;
    column.layout = OMNI_SUBOP_VALUE_CONSTANT;
    column.values = &constantStorage;
    column.value_count = 1;
    return true;
  }

  column.values = reinterpret_cast<const uint8_t*>(words);
  column.value_count = static_cast<int32_t>(base->size());
  if (decoded.isIdentityMapping()) {
    if (rowLimit >= 0) {
      column.value_count = std::min(column.value_count, rowLimit);
    }
    column.layout = OMNI_SUBOP_VALUE_FLAT_BITPACKED_U8;
    return true;
  }
  column.layout = OMNI_SUBOP_VALUE_DICTIONARY_BITPACKED_U8;
  column.dictionary = decoded.indices();
  column.dictionary_count = static_cast<int32_t>(vector->size());
  return true;
}

template <typename TInput>
inline bool fillRescaledDecimalI128Column(
    DecodedVector& decoded,
    const VectorPtr& vector,
    uint8_t inputScale,
    uint8_t accumulatorScale,
    std::vector<OmniSubOpDecimalValueI128>& scratch,
    OmniSubOpDecimalI128Column& column) {
  column = {};
  const auto* nativeValues = decoded.data<TInput>();
  if (nativeValues == nullptr) {
    return false;
  }

  auto convert = [&](int32_t index) {
    int128_t rescaled = 0;
    const auto status = DecimalUtil::rescaleWithRoundUp(
        nativeValues[index],
        LongDecimalType::kMaxPrecision,
        inputScale,
        LongDecimalType::kMaxPrecision,
        accumulatorScale,
        rescaled);
    if (!status.ok()) {
      VELOX_USER_FAIL("{}", status.message());
    }
    return OmniSubOpDecimalValueI128{
        static_cast<int64_t>(HugeInt::upper(rescaled)),
        HugeInt::lower(rescaled)};
  };

  if (decoded.isConstantMapping()) {
    column.layout = OMNI_SUBOP_VALUE_CONSTANT;
    column.value_count = 1;
    scratch.resize(1);
    noteScratchBytesMaterialized(sizeof(OmniSubOpDecimalValueI128));
    scratch[0] = convert(0);
    column.values = scratch.data();
    return true;
  }

  const auto valueCount = static_cast<int32_t>(decoded.base()->size());
  if (decoded.isIdentityMapping()) {
    column.layout = OMNI_SUBOP_VALUE_FLAT;
  } else {
    column.layout = OMNI_SUBOP_VALUE_DICTIONARY;
    column.dictionary = decoded.indices();
    column.dictionary_count = static_cast<int32_t>(vector->size());
  }
  column.value_count = valueCount;
  scratch.resize(valueCount);
  noteScratchBytesMaterialized(
      static_cast<size_t>(valueCount) * sizeof(OmniSubOpDecimalValueI128));
  for (int32_t i = 0; i < valueCount; ++i) {
    scratch[i] = convert(i);
  }
  column.values = scratch.data();
  return true;
}
inline void fillNullMask(
    DecodedVector& decoded,
    const VectorPtr& vector,
    const SelectivityVector& rows,
    OmniSubOpNullMask& mask) {
  mask = {};
  if (!decoded.mayHaveNulls()) {
    mask.layout = OMNI_SUBOP_MASK_NONE;
    return;
  }
  if (decoded.isConstantMapping()) {
    mask.layout = OMNI_SUBOP_MASK_CONSTANT;
    mask.constant_is_null = decoded.isNullAt(0) ? 1 : 0;
    return;
  }

  mask.polarity = OMNI_SUBOP_SET_MEANS_VALID;
  if (decoded.isIdentityMapping() || decoded.hasExtraNulls()) {
    mask.layout = OMNI_SUBOP_MASK_ROW;
    mask.bits = decoded.nulls(&rows);
    mask.bit_count = static_cast<int32_t>(vector->size());
    return;
  }

  mask.layout = OMNI_SUBOP_MASK_DICTIONARY;
  mask.bits = decoded.base()->rawNulls();
  mask.bit_count = static_cast<int32_t>(decoded.base()->size());
  mask.dictionary = decoded.indices();
  mask.dictionary_count = static_cast<int32_t>(vector->size());
}

struct DecimalSoAMergeConstantStorage {
  int128_t i128{0};
  int64_t i64{0};
  uint8_t u8{0};
};

struct NoopBufferReleaser {
  void addRef() const noexcept {}
  void release() const noexcept {}
};

inline VectorPtr mapRowChildThroughMapping(
    const VectorPtr& child,
    DecodedVector& decoded,
    vector_size_t size) {
  if (decoded.isIdentityMapping()) {
    return child;
  }
  if (decoded.isConstantMapping()) {
    return BaseVector::wrapInConstant(size, decoded.index(0), child);
  }
  auto indices = BufferView<NoopBufferReleaser>::create(
      reinterpret_cast<const uint8_t*>(decoded.indices()),
      static_cast<size_t>(size) * sizeof(int32_t),
      NoopBufferReleaser{});
  return BaseVector::wrapInDictionary(nullptr, indices, size, child);
}

template <typename TSumType>
inline bool fillDecimalSoAMergeInput(
    DecodedVector& decoded,
    const VectorPtr& arg,
    const SelectivityVector& rows,
    DecimalSoAMergeConstantStorage& storage,
    OmniSubOpDecimalSumSoAMergeBatch& batch) {
  const auto size = static_cast<int32_t>(arg->size());
  const auto* row = decoded.base()->asUnchecked<RowVector>();
  VELOX_CHECK_NOT_NULL(row);
  auto sumChild = mapRowChildThroughMapping(row->childAt(0), decoded, size);
  auto emptyChild = mapRowChildThroughMapping(row->childAt(1), decoded, size);
  // Keep child decodes aligned with the top-level row selection. Some
  // wrappers (for example dictionary nulls) require nulls(&rows) to use the
  // same rows that were supplied to decode().
  DecodedVector sumDecoded(*sumChild, rows, true);
  DecodedVector emptyDecoded(*emptyChild, rows, true);

  if constexpr (std::is_same_v<TSumType, int128_t>) {
    if (!fillDecimalI128Column(
            sumDecoded,
            sumChild,
            storage.i128,
            batch.sums,
            static_cast<int32_t>(rows.end()))) {
      return false;
    }
  } else {
    if (!fillDecimalI64AsNativeSumColumn(
            sumDecoded,
            sumChild,
            storage.i64,
            batch.sums,
            static_cast<int32_t>(rows.end()))) {
      return false;
    }
  }

  if (!fillBitpackedU8Column(
          emptyDecoded,
          emptyChild,
          storage.u8,
          batch.empty_flags,
          static_cast<int32_t>(rows.end()))) {
    return false;
  }

  batch.rows = makeRowWindow(rows);
  fillNullMask(decoded, arg, rows, batch.nulls);
  fillNullMask(sumDecoded, sumChild, rows, batch.sum_nulls);
  fillNullMask(emptyDecoded, emptyChild, rows, batch.empty_nulls);
  batch.empty_value_row_offset = 0;
  batch.invalid_flags.layout = OMNI_SUBOP_VALUE_FLAT;
  batch.invalid_flags.values = nullptr;
  batch.invalid_flags.value_count = 0;
  batch.invalid_nulls.layout = OMNI_SUBOP_MASK_NONE;
  batch.invalid_value_row_offset = 0;
  batch.overflows.layout = OMNI_SUBOP_VALUE_FLAT;
  batch.overflows.values = nullptr;
  batch.overflows.value_count = 0;
  batch.overflow_nulls.layout = OMNI_SUBOP_MASK_NONE;
  batch.overflow_value_row_offset = 0;
  return true;
}

inline void fillI64ValueState(
    char** groups,
    char* singleGroup,
    bool single,
    int32_t valueOffset,
    int32_t nullByte,
    uint8_t nullMask,
    uint64_t* numNulls,
    OmniSubOpI64ValueStateView& state) {
  state = {};
  state.mapping = single ? OMNI_SUBOP_STATE_SINGLE
                         : OMNI_SUBOP_STATE_GROUP_BASES;
  state.single_base = single ? singleGroup : nullptr;
  state.group_bases = single ? nullptr : groups;
  state.value_offset = valueOffset;
  state.empty_state.byte_offset = nullByte;
  state.empty_state.set_mask = nullMask;
  state.empty_state.polarity = OMNI_SUBOP_SET_MEANS_EMPTY;
  state.empty_state.count_policy =
      OMNI_SUBOP_NULL_COUNT_DECREMENT_ON_CLEAR;
  state.empty_state.null_count = numNulls;
}

inline void fillI64CounterState(
    char** groups,
    char* singleGroup,
    bool single,
    int32_t valueOffset,
    OmniSubOpI64CounterStateView& state) {
  state = {};
  state.mapping = single ? OMNI_SUBOP_STATE_SINGLE
                         : OMNI_SUBOP_STATE_GROUP_BASES;
  state.single_base = single ? singleGroup : nullptr;
  state.group_bases = single ? nullptr : groups;
  state.value_offset = valueOffset;
}

inline OmniSubOpDecimalStateLayout makeDecimalStateLayout(
    int32_t sumOffset,
    int32_t overflowOffset,
    int32_t flagsOffset) {
  OmniSubOpDecimalStateLayout layout{};
  layout.kind = OMNI_SUBOP_DECIMAL_SUM_I128;
  layout.sum_offset = sumOffset;
  layout.overflow_offset = overflowOffset;
  layout.flags_offset = flagsOffset;
  layout.empty_mask = OMNI_SUBOP_DECIMAL_EMPTY;
  layout.invalid_mask = OMNI_SUBOP_DECIMAL_INVALID;
  layout.word_order = OMNI_SUBOP_DECIMAL_WORD_LOW_HIGH;
  layout.state_model = OMNI_SUBOP_DECIMAL_STATE_FLAGS;
  layout.low_offset = -1;
  layout.high_offset = -1;
  layout.explicit_word_offsets = 0;
  return layout;
}

inline bool isPreWriteFallbackStatus(int32_t status) {
  return status == OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE ||
      status == OMNI_SUBOP_AGG_INVALID_BATCH;
}

inline const char* aggregateStatusName(int32_t status) {
  switch (status) {
    case OMNI_SUBOP_AGG_OK:
      return "OK";
    case OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE:
      return "UNSUPPORTED_BEFORE_WRITE";
    case OMNI_SUBOP_AGG_FATAL_AFTER_WRITE:
      return "FATAL_AFTER_WRITE";
    case OMNI_SUBOP_AGG_INVALID_PLAN:
      return "INVALID_PLAN";
    case OMNI_SUBOP_AGG_INVALID_BATCH:
      return "INVALID_BATCH";
    case OMNI_SUBOP_AGG_OVERFLOW_AFTER_WRITE:
      return "OVERFLOW_AFTER_WRITE";
    case OMNI_SUBOP_AGG_STATE_ERROR_AFTER_WRITE:
      return "STATE_ERROR_AFTER_WRITE";
    case OMNI_SUBOP_AGG_INTERNAL_ERROR:
      return "INTERNAL_ERROR";
    default:
      return "UNKNOWN";
  }
}

// Emit one production-safe success observation per family/operation. This
// proves that a v3 entry returned OK after processing at least one batch; it is
// intentionally independent of the test-only update-call hook.
inline void logExecutionOnce(
    const char* family,
    const char* operation,
    const OmniSubOpAggregateMetrics* metrics) {
  static std::mutex mutex;
  static std::unordered_set<std::string> logged;
  const std::string key = std::string(family) + ":" + operation;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!logged.insert(key).second) {
      return;
    }
  }
  if (metrics == nullptr) {
    LOG(INFO) << "OmniSubOperator v3 execution: family=" << family
              << " operation=" << operation << " metrics=disabled";
    return;
  }
  LOG(INFO) << "OmniSubOperator v3 execution: family=" << family
            << " operation=" << operation
            << " selected_rows=" << metrics->selected_rows
            << " contributing_rows=" << metrics->contributing_rows
            << " null_skipped_rows=" << metrics->null_skipped_rows
            << " state_updates=" << metrics->state_updates
            << " backend_id=" << metrics->backend_id;
}

inline std::atomic<uint64_t>& updateCallCounter() {
  static std::atomic<uint64_t> counter{0};
  return counter;
}

inline uint64_t updateCallCount() {
  return updateCallCounter().load(std::memory_order_relaxed);
}

inline void resetUpdateCallCount() {
  updateCallCounter().store(0, std::memory_order_relaxed);
}
inline bool handleUpdateStatus(int32_t status, const char* operation) {
  updateCallCounter().fetch_add(1, std::memory_order_relaxed);
  if (status == OMNI_SUBOP_AGG_OK) {
    return true;
  }
  if (isPreWriteFallbackStatus(status)) {
    return false;
  }
  VELOX_FAIL(
      "OmniSubOperator {} failed with kernel status {} ({})",
      operation,
      status,
      aggregateStatusName(status));
}

inline bool handleExtractStatus(int32_t status, const char* operation) {
  if (status == OMNI_SUBOP_AGG_OK) {
    return true;
  }
  if (isPreWriteFallbackStatus(status)) {
    return false;
  }
  VELOX_FAIL(
      "OmniSubOperator {} failed with kernel status {} ({})",
      operation,
      status,
      aggregateStatusName(status));
}

inline bool extractStatusSucceeded(int32_t status, const char* operation) {
  return handleExtractStatus(status, operation);
}

inline void publishI64Extract(
    const std::vector<int64_t>& values,
    const std::vector<uint8_t>& nullFlags,
    int32_t numGroups,
    bool nullable,
    VectorPtr* result) {
  auto* flat = (*result)->as<FlatVector<int64_t>>();
  VELOX_CHECK_NOT_NULL(flat);
  flat->resize(numGroups);
  auto* rawValues = flat->mutableRawValues();
  for (int32_t i = 0; i < numGroups; ++i) {
    rawValues[i] = values[i];
    flat->setNull(i, nullable && nullFlags[i] != 0);
  }
}

inline bool extractI64(
    OmniSubOpSumI64ExtractV3 entry,
    const OmniSubOpSumI64Plan* plan,
    OmniSubOpI64ValueStateView state,
    int32_t numGroups,
    VectorPtr* result,
    bool nullable) {
  std::vector<int64_t> values(numGroups, 0);
  std::vector<uint8_t> nullFlags(nullable ? numGroups : 0, 0);
  OmniSubOpI64ExtractBatch batch{};
  batch.num_groups = numGroups;
  batch.state = state;
  batch.output.values = values.data();
  batch.output.null_flags = nullable ? nullFlags.data() : nullptr;
  if (!extractStatusSucceeded(entry(plan, &batch), "SUM i64 extract")) {
    return false;
  }
  logExecutionOnce("sum_i64", "extract", nullptr);
  publishI64Extract(values, nullFlags, numGroups, nullable, result);
  return true;
}

inline bool extractI64(
    OmniSubOpCountExtractV3 entry,
    const OmniSubOpCountPlan* plan,
    OmniSubOpI64CounterStateView state,
    int32_t numGroups,
    VectorPtr* result,
    bool nullable) {
  std::vector<int64_t> values(numGroups, 0);
  std::vector<uint8_t> nullFlags(nullable ? numGroups : 0, 0);
  OmniSubOpCountExtractBatch batch{};
  batch.num_groups = numGroups;
  batch.state = state;
  batch.output.values = values.data();
  batch.output.null_flags = nullable ? nullFlags.data() : nullptr;
  if (!extractStatusSucceeded(entry(plan, &batch), "COUNT extract")) {
    return false;
  }
  logExecutionOnce("count", "extract", nullptr);
  publishI64Extract(values, nullFlags, numGroups, nullable, result);
  return true;
}

inline bool extractI64(
    OmniSubOpMinMaxI64ExtractV3 entry,
    const OmniSubOpMinMaxI64Plan* plan,
    OmniSubOpI64ValueStateView state,
    int32_t numGroups,
    VectorPtr* result,
    bool nullable) {
  std::vector<int64_t> values(numGroups, 0);
  std::vector<uint8_t> nullFlags(nullable ? numGroups : 0, 0);
  OmniSubOpMinMaxI64ExtractBatch batch{};
  batch.num_groups = numGroups;
  batch.state = state;
  batch.output.values = values.data();
  batch.output.null_flags = nullable ? nullFlags.data() : nullptr;
  if (!extractStatusSucceeded(entry(plan, &batch), "MIN/MAX i64 extract")) {
    return false;
  }
  logExecutionOnce("min_max_i64", "extract", nullptr);
  publishI64Extract(values, nullFlags, numGroups, nullable, result);
  return true;
}

template <typename TResult>
bool extractDecimal(
    OmniSubOpDecimalSumExtractV3 entry,
    const OmniSubOpDecimalSumPlan* plan,
    char* const* groupBases,
    const OmniSubOpDecimalStateLayout& layout,
    int32_t numGroups,
    VectorPtr* result) {
  std::vector<OmniSubOpDecimalValueI128> values(numGroups);
  std::vector<uint8_t> nullFlags(numGroups, 0);
  OmniSubOpDecimalSumExtractBatch batch{};
  batch.num_groups = numGroups;
  batch.group_bases = groupBases;
  batch.state_layout = layout;
  batch.output.values = values.data();
  batch.output.null_flags = nullFlags.data();
  if (!handleExtractStatus(entry(plan, &batch), "decimal SUM extract")) {
    return false;
  }
  logExecutionOnce("decimal_sum", "extract", nullptr);

  auto* flat = (*result)->as<FlatVector<TResult>>();
  VELOX_CHECK_NOT_NULL(flat);
  flat->resize(numGroups);
  auto* rawValues = flat->mutableRawValues();
  for (int32_t i = 0; i < numGroups; ++i) {
    if (nullFlags[i] != 0) {
      flat->setNull(i, true);
      continue;
    }
    const auto value = HugeInt::build(values[i].high, values[i].low);
    rawValues[i] = static_cast<TResult>(value);
    flat->setNull(i, false);
  }
  return true;
}
} // namespace facebook::velox::functions::aggregate::v3

#endif // VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
