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

#include "velox/functions/lib/aggregates/MinMaxAggregateBase.h"

#include <limits>
#include <utility>
#include "velox/exec/AggregationHook.h"
#include "velox/functions/lib/CheckNestedNulls.h"
#include "velox/functions/lib/aggregates/Compare.h"
#include "velox/functions/lib/aggregates/SimpleNumericAggregate.h"
#include "velox/functions/lib/aggregates/SingleValueAccumulator.h"
#include "velox/type/FloatingPointUtil.h"
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
#include "velox/exec/OmniSubOpAggregateV3.h"
#include "velox/functions/lib/aggregates/OmniSubOpAggregateV3Helpers.h"
#endif

namespace facebook::velox::functions::aggregate {

namespace {

template <typename T>
struct MinMaxTrait : public std::numeric_limits<T> {};

template <typename T>
class SimpleNumericMinMaxAggregate : public SimpleNumericAggregate<T, T, T> {
  using BaseAggregate = SimpleNumericAggregate<T, T, T>;

 public:
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  explicit SimpleNumericMinMaxAggregate(
      TypePtr resultType,
      TimestampPrecision precision,
      exec::AggregateV3MinMaxI64Plans plans = {})
      : BaseAggregate(resultType),
        plans_(std::move(plans)),
        timestampPrecision_(precision) {}
#else
  explicit SimpleNumericMinMaxAggregate(
      TypePtr resultType,
      TimestampPrecision precision)
      : BaseAggregate(resultType), timestampPrecision_(precision) {}
#endif

  int32_t accumulatorFixedWidthSize() const override {
    return sizeof(T);
  }

  int32_t accumulatorAlignmentSize() const override {
    if constexpr (std::is_same_v<T, int128_t>) {
      // Some CPUs do not support misaligned int128_t access.
      return static_cast<int32_t>(sizeof(int128_t));
    } else if constexpr (std::is_same_v<T, int64_t>) {
      // The v3 kernel requires naturally aligned int64 state.
      return alignof(int64_t);
    } else {
      return 1;
    }
  }

  bool supportsToIntermediate() const override {
    return true;
  }

  void toIntermediate(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      VectorPtr& result) const override {
    this->singleInputAsIntermediate(rows, args, result);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if constexpr (std::is_same_v<T, int64_t>) {
      if (plans_.extract.active()) {
        OmniSubOpI64ValueStateView state;
        v3::fillI64ValueState(
            groups,
            nullptr,
            false,
            this->offset_,
            this->nullByte_,
            this->nullMask_,
            &this->numNulls_,
            state);
        if (v3::extractI64(
                plans_.extract.entry,
                plans_.extract.plan,
                state,
                numGroups,
                result,
                true)) {
          return;
        }
      }
    }
#endif
    if constexpr (std::is_same_v<T, Timestamp>) {
      // Truncate timestamps to corresponding precision.
      BaseAggregate::template doExtractValues<Timestamp>(
          groups, numGroups, result, [&](char* group) {
            auto ts =
                *BaseAggregate::Aggregate::template value<Timestamp>(group);
            return Timestamp::truncate(ts, timestampPrecision_);
          });
    } else {
      BaseAggregate::template doExtractValues<T>(
          groups, numGroups, result, [&](char* group) {
            return *BaseAggregate::Aggregate::template value<T>(group);
          });
    }
  }

  void extractAccumulators(char** groups, int32_t numGroups, VectorPtr* result)
      override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if constexpr (std::is_same_v<T, int64_t>) {
      if (plans_.extract.active()) {
        OmniSubOpI64ValueStateView state;
        v3::fillI64ValueState(
            groups,
            nullptr,
            false,
            this->offset_,
            this->nullByte_,
            this->nullMask_,
            &this->numNulls_,
            state);
        if (v3::extractI64(
                plans_.extract.entry,
                plans_.extract.plan,
                state,
                numGroups,
                result,
                true)) {
          return;
        }
      }
    }
#endif
    BaseAggregate::template doExtractValues<T>(
        groups, numGroups, result, [&](char* group) {
          return *BaseAggregate::Aggregate::template value<T>(group);
        });
  }

 protected:
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  bool tryRawGrouped(
      OmniSubOpMinMaxKind kind,
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if constexpr (!std::is_same_v<T, int64_t>) {
      return false;
    }
    if (!plans_.update.active() ||
        v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return false;
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpMinMaxI64Batch batch{};
    batch.rows = v3::makeRowWindow(rows);
    v3::fillI64Column(decoded, args[0], batch.values);
    v3::fillNullMask(decoded, args[0], rows, batch.nulls);
    v3::fillI64ValueState(
        groups,
        nullptr,
        false,
        this->offset_,
        this->nullByte_,
        this->nullMask_,
        &this->numNulls_,
        batch.state);
    return handleKernelStatus(
        plans_.update.entry(
            plans_.update.plan,
            &batch,
            plans_.options.metricsPtr()),
        kind == OMNI_SUBOP_MIN_MAX_MIN ? "int64 MIN raw grouped"
                                        : "int64 MAX raw grouped");
  }

  bool tryMergeGrouped(
      OmniSubOpMinMaxKind kind,
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if constexpr (!std::is_same_v<T, int64_t>) {
      return false;
    }
    if (!plans_.merge.active() ||
        v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return false;
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpMinMaxI64MergeBatch batch{};
    batch.rows = v3::makeRowWindow(rows);
    v3::fillI64PartialColumn(decoded, args[0], batch.partials);
    v3::fillNullMask(decoded, args[0], rows, batch.nulls);
    v3::fillI64ValueState(
        groups,
        nullptr,
        false,
        this->offset_,
        this->nullByte_,
        this->nullMask_,
        &this->numNulls_,
        batch.state);
    return handleKernelStatus(
        plans_.merge.entry(
            plans_.merge.plan,
            &batch,
            plans_.options.metricsPtr()),
        kind == OMNI_SUBOP_MIN_MAX_MIN ? "int64 MIN merge grouped"
                                        : "int64 MAX merge grouped");
  }

  bool tryRawSingle(
      OmniSubOpMinMaxKind kind,
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if constexpr (!std::is_same_v<T, int64_t>) {
      return false;
    }
    if (!plans_.update.active() ||
        v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return false;
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpMinMaxI64Batch batch{};
    batch.rows = v3::makeRowWindow(rows);
    v3::fillI64Column(decoded, args[0], batch.values);
    v3::fillNullMask(decoded, args[0], rows, batch.nulls);
    v3::fillI64ValueState(
        nullptr,
        group,
        true,
        this->offset_,
        this->nullByte_,
        this->nullMask_,
        &this->numNulls_,
        batch.state);
    return handleKernelStatus(
        plans_.update.entry(
            plans_.update.plan,
            &batch,
            plans_.options.metricsPtr()),
        kind == OMNI_SUBOP_MIN_MAX_MIN ? "int64 MIN raw single"
                                        : "int64 MAX raw single");
  }

  bool tryMergeSingle(
      OmniSubOpMinMaxKind kind,
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if constexpr (!std::is_same_v<T, int64_t>) {
      return false;
    }
    if (!plans_.merge.active() ||
        v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return false;
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpMinMaxI64MergeBatch batch{};
    batch.rows = v3::makeRowWindow(rows);
    v3::fillI64PartialColumn(decoded, args[0], batch.partials);
    v3::fillNullMask(decoded, args[0], rows, batch.nulls);
    v3::fillI64ValueState(
        nullptr,
        group,
        true,
        this->offset_,
        this->nullByte_,
        this->nullMask_,
        &this->numNulls_,
        batch.state);
    return handleKernelStatus(
        plans_.merge.entry(
            plans_.merge.plan,
            &batch,
            plans_.options.metricsPtr()),
        kind == OMNI_SUBOP_MIN_MAX_MIN ? "int64 MIN merge single"
                                        : "int64 MAX merge single");
  }
  bool handleKernelStatus(int32_t status, const char* operation) const {
    const bool handled = v3::handleUpdateStatus(status, operation);
    if (handled) {
      v3::logExecutionOnce("min_max_i64", operation, plans_.options.metricsPtr());
    }
    return handled;
  }

  exec::AggregateV3MinMaxI64Plans plans_;
#endif

 private:
  const TimestampPrecision timestampPrecision_;
};

template <typename T>
class SimpleNumericMaxAggregate : public SimpleNumericMinMaxAggregate<T> {
  using BaseAggregate = SimpleNumericAggregate<T, T, T>;

 public:
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  explicit SimpleNumericMaxAggregate(
      TypePtr resultType,
      TimestampPrecision precision = TimestampPrecision::kMilliseconds,
      exec::AggregateV3MinMaxI64Plans plans = {})
      : SimpleNumericMinMaxAggregate<T>(
            resultType, precision, std::move(plans)) {}
#else
  explicit SimpleNumericMaxAggregate(
      TypePtr resultType,
      TimestampPrecision precision = TimestampPrecision::kMilliseconds)
      : SimpleNumericMinMaxAggregate<T>(resultType, precision) {}
#endif

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryRawGrouped(
            OMNI_SUBOP_MIN_MAX_MAX, groups, rows, args, mayPushdown)) {
      return;
    }
#endif
    if constexpr (BaseAggregate::template kMayPushdown<T>) {
      if (!args[0]->type()->isDecimal()) {
        if (mayPushdown && args[0]->isLazy()) {
          BaseAggregate::template pushdown<
              velox::aggregate::MinMaxHook<T, false>>(groups, rows, args[0]);
          return;
        }
      } else {
        mayPushdown = false;
      }
    } else {
      mayPushdown = false;
    }
    BaseAggregate::template updateGroups<true, T>(
        groups, rows, args[0], updateGroup, mayPushdown);
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryMergeGrouped(
            OMNI_SUBOP_MIN_MAX_MAX, groups, rows, args, mayPushdown)) {
      return;
    }
#endif
    addRawInput(groups, rows, args, mayPushdown);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryRawSingle(OMNI_SUBOP_MIN_MAX_MAX, group, rows, args, mayPushdown)) {
      return;
    }
#endif
    BaseAggregate::updateOneGroup(
        group,
        rows,
        args[0],
        updateGroup,
        [](T& result, T value, int /* unused */) { result = value; },
        mayPushdown,
        kInitialValue_);
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryMergeSingle(OMNI_SUBOP_MIN_MAX_MAX, group, rows, args, mayPushdown)) {
      return;
    }
#endif
    addSingleGroupRawInput(group, rows, args, mayPushdown);
  }

 protected:
  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    exec::Aggregate::setAllNulls(groups, indices);
    for (auto i : indices) {
      *exec::Aggregate::value<T>(groups[i]) = kInitialValue_;
    }
  }

  static inline void updateGroup(T& result, T value) {
    if constexpr (std::is_floating_point_v<T>) {
      if (util::floating_point::NaNAwareLessThan<T>{}(result, value)) {
        result = value;
      }
    } else {
      if (result < value) {
        result = value;
      }
    }
  }

 private:
  static const T kInitialValue_;
};

template <typename T>
const T SimpleNumericMaxAggregate<T>::kInitialValue_ = MinMaxTrait<T>::lowest();

// Negative INF is the smallest value of floating point type.
template <>
const float SimpleNumericMaxAggregate<float>::kInitialValue_ =
    -1 * MinMaxTrait<float>::infinity();

template <>
const double SimpleNumericMaxAggregate<double>::kInitialValue_ =
    -1 * MinMaxTrait<double>::infinity();

template <typename T>
class SimpleNumericMinAggregate : public SimpleNumericMinMaxAggregate<T> {
  using BaseAggregate = SimpleNumericAggregate<T, T, T>;

 public:
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  explicit SimpleNumericMinAggregate(
      TypePtr resultType,
      TimestampPrecision precision = TimestampPrecision::kMilliseconds,
      exec::AggregateV3MinMaxI64Plans plans = {})
      : SimpleNumericMinMaxAggregate<T>(
            resultType, precision, std::move(plans)) {}
#else
  explicit SimpleNumericMinAggregate(
      TypePtr resultType,
      TimestampPrecision precision = TimestampPrecision::kMilliseconds)
      : SimpleNumericMinMaxAggregate<T>(resultType, precision) {}
#endif

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryRawGrouped(
            OMNI_SUBOP_MIN_MAX_MIN, groups, rows, args, mayPushdown)) {
      return;
    }
#endif
    if constexpr (BaseAggregate::template kMayPushdown<T>) {
      if (!args[0]->type()->isDecimal()) {
        if (mayPushdown && args[0]->isLazy()) {
          BaseAggregate::template pushdown<
              velox::aggregate::MinMaxHook<T, true>>(groups, rows, args[0]);
          return;
        }
      } else {
        mayPushdown = false;
      }
    } else {
      mayPushdown = false;
    }
    BaseAggregate::template updateGroups<true, T>(
        groups, rows, args[0], updateGroup, mayPushdown);
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryMergeGrouped(
            OMNI_SUBOP_MIN_MAX_MIN, groups, rows, args, mayPushdown)) {
      return;
    }
#endif
    addRawInput(groups, rows, args, mayPushdown);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryRawSingle(OMNI_SUBOP_MIN_MAX_MIN, group, rows, args, mayPushdown)) {
      return;
    }
#endif
    BaseAggregate::updateOneGroup(
        group,
        rows,
        args[0],
        updateGroup,
        [](T& result, T value, int /* unused */) { result = value; },
        mayPushdown,
        kInitialValue_);
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (this->tryMergeSingle(OMNI_SUBOP_MIN_MAX_MIN, group, rows, args, mayPushdown)) {
      return;
    }
#endif
    addSingleGroupRawInput(group, rows, args, mayPushdown);
  }

 protected:
  static inline void updateGroup(T& result, T value) {
    if constexpr (std::is_floating_point_v<T>) {
      if (util::floating_point::NaNAwareGreaterThan<T>{}(result, value)) {
        result = value;
      }
    } else {
      if (result > value) {
        result = value;
      }
    }
  }

  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    exec::Aggregate::setAllNulls(groups, indices);
    for (auto i : indices) {
      *exec::Aggregate::value<T>(groups[i]) = kInitialValue_;
    }
  }

 private:
  static const T kInitialValue_;
};

template <typename T>
const T SimpleNumericMinAggregate<T>::kInitialValue_ = MinMaxTrait<T>::max();

// In velox, NaN is considered larger than infinity for floating point types.
template <>
const float SimpleNumericMinAggregate<float>::kInitialValue_ =
    MinMaxTrait<float>::quiet_NaN();

template <>
const double SimpleNumericMinAggregate<double>::kInitialValue_ =
    MinMaxTrait<double>::quiet_NaN();

class MinMaxAggregateBase : public exec::Aggregate {
 public:
  explicit MinMaxAggregateBase(
      const TypePtr& resultType,
      bool throwOnNestedNulls)
      : exec::Aggregate(resultType), throwOnNestedNulls_(throwOnNestedNulls) {}

  int32_t accumulatorFixedWidthSize() const override {
    return sizeof(SingleValueAccumulator);
  }

  bool supportsToIntermediate() const override {
    return true;
  }

  void toIntermediate(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      VectorPtr& result) const override {
    const auto& input = args[0];

    if (throwOnNestedNulls_) {
      DecodedVector decoded(*input, rows, true);
      auto indices = decoded.indices();
      rows.applyToSelected([&](vector_size_t i) {
        velox::functions::checkNestedNulls(
            decoded, indices, i, throwOnNestedNulls_);
      });
    }

    if (rows.isAllSelected()) {
      result = input;
      return;
    }

    auto* pool = allocator_->pool();

    // Set result to NULL for rows that are masked out.
    BufferPtr nulls = allocateNulls(rows.size(), pool, bits::kNull);
    rows.clearNulls(nulls);

    BufferPtr indices = allocateIndices(rows.size(), pool);
    auto* rawIndices = indices->asMutable<vector_size_t>();
    std::iota(rawIndices, rawIndices + rows.size(), 0);

    result = BaseVector::wrapInDictionary(nulls, indices, rows.size(), input);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    VELOX_CHECK(result);
    (*result)->resize(numGroups);

    uint64_t* rawNulls = nullptr;
    if ((*result)->mayHaveNulls()) {
      BufferPtr& nulls = (*result)->mutableNulls((*result)->size());
      rawNulls = nulls->asMutable<uint64_t>();
    }

    for (auto i = 0; i < numGroups; ++i) {
      char* group = groups[i];
      auto accumulator = value<SingleValueAccumulator>(group);
      if (!accumulator->hasValue()) {
        (*result)->setNull(i, true);
      } else {
        if (rawNulls) {
          bits::clearBit(rawNulls, i);
        }
        accumulator->read(*result, i);
      }
    }
  }

  void extractAccumulators(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    // partial and final aggregations are the same
    extractValues(groups, numGroups, result);
  }

 protected:
  template <
      typename TCompareTest,
      CompareFlags::NullHandlingMode nullHandlingMode>
  void doUpdate(
      char** groups,
      const SelectivityVector& rows,
      const VectorPtr& arg,
      TCompareTest compareTest) {
    DecodedVector decoded(*arg, rows, true);
    auto indices = decoded.indices();
    auto baseVector = decoded.base();

    if (decoded.isConstantMapping() && decoded.isNullAt(0)) {
      // nothing to do; all values are nulls
      return;
    }

    rows.applyToSelected([&](vector_size_t i) {
      if (velox::functions::checkNestedNulls(
              decoded, indices, i, throwOnNestedNulls_)) {
        return;
      }

      auto accumulator = value<SingleValueAccumulator>(groups[i]);
      if (!accumulator->hasValue() ||
          compareTest(compare(accumulator, decoded, i, nullHandlingMode))) {
        accumulator->write(baseVector, indices[i], allocator_);
      }
    });
  }

  template <
      typename TCompareTest,
      CompareFlags::NullHandlingMode nullHandlingMode>
  void doUpdateSingleGroup(
      char* group,
      const SelectivityVector& rows,
      const VectorPtr& arg,
      TCompareTest compareTest) {
    DecodedVector decoded(*arg, rows, true);
    auto indices = decoded.indices();
    auto baseVector = decoded.base();

    if (decoded.isConstantMapping()) {
      if (velox::functions::checkNestedNulls(
              decoded, indices, 0, throwOnNestedNulls_)) {
        return;
      }

      auto accumulator = value<SingleValueAccumulator>(group);
      if (!accumulator->hasValue() ||
          compareTest(compare(accumulator, decoded, 0, nullHandlingMode))) {
        accumulator->write(baseVector, indices[0], allocator_);
      }
      return;
    }

    auto accumulator = value<SingleValueAccumulator>(group);
    rows.applyToSelected([&](vector_size_t i) {
      if (velox::functions::checkNestedNulls(
              decoded, indices, i, throwOnNestedNulls_)) {
        return;
      }
      if (!accumulator->hasValue() ||
          compareTest(compare(accumulator, decoded, i, nullHandlingMode))) {
        accumulator->write(baseVector, indices[i], allocator_);
      }
    });
  }

  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    exec::Aggregate::setAllNulls(groups, indices);
    for (auto i : indices) {
      new (groups[i] + offset_) SingleValueAccumulator();
    }
  }

  void destroyInternal(folly::Range<char**> groups) override {
    for (auto group : groups) {
      if (isInitialized(group)) {
        value<SingleValueAccumulator>(group)->destroy(allocator_);
      }
    }
  }

 private:
  const bool throwOnNestedNulls_;
};

template <CompareFlags::NullHandlingMode nullHandlingMode>
class MaxAggregate : public MinMaxAggregateBase {
 public:
  explicit MaxAggregate(const TypePtr& resultType, bool throwOnNestedNulls)
      : MinMaxAggregateBase(resultType, throwOnNestedNulls) {}

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    doUpdate<std::function<bool(int32_t)>, nullHandlingMode>(
        groups, rows, args[0], [](int32_t compareResult) {
          return compareResult < 0;
        });
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    addRawInput(groups, rows, args, mayPushdown);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    doUpdateSingleGroup<std::function<bool(int32_t)>, nullHandlingMode>(
        group, rows, args[0], [](int32_t compareResult) {
          return compareResult < 0;
        });
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    addSingleGroupRawInput(group, rows, args, mayPushdown);
  }
};

template <CompareFlags::NullHandlingMode nullHandlingMode>
class MinAggregate : public MinMaxAggregateBase {
 public:
  explicit MinAggregate(const TypePtr& resultType, bool throwOnNestedNulls)
      : MinMaxAggregateBase(resultType, throwOnNestedNulls) {}

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    doUpdate<std::function<bool(int32_t)>, nullHandlingMode>(
        groups, rows, args[0], [](int32_t compareResult) {
          return compareResult > 0;
        });
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    addRawInput(groups, rows, args, mayPushdown);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    doUpdateSingleGroup<std::function<bool(int32_t)>, nullHandlingMode>(
        group, rows, args[0], [](int32_t compareResult) {
          return compareResult > 0;
        });
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    addSingleGroupRawInput(group, rows, args, mayPushdown);
  }
};

template <
    template <typename T>
    class TSimpleNumericAggregate,
    template <CompareFlags::NullHandlingMode nullHandlingMode>
    typename TAggregate>
exec::AggregateFunctionFactory getMinMaxFunctionFactoryInternal(
    const std::string& name,
    CompareFlags::NullHandlingMode nullHandlingMode,
    TimestampPrecision precision,
    bool isMax) {
  auto factory = [name, nullHandlingMode, precision, isMax](
                     core::AggregationNode::Step step,
                     std::vector<TypePtr> argTypes,
                     const TypePtr& resultType,
                     const core::QueryConfig& config)
      -> std::unique_ptr<exec::Aggregate> {
    auto inputType = argTypes[0];
    if (inputType->providesCustomComparison()) {
      return std::make_unique<
          TAggregate<CompareFlags::NullHandlingMode::kNullAsIndeterminate>>(
          inputType, false);
    }

    switch (inputType->kind()) {
      case TypeKind::BOOLEAN:
        return std::make_unique<TSimpleNumericAggregate<bool>>(resultType);
      case TypeKind::TINYINT:
        return std::make_unique<TSimpleNumericAggregate<int8_t>>(resultType);
      case TypeKind::SMALLINT:
        return std::make_unique<TSimpleNumericAggregate<int16_t>>(resultType);
      case TypeKind::INTEGER:
        return std::make_unique<TSimpleNumericAggregate<int32_t>>(resultType);
      case TypeKind::BIGINT: {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
        auto plans = exec::createMinMaxI64Plans(
            step,
            isMax ? OMNI_SUBOP_MIN_MAX_MAX : OMNI_SUBOP_MIN_MAX_MIN,
            config);
        return std::make_unique<TSimpleNumericAggregate<int64_t>>(
            resultType, precision, std::move(plans));
#else
        (void)step;
        (void)config;
        return std::make_unique<TSimpleNumericAggregate<int64_t>>(resultType);
#endif
      }
      case TypeKind::REAL:
        return std::make_unique<TSimpleNumericAggregate<float>>(resultType);
      case TypeKind::DOUBLE:
        return std::make_unique<TSimpleNumericAggregate<double>>(resultType);
      case TypeKind::TIMESTAMP:
        return std::make_unique<TSimpleNumericAggregate<Timestamp>>(
            resultType, precision);
      case TypeKind::HUGEINT:
        return std::make_unique<TSimpleNumericAggregate<int128_t>>(resultType);
      case TypeKind::VARBINARY:
        [[fallthrough]];
      case TypeKind::VARCHAR:
        return std::make_unique<
            TAggregate<CompareFlags::NullHandlingMode::kNullAsIndeterminate>>(
            inputType, false);
      case TypeKind::ARRAY:
        [[fallthrough]];
      case TypeKind::ROW:
        if (nullHandlingMode == CompareFlags::NullHandlingMode::kNullAsValue) {
          return std::make_unique<
              TAggregate<CompareFlags::NullHandlingMode::kNullAsValue>>(
              inputType, false);
        } else {
          return std::make_unique<
              TAggregate<CompareFlags::NullHandlingMode::kNullAsIndeterminate>>(
              inputType, true);
        }
      case TypeKind::UNKNOWN:
        return std::make_unique<TSimpleNumericAggregate<UnknownValue>>(
            resultType);
      default:
        VELOX_UNREACHABLE(
            "Unknown input type for {} aggregation {}",
            name,
            inputType->kindName());
    }
  };
  return factory;
}

} // namespace

exec::AggregateFunctionFactory getMinFunctionFactory(
    const std::string& name,
    CompareFlags::NullHandlingMode nullHandlingMode,
    TimestampPrecision precision) {
  return getMinMaxFunctionFactoryInternal<
      SimpleNumericMinAggregate,
      MinAggregate>(name, nullHandlingMode, precision, false);
}

exec::AggregateFunctionFactory getMaxFunctionFactory(
    const std::string& name,
    CompareFlags::NullHandlingMode nullHandlingMode,
    TimestampPrecision precision) {
  return getMinMaxFunctionFactoryInternal<
      SimpleNumericMaxAggregate,
      MaxAggregate>(name, nullHandlingMode, precision, true);
}
} // namespace facebook::velox::functions::aggregate
