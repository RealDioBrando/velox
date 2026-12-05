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

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>
#include "velox/buffer/Buffer.h"
#include "velox/expression/VectorReaders.h"
#include "velox/expression/VectorWriters.h"
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
#include "velox/exec/OmniSubOpAggregateV3.h"
#include "velox/functions/lib/aggregates/OmniSubOpAggregateV3Helpers.h"
#endif
#include "velox/exec/SimpleAggregateAdapter.h"
#include "velox/type/DecimalUtil.h"

namespace facebook::velox::functions::aggregate::sparksql {

/// @tparam TInputType The raw input data type.
/// @tparam TSumType The type of sum in the output of partial aggregation or the
/// final output type of final aggregation.
/// @tparam ResultPrecision The precision of the result type, used for checking
/// overflow.
template <typename TInputType, typename TSumType, uint8_t ResultPrecision>
class DecimalSumAggregate {
 public:
  using InputType = Row<TInputType>;

  using IntermediateType =
      Row</*sum*/ TSumType,
          /*isEmpty*/ bool>;

  using OutputType = TSumType;

  /// Spark's decimal sum doesn't have the concept of a null group, each group
  /// is initialized with an initial value, where sum = 0 and isEmpty = true.
  /// The final agg may fallback to being executed in Spark, so the meaning of
  /// the intermediate data should be consistent with Spark. Therefore, we need
  /// to use the parameter nonNullGroup in writeIntermediateResult to output a
  /// null group as sum = 0, isEmpty = true. nonNullGroup is only available when
  /// default-null behavior is disabled.
  static constexpr bool default_null_behavior_ = false;

  static bool toIntermediate(
      exec::out_type<Row<TSumType, bool>>& out,
      exec::optional_arg_type<TInputType> in) {
    if (in.has_value()) {
      out.copy_from(std::make_tuple(static_cast<TSumType>(in.value()), false));
    } else {
      out.copy_from(std::make_tuple(static_cast<TSumType>(0), true));
    }
    return true;
  }

  /// This struct stores the sum of input values, overflow during accumulation,
  /// and a bool value isEmpty used to indicate whether all inputs are null. The
  /// initial value of sum is 0. We need to keep sum unchanged if the input is
  /// null, as sum function ignores null input. If the isEmpty is true, then it
  /// means there were no values to begin with or all the values were null, so
  /// the result will be null. If the isEmpty is false, then if sum is nullopt
  /// that means an overflow has happened, it returns null.
  struct AccumulatorType {
    static constexpr uint8_t kEmptyFlag = 1u;
    static constexpr uint8_t kInvalidFlag = 2u;

    alignas(16) int128_t sum{0};
    int64_t overflow{0};
    uint8_t flags{kEmptyFlag};
    uint8_t reserved[7]{};

    static constexpr bool is_aligned_ = true;

    AccumulatorType() = delete;

    explicit AccumulatorType(HashStringAllocator* /*allocator*/) {}

    bool isEmpty() const {
      return (flags & kEmptyFlag) != 0;
    }

    bool isInvalid() const {
      return (flags & kInvalidFlag) != 0;
    }

    std::optional<int128_t> computeFinalResult() const {
      if (isInvalid()) {
        return std::nullopt;
      }
      auto const adjustedSum = DecimalUtil::adjustSumForOverflow(sum, overflow);
      if (adjustedSum.has_value() &&
          DecimalUtil::valueInPrecisionRange(adjustedSum, ResultPrecision)) {
        return adjustedSum;
      }
      return std::nullopt;
    }

    bool addInput(
        HashStringAllocator* /*allocator*/,
        exec::optional_arg_type<TInputType> data) {
      if (!data.has_value()) {
        return false;
      }
      if (isInvalid()) {
        return true;
      }
      if (isEmpty()) {
        sum = static_cast<int128_t>(data.value());
        flags = static_cast<uint8_t>(flags & ~kEmptyFlag);
        return true;
      }
      int128_t result;
      overflow += DecimalUtil::addWithOverflow(result, data.value(), sum);
      sum = result;
      return true;
    }

    bool combine(
        HashStringAllocator* /*allocator*/,
        exec::optional_arg_type<Row<TSumType, bool>> other) {
      if (!other.has_value()) {
        return false;
      }
      auto const otherSum = other.value().template at<0>();
      auto const otherIsEmpty = other.value().template at<1>();
      VELOX_CHECK(otherIsEmpty.has_value());
      if (isEmpty() && otherIsEmpty.value()) {
        return false;
      }
      if (otherIsEmpty.value()) {
        return true;
      }

      const bool currentInvalid = !isEmpty() && isInvalid();
      const bool otherInvalid = !otherIsEmpty.value() && !otherSum.has_value();
      if (currentInvalid || otherInvalid) {
        flags = static_cast<uint8_t>((flags & ~kEmptyFlag) | kInvalidFlag);
        return true;
      }

      int128_t result;
      overflow +=
          DecimalUtil::addWithOverflow(result, otherSum.value(), sum);
      sum = result;
      flags = static_cast<uint8_t>(flags & ~kEmptyFlag);
      return true;
    }

    bool writeIntermediateResult(
        bool nonNullGroup,
        exec::out_type<IntermediateType>& out) {
      if (!nonNullGroup || isEmpty()) {
        out = std::make_tuple(static_cast<TSumType>(0), true);
        return true;
      }
      auto finalResult = computeFinalResult();
      if (finalResult.has_value()) {
        out = std::make_tuple(
            static_cast<TSumType>(finalResult.value()), false);
      } else {
        out.template set_null_at<0>();
        out.template get_writer_at<1>() = false;
      }
      return true;
    }

    bool writeFinalResult(bool nonNullGroup, exec::out_type<OutputType>& out) {
      if (!nonNullGroup || isEmpty() || isInvalid()) {
        return false;
      }
      auto finalResult = computeFinalResult();
      if (finalResult.has_value()) {
        out = static_cast<TSumType>(finalResult.value());
        return true;
      }
      return false;
    }
  };

  static_assert(std::is_standard_layout_v<AccumulatorType>);
  static_assert(sizeof(AccumulatorType) == 32);
  static_assert(alignof(AccumulatorType) == 16);
  static_assert(offsetof(AccumulatorType, sum) == 0);
  static_assert(offsetof(AccumulatorType, overflow) == 16);
  static_assert(offsetof(AccumulatorType, flags) == 24);
};

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
template <typename TInputType, typename TSumType, uint8_t ResultPrecision>
class OmniSparkDecimalSumAggregate
    : public exec::SimpleAggregateAdapter<
          DecimalSumAggregate<TInputType, TSumType, ResultPrecision>> {
  using Func = DecimalSumAggregate<TInputType, TSumType, ResultPrecision>;
  using Base = exec::SimpleAggregateAdapter<Func>;
  using AccumulatorType = typename Func::AccumulatorType;
  using IntermediateType = typename Func::IntermediateType;

 public:
  OmniSparkDecimalSumAggregate(
      TypePtr resultType,
      exec::AggregateV3DecimalSumPlans plans)
      : Base(std::move(resultType)), plans_(std::move(plans)) {}

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    if (tryRawGrouped(groups, rows, args, mayPushdown)) {
      return;
    }
    Base::addRawInput(groups, rows, args, mayPushdown);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    if (tryRawSingle(group, rows, args, mayPushdown)) {
      return;
    }
    Base::addSingleGroupRawInput(group, rows, args, mayPushdown);
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    if (tryMergeGrouped(groups, rows, args, mayPushdown)) {
      return;
    }
    Base::addIntermediateResults(groups, rows, args, mayPushdown);
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    if (tryMergeSingle(group, rows, args, mayPushdown)) {
      return;
    }
    Base::addSingleGroupIntermediateResults(group, rows, args, mayPushdown);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    if (plans_.extract.active()) {
      const auto layout = decimalStateLayout();
      if (v3::extractDecimal<TSumType>(
              plans_.extract.entry,
              plans_.extract.plan,
              groups,
              layout,
              numGroups,
              result)) {
        return;
      }
      if (plans_.policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
        VELOX_USER_FAIL(
            "Strict-null decimal SUM extract cannot fall back to native processing");
      }
    } else if (plans_.policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
      VELOX_USER_FAIL(
          "Strict-null decimal SUM extract has no active v3 plan");
    }
    Base::extractValues(groups, numGroups, result);
  }

  void extractAccumulators(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    if (!plans_.partialExtract.active()) {
      if (plans_.policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
        VELOX_USER_FAIL(
            "Strict-null decimal SUM partial extract has no active v3 plan");
      }
      Base::extractAccumulators(groups, numGroups, result);
      return;
    }

    std::vector<OmniSubOpDecimalValueI128> sums(numGroups);
    std::vector<int64_t> overflow(numGroups, 0);
    std::vector<uint8_t> nullFlags(numGroups, 0);
    std::vector<uint8_t> emptyFlags(numGroups, 0);
    std::vector<uint8_t> invalidFlags(numGroups, 0);
    OmniSubOpDecimalSumPartialExtractBatch batch{};
    batch.num_groups = numGroups;
    batch.group_bases = groups;
    batch.state_layout = decimalStateLayout();
    batch.output.sums = sums.data();
    batch.output.overflow = overflow.data();
    batch.output.null_flags = nullFlags.data();
    batch.output.empty_flags = emptyFlags.data();
    batch.output.invalid_flags = invalidFlags.data();
    const auto status = plans_.partialExtract.entry(
        plans_.partialExtract.plan, &batch);
    if (status != OMNI_SUBOP_AGG_OK) {
      if (v3::isPreWriteFallbackStatus(status)) {
        if (plans_.policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
          VELOX_USER_FAIL(
              "Strict-null decimal SUM partial extract failed with pre-write "
              "status {}; refusing native fallback",
              status);
        }
        Base::extractAccumulators(groups, numGroups, result);
        return;
      }
      VELOX_FAIL(
          "OmniSubOperator decimal SUM partial extract failed with status {} ({})",
          status,
          v3::aggregateStatusName(status));
    }
    v3::logExecutionOnce("decimal_sum", "partial_extract", nullptr);

    auto* vector = (*result)->as<RowVector>();
    VELOX_CHECK_NOT_NULL(vector);
    vector->resize(numGroups);
    exec::VectorWriter<IntermediateType> writer;
    writer.init(*vector);
    for (int32_t i = 0; i < numGroups; ++i) {
      writer.setOffset(i);
      auto& out = writer.current();
      if (emptyFlags[i] != 0) {
        out = std::make_tuple(static_cast<TSumType>(0), true);
      } else if (invalidFlags[i] != 0 || nullFlags[i] != 0) {
        out.template set_null_at<0>();
        out.template get_writer_at<1>() = false;
      } else {
        // The partial-extract ABI returns the raw lower-127-bit sum and the
        // accumulator's overflow delta. Publish the adjusted value only when
        // that delta is recoverable and the result fits both the declared
        // precision and the template's output type.
        const auto rawSum = HugeInt::build(sums[i].high, sums[i].low);
        const auto adjusted = DecimalUtil::adjustSumForOverflow(
            rawSum, overflow[i]);
        bool valid = adjusted.has_value() &&
            DecimalUtil::valueInPrecisionRange(*adjusted, ResultPrecision);
        if constexpr (std::is_same_v<TSumType, int64_t>) {
          valid = valid && *adjusted >= std::numeric_limits<int64_t>::min() &&
              *adjusted <= std::numeric_limits<int64_t>::max();
        }
        if (!valid) {
          out.template set_null_at<0>();
          out.template get_writer_at<1>() = false;
        } else {
          out = std::make_tuple(static_cast<TSumType>(*adjusted), false);
        }
      }
      writer.commit(true);
    }
    writer.finish();
  }

 private:
  OmniSubOpDecimalStateLayout decimalStateLayout() const {
    return v3::makeDecimalStateLayout(
        this->offset_ + static_cast<int32_t>(offsetof(AccumulatorType, sum)),
        this->offset_ + static_cast<int32_t>(offsetof(AccumulatorType, overflow)),
        this->offset_ + static_cast<int32_t>(offsetof(AccumulatorType, flags)));
  }

  void syncNullBits(char** groups, const SelectivityVector& rows) {
    rows.applyToSelected([&](vector_size_t row) {
      char* group = groups[row];
      auto* accumulator = this->template value<AccumulatorType>(group);
      if (accumulator->isEmpty()) {
        if (!this->isNull(group)) {
          this->setNull(group);
        }
      } else if (this->isNull(group)) {
        this->clearNull(group);
      }
    });
  }

  void syncNullBit(char* group) {
    auto* accumulator = this->template value<AccumulatorType>(group);
    if (accumulator->isEmpty()) {
      if (!this->isNull(group)) {
        this->setNull(group);
      }
    } else if (this->isNull(group)) {
      this->clearNull(group);
    }
  }

  bool handleKernelStatus(int32_t status, const char* operation) const {
    const bool handled = v3::handleUpdateStatus(status, operation);
    if (handled) {
      v3::logExecutionOnce("decimal_sum", operation, plans_.options.metricsPtr());
    }
    if (!handled &&
        plans_.policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
      VELOX_USER_FAIL(
          "Strict-null decimal SUM {} could not execute in v3 with status {}; "
          "refusing to fall back to a different overflow policy",
          operation,
          status);
    }
    return handled;
  }

  bool fallbackOrFail(const char* operation) const {
    if (plans_.policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
      VELOX_USER_FAIL(
          "Strict-null decimal SUM {} cannot fall back to native processing",
          operation);
    }
    return false;
  }
  int32_t rescaleFromScale() const {
    return plans_.scaleDelta > 0 ? 0 : -plans_.scaleDelta;
  }

  int32_t rescaleToScale() const {
    return plans_.scaleDelta > 0 ? plans_.scaleDelta : 0;
  }

  bool tryRawGrouped(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("raw grouped lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    if constexpr (std::is_same_v<TInputType, int64_t>) {
      if (plans_.scaleDelta == 0 && plans_.updateI64.active()) {
        OmniSubOpDecimalSumI64Batch batch{};
        batch.rows = v3::makeRowWindow(rows);
        if (!v3::fillDecimalI64Column(decoded, args[0], batch.values, static_cast<int32_t>(rows.end()))) {
          return fallbackOrFail("raw grouped i64 value materialization");
        }
        v3::fillNullMask(decoded, args[0], rows, batch.nulls);
        batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
        batch.group_bases = groups;
        batch.state_layout = decimalStateLayout();
        if (handleKernelStatus(
                plans_.updateI64.entry(
                    plans_.updateI64.plan,
                    &batch,
                    plans_.options.metricsPtr()),
                "decimal SUM raw grouped i64 with i128 state")) {
          syncNullBits(groups, rows);
          return true;
        }
        return false;
      }
      if (plans_.scaleDelta != 0 && plans_.updateI128.active()) {
        OmniSubOpDecimalSumI128Batch batch{};
        batch.rows = v3::makeRowWindow(rows);
        if (!v3::fillRescaledDecimalI128Column<int64_t>(
                decoded,
                args[0],
                rescaleFromScale(),
                rescaleToScale(),
                decimalScratch_,
                batch.values)) {
          return fallbackOrFail("raw grouped rescaled i64 materialization");
        }
        v3::fillNullMask(decoded, args[0], rows, batch.nulls);
        batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
        batch.group_bases = groups;
        batch.state_layout = decimalStateLayout();
        if (handleKernelStatus(
                plans_.updateI128.entry(
                    plans_.updateI128.plan,
                    &batch,
                    plans_.options.metricsPtr()),
                "decimal SUM raw grouped rescaled i64")) {
          syncNullBits(groups, rows);
          return true;
        }
      }
      return fallbackOrFail("raw grouped unsupported input plan");
    } else {
      if (!plans_.updateI128.active()) {
        return fallbackOrFail("raw grouped i128 plan");
      }
      OmniSubOpDecimalSumI128Batch batch{};
      batch.rows = v3::makeRowWindow(rows);
      const bool filled = plans_.scaleDelta == 0
          ? v3::fillDecimalI128Column(
                decoded, args[0], nativeI128Constant_, batch.values, static_cast<int32_t>(rows.end()))
          : v3::fillRescaledDecimalI128Column<int128_t>(
                decoded,
                args[0],
                rescaleFromScale(),
                rescaleToScale(),
                decimalScratch_,
                batch.values);
      if (!filled) {
        return fallbackOrFail("raw grouped i128 value materialization");
      }
      v3::fillNullMask(decoded, args[0], rows, batch.nulls);
      batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
      batch.group_bases = groups;
      batch.state_layout = decimalStateLayout();
      if (handleKernelStatus(
              plans_.updateI128.entry(
                  plans_.updateI128.plan,
                  &batch,
                  plans_.options.metricsPtr()),
              "decimal SUM raw grouped i128")) {
        syncNullBits(groups, rows);
        return true;
      }
      return false;
    }
  }

  bool tryRawSingle(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("raw single lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    if constexpr (std::is_same_v<TInputType, int64_t>) {
      if (plans_.scaleDelta == 0 && plans_.updateI64.active()) {
        OmniSubOpDecimalSumI64Batch batch{};
        batch.rows = v3::makeRowWindow(rows);
        if (!v3::fillDecimalI64Column(decoded, args[0], batch.values, static_cast<int32_t>(rows.end()))) {
          return fallbackOrFail("raw single i64 value materialization");
        }
        v3::fillNullMask(decoded, args[0], rows, batch.nulls);
        batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
        batch.single_base = group;
        batch.state_layout = decimalStateLayout();
        if (handleKernelStatus(
                plans_.updateI64.entry(
                    plans_.updateI64.plan,
                    &batch,
                    plans_.options.metricsPtr()),
                "decimal SUM raw single i64 with i128 state")) {
          syncNullBit(group);
          return true;
        }
        return false;
      }
      if (plans_.scaleDelta != 0 && plans_.updateI128.active()) {
        OmniSubOpDecimalSumI128Batch batch{};
        batch.rows = v3::makeRowWindow(rows);
        if (!v3::fillRescaledDecimalI128Column<int64_t>(
                decoded,
                args[0],
                rescaleFromScale(),
                rescaleToScale(),
                decimalScratch_,
                batch.values)) {
          return fallbackOrFail("raw single rescaled i64 materialization");
        }
        v3::fillNullMask(decoded, args[0], rows, batch.nulls);
        batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
        batch.single_base = group;
        batch.state_layout = decimalStateLayout();
        if (handleKernelStatus(
                plans_.updateI128.entry(
                    plans_.updateI128.plan,
                    &batch,
                    plans_.options.metricsPtr()),
                "decimal SUM raw single rescaled i64")) {
          syncNullBit(group);
          return true;
        }
      }
      return fallbackOrFail("raw single unsupported input plan");
    } else {
      if (!plans_.updateI128.active()) {
        return fallbackOrFail("raw single i128 plan");
      }
      OmniSubOpDecimalSumI128Batch batch{};
      batch.rows = v3::makeRowWindow(rows);
      const bool filled = plans_.scaleDelta == 0
          ? v3::fillDecimalI128Column(
                decoded, args[0], nativeI128Constant_, batch.values, static_cast<int32_t>(rows.end()))
          : v3::fillRescaledDecimalI128Column<int128_t>(
                decoded,
                args[0],
                rescaleFromScale(),
                rescaleToScale(),
                decimalScratch_,
                batch.values);
      if (!filled) {
        return fallbackOrFail("raw single i128 value materialization");
      }
      v3::fillNullMask(decoded, args[0], rows, batch.nulls);
      batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
      batch.single_base = group;
      batch.state_layout = decimalStateLayout();
      if (handleKernelStatus(
              plans_.updateI128.entry(
                  plans_.updateI128.plan,
                  &batch,
                  plans_.options.metricsPtr()),
              "decimal SUM raw single i128")) {
        syncNullBit(group);
        return true;
      }
      return false;
    }
  }


  bool fillSoAMergeInput(
      DecodedVector& decoded,
      const VectorPtr& arg,
      const SelectivityVector& rows,
      OmniSubOpDecimalSumSoAMergeBatch& batch) {
    return v3::fillDecimalSoAMergeInput<TSumType>(
        decoded, arg, rows, mergeStorage_, batch);
  }


  bool tryMergeGrouped(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (!plans_.soaMerge.active()) {
      return fallbackOrFail("SoA merge grouped inactive plan");
    }
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("SoA merge grouped lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpDecimalSumSoAMergeBatch batch{};
    if (!fillSoAMergeInput(decoded, args[0], rows, batch)) {
      return fallbackOrFail("SoA merge grouped input materialization");
    }
    batch.state_mapping = OMNI_SUBOP_STATE_GROUP_BASES;
    batch.group_bases = groups;
    batch.state_layout = decimalStateLayout();
    if (handleKernelStatus(
            plans_.soaMerge.entry(
                plans_.soaMerge.plan,
                &batch,
                plans_.options.metricsPtr()),
            "decimal SUM SoA merge grouped")) {
      syncNullBits(groups, rows);
      return true;
    }
    return false;
  }

  bool tryMergeSingle(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (!plans_.soaMerge.active()) {
      return fallbackOrFail("SoA merge single inactive plan");
    }
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("SoA merge single lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpDecimalSumSoAMergeBatch batch{};
    if (!fillSoAMergeInput(decoded, args[0], rows, batch)) {
      return fallbackOrFail("SoA merge single input materialization");
    }
    batch.state_mapping = OMNI_SUBOP_STATE_SINGLE;
    batch.single_base = group;
    batch.state_layout = decimalStateLayout();
    if (handleKernelStatus(
            plans_.soaMerge.entry(
                plans_.soaMerge.plan,
                &batch,
                plans_.options.metricsPtr()),
            "decimal SUM SoA merge single")) {
      syncNullBit(group);
      return true;
    }
    return false;
  }
  exec::AggregateV3DecimalSumPlans plans_;
  int128_t nativeI128Constant_{0};
  v3::DecimalSoAMergeConstantStorage mergeStorage_;
  std::vector<OmniSubOpDecimalValueI128> decimalScratch_;
};
#endif

} // namespace facebook::velox::functions::aggregate::sparksql