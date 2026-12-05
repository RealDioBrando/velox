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
#include "velox/functions/sparksql/aggregates/SumAggregate.h"

#include <utility>

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
#include "velox/exec/OmniSubOpAggregateV3.h"
#include "velox/functions/lib/aggregates/OmniSubOpAggregateV3Helpers.h"
#endif
#include "velox/functions/lib/aggregates/SumAggregateBase.h"
#include "velox/functions/sparksql/aggregates/DecimalSumAggregate.h"

using namespace facebook::velox::functions::aggregate;

namespace facebook::velox::functions::aggregate::sparksql {

namespace {
template <typename TInput, typename TAccumulator, typename ResultType>
using SumAggregate = SumAggregateBase<TInput, TAccumulator, ResultType, true>;

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
class Int64SumAggregate final
    : public SumAggregateBase<int64_t, int64_t, int64_t, true> {
  using Base = SumAggregateBase<int64_t, int64_t, int64_t, true>;

 public:
  Int64SumAggregate(
      TypePtr resultType,
      exec::AggregateV3SumI64Plans plans)
      : Base(std::move(resultType)), plans_(std::move(plans)) {}

  int32_t accumulatorAlignmentSize() const override {
    // The v3 kernel requires naturally aligned int64 state and rejects
    // misaligned accumulator addresses before mutation.
    return alignof(int64_t);
  }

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
    if (plans_.extract.active()) {
      if (v3::extractI64(
              plans_.extract.entry,
              plans_.extract.plan,
              state,
              numGroups,
              result,
              true)) {
        return;
      }
      if (plans_.policy == OMNI_SUBOP_SUM_CHECKED) {
        VELOX_USER_FAIL(
            "Checked int64 SUM extract cannot fall back to wrapping native SUM");
      }
    } else if (plans_.policy == OMNI_SUBOP_SUM_CHECKED) {
      VELOX_USER_FAIL("Checked int64 SUM extract has no active v3 plan");
    }
    Base::extractValues(groups, numGroups, result);
  }

  void extractAccumulators(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    extractValues(groups, numGroups, result);
  }

 private:
  bool handleKernelStatus(int32_t status, const char* operation) const {
    const bool handled = v3::handleUpdateStatus(status, operation);
    if (handled) {
      v3::logExecutionOnce("sum_i64", operation, plans_.options.metricsPtr());
    }
    if (!handled && plans_.policy == OMNI_SUBOP_SUM_CHECKED) {
      VELOX_USER_FAIL(
          "Checked int64 SUM {} could not execute in v3; refusing to fall "
          "back to wrapping native SUM",
          operation);
    }
    return handled;
  }

  bool fallbackOrFail(const char* operation) const {
    if (plans_.policy == OMNI_SUBOP_SUM_CHECKED) {
      VELOX_USER_FAIL(
          "Checked int64 SUM {} cannot fall back to wrapping native SUM",
          operation);
    }
    return false;
  }
  bool tryRawGrouped(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (!plans_.update.active()) {
      return fallbackOrFail("raw grouped plan");
    }
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("raw grouped lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpSumI64Batch batch{};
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
        "int64 SUM raw grouped");
  }

  bool tryRawSingle(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (!plans_.update.active()) {
      return fallbackOrFail("raw single plan");
    }
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("raw single lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpSumI64Batch batch{};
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
        "int64 SUM raw single");
  }

  bool tryMergeGrouped(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (!plans_.merge.active()) {
      return fallbackOrFail("merge grouped plan");
    }
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("merge grouped lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpSumI64MergeBatch batch{};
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
        "int64 SUM merge grouped");
  }

  bool tryMergeSingle(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) {
    if (!plans_.merge.active()) {
      return fallbackOrFail("merge single plan");
    }
    if (v3::preferNativeLazyPushdown(args, mayPushdown)) {
      return fallbackOrFail("merge single lazy input");
    }
    VELOX_CHECK_EQ(args.size(), 1);
    DecodedVector decoded(*args[0], rows, true);
    OmniSubOpSumI64MergeBatch batch{};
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
        "int64 SUM merge single");
  }

  exec::AggregateV3SumI64Plans plans_;
};
#endif

TypePtr getDecimalSumType(const TypePtr& resultType) {
  if (resultType->isRow()) {
    // If the resultType is ROW, then the type if sum is the type of the first
    // child of the ROW.
    return resultType->childAt(0);
  }
  return resultType;
}

void checkAccumulatorRowType(const TypePtr& type) {
  VELOX_CHECK_EQ(type->kind(), TypeKind::ROW);
  VELOX_CHECK(
      type->childAt(0)->isShortDecimal() || type->childAt(0)->isLongDecimal());
  VELOX_CHECK_EQ(type->childAt(1)->kind(), TypeKind::BOOLEAN);
}

std::unique_ptr<exec::Aggregate> constructDecimalSumAgg(
    const TypePtr& inputType,
    const TypePtr& sumType,
    const TypePtr& resultType,
    core::AggregationNode::Step step,
    const core::QueryConfig& config) {
  const auto sumPrecisionScale = getDecimalPrecisionScale(*sumType);
  const auto precision = sumPrecisionScale.first;
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  const auto inputScale = getDecimalPrecisionScale(*inputType).second;
  const auto accumulatorScale = sumPrecisionScale.second;
  auto plans = exec::createDecimalSumPlans(
      step,
      inputType->isShortDecimal(),
      precision,
      inputScale,
      accumulatorScale,
      config);
#else
  (void)step;
  (void)config;
#endif

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
#define MAKE_DECIMAL_AGG(INPUT_TYPE, SUM_TYPE, P)                       \
  std::make_unique<OmniSparkDecimalSumAggregate<INPUT_TYPE, SUM_TYPE, P>>( \
      resultType, std::move(plans))
#else
#define MAKE_DECIMAL_AGG(INPUT_TYPE, SUM_TYPE, P)                     \
  std::make_unique<exec::SimpleAggregateAdapter<                    \
      DecimalSumAggregate<INPUT_TYPE, SUM_TYPE, P>>>(resultType)
#endif

  switch (precision) {
    // The sum precision is calculated from the input precision with the formula
    // min(p + 10, 38). Therefore, the sum precision must >= 11.
#define PRECISION_CASE(P)                                               \
  case P:                                                               \
    if (inputType->isShortDecimal() && sumType->isShortDecimal()) {     \
      return MAKE_DECIMAL_AGG(int64_t, int64_t, P);                     \
    } else if (inputType->isShortDecimal() && sumType->isLongDecimal()) { \
      return MAKE_DECIMAL_AGG(int64_t, int128_t, P);                    \
    } else if (inputType->isLongDecimal() && sumType->isShortDecimal()) { \
      return MAKE_DECIMAL_AGG(int128_t, int64_t, P);                    \
    } else {                                                            \
      return MAKE_DECIMAL_AGG(int128_t, int128_t, P);                   \
    }
    PRECISION_CASE(11)
    PRECISION_CASE(12)
    PRECISION_CASE(13)
    PRECISION_CASE(14)
    PRECISION_CASE(15)
    PRECISION_CASE(16)
    PRECISION_CASE(17)
    PRECISION_CASE(18)
    PRECISION_CASE(19)
    PRECISION_CASE(20)
    PRECISION_CASE(21)
    PRECISION_CASE(22)
    PRECISION_CASE(23)
    PRECISION_CASE(24)
    PRECISION_CASE(25)
    PRECISION_CASE(26)
    PRECISION_CASE(27)
    PRECISION_CASE(28)
    PRECISION_CASE(29)
    PRECISION_CASE(30)
    PRECISION_CASE(31)
    PRECISION_CASE(32)
    PRECISION_CASE(33)
    PRECISION_CASE(34)
    PRECISION_CASE(35)
    PRECISION_CASE(36)
    PRECISION_CASE(37)
    PRECISION_CASE(38)
#undef PRECISION_CASE
#undef MAKE_DECIMAL_AGG
    default:
      VELOX_UNREACHABLE();
  }
}
} // namespace

exec::AggregateRegistrationResult registerSum(
    const std::string& name,
    bool withCompanionFunctions,
    bool overwrite) {
  std::vector<std::shared_ptr<exec::AggregateFunctionSignature>> signatures{
      exec::AggregateFunctionSignatureBuilder()
          .returnType("double")
          .intermediateType("double")
          .argumentType("real")
          .build(),
      exec::AggregateFunctionSignatureBuilder()
          .returnType("double")
          .intermediateType("double")
          .argumentType("double")
          .build(),
      exec::AggregateFunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .integerVariable("r_precision", "min(38, a_precision + 10)")
          .integerVariable("r_scale", "min(38, a_scale)")
          .argumentType("DECIMAL(a_precision, a_scale)")
          .intermediateType("ROW(DECIMAL(r_precision, r_scale), boolean)")
          .returnType("DECIMAL(r_precision, r_scale)")
          .build(),
  };

  for (const auto& inputType : {"tinyint", "smallint", "integer", "bigint"}) {
    signatures.push_back(exec::AggregateFunctionSignatureBuilder()
                             .returnType("bigint")
                             .intermediateType("bigint")
                             .argumentType(inputType)
                             .build());
  }

  return exec::registerAggregateFunction(
      name,
      std::move(signatures),
      [name](
          core::AggregationNode::Step step,
          const std::vector<TypePtr>& argTypes,
          const TypePtr& resultType,
          const core::QueryConfig& config)
          -> std::unique_ptr<exec::Aggregate> {
        VELOX_CHECK_EQ(argTypes.size(), 1, "{} takes only one argument", name);
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
        // Plan binding is control-plane only and happens once here.
#else
        (void)config;
#endif
        auto inputType = argTypes[0];
        switch (inputType->kind()) {
          case TypeKind::TINYINT:
            return std::make_unique<SumAggregate<int8_t, int64_t, int64_t>>(
                BIGINT());
          case TypeKind::SMALLINT:
            return std::make_unique<SumAggregate<int16_t, int64_t, int64_t>>(
                BIGINT());
          case TypeKind::INTEGER:
            return std::make_unique<SumAggregate<int32_t, int64_t, int64_t>>(
                BIGINT());
          case TypeKind::BIGINT: {
            if (inputType->isShortDecimal()) {
              return constructDecimalSumAgg(
                  inputType,
                  getDecimalSumType(resultType),
                  resultType,
                  step,
                  config);
            }
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
            return std::make_unique<Int64SumAggregate>(
                BIGINT(), exec::createSumI64Plans(step, config));
#else
            return std::make_unique<SumAggregate<int64_t, int64_t, int64_t>>(
                BIGINT());
#endif
          }
          case TypeKind::HUGEINT: {
            VELOX_CHECK(inputType->isLongDecimal());
            // If inputType is long decimal,
            // its output type is always long decimal.
            return constructDecimalSumAgg(
                inputType,
                getDecimalSumType(resultType),
                resultType,
                step,
                config);
          }
          case TypeKind::REAL:
            if (resultType->kind() == TypeKind::REAL) {
              return std::make_unique<SumAggregate<float, double, float>>(
                  resultType);
            }
            return std::make_unique<SumAggregate<float, double, double>>(
                DOUBLE());
          case TypeKind::DOUBLE:
            if (resultType->kind() == TypeKind::REAL) {
              return std::make_unique<SumAggregate<double, double, float>>(
                  resultType);
            }
            return std::make_unique<SumAggregate<double, double, double>>(
                DOUBLE());
          case TypeKind::ROW: {
            VELOX_DCHECK(!exec::isRawInput(step));
            checkAccumulatorRowType(inputType);
            // For the intermediate aggregation step, input intermediate sum
            // type is equal to final result sum type.
            return constructDecimalSumAgg(
                inputType->childAt(0),
                inputType->childAt(0),
                resultType,
                step,
                config);
          }
            [[fallthrough]];
          default:
            VELOX_UNREACHABLE(
                "Unknown input type for {} aggregation {}",
                name,
                inputType->kindName());
        }
      },
      withCompanionFunctions,
      overwrite);
}

} // namespace facebook::velox::functions::aggregate::sparksql
