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

#include <utility>
#include "velox/functions/sparksql/aggregates/CountAggregate.h"

#include "velox/common/base/Exceptions.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/functions/lib/aggregates/SimpleNumericAggregate.h"
#include "velox/vector/DecodedVector.h"

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
#include "velox/exec/OmniSubOpAggregateV3.h"
#include "velox/functions/lib/aggregates/OmniSubOpAggregateV3Helpers.h"
#endif

using namespace facebook::velox::functions::aggregate;

namespace facebook::velox::functions::aggregate::sparksql {
namespace {

class CountAggregate : public SimpleNumericAggregate<bool, int64_t, int64_t> {
  using BaseAggregate = SimpleNumericAggregate<bool, int64_t, int64_t>;

 public:
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  explicit CountAggregate(exec::AggregateV3CountPlans plans)
      : BaseAggregate(BIGINT()), plans_(std::move(plans)) {}
#else
  CountAggregate() : BaseAggregate(BIGINT()) {}
#endif

  int32_t accumulatorFixedWidthSize() const override {
    return sizeof(int64_t);
  }

  int32_t accumulatorAlignmentSize() const override {
    // COUNT uses the same naturally aligned v3 int64 state contract.
    return alignof(int64_t);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (plans_.extract.active()) {
      OmniSubOpI64CounterStateView state;
      v3::fillI64CounterState(
          groups, nullptr, false, this->offset_, state);
      if (v3::extractI64(
              plans_.extract.entry,
              plans_.extract.plan,
              state,
              numGroups,
              result,
              false)) {
        return;
      }
    }
#endif
    BaseAggregate::doExtractValues(
        groups, numGroups, result, [&](char* group) {
          return *value<int64_t>(group);
        });
  }

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (plans_.update.active() &&
        !v3::preferNativeLazyPushdown(args, mayPushdown)) {
      OmniSubOpCountBatch batch{};
      batch.rows = v3::makeRowWindow(rows);
      v3::fillI64CounterState(
          groups, nullptr, false, this->offset_, batch.state);
      if (args.empty()) {
        batch.nulls.layout = OMNI_SUBOP_MASK_NONE;
      } else {
        VELOX_CHECK_EQ(args.size(), 1);
        DecodedVector decoded(*args[0], rows, true);
        v3::fillNullMask(decoded, args[0], rows, batch.nulls);
      }
      if (handleKernelStatus(
              plans_.update.entry(
                  plans_.update.plan,
                  &batch,
                  plans_.options.metricsPtr()),
              "COUNT raw grouped")) {
        return;
      }
    }
#endif
    if (args.empty()) {
      rows.applyToSelected([&](vector_size_t i) { addToGroup(groups[i], 1); });
      return;
    }

    DecodedVector decoded(*args[0], rows);
    if (decoded.isConstantMapping()) {
      if (!decoded.isNullAt(0)) {
        rows.applyToSelected(
            [&](vector_size_t i) { addToGroup(groups[i], 1); });
      }
    } else if (decoded.mayHaveNulls()) {
      rows.applyToSelected([&](vector_size_t i) {
        if (!decoded.isNullAt(i)) {
          addToGroup(groups[i], 1);
        }
      });
    } else {
      rows.applyToSelected([&](vector_size_t i) { addToGroup(groups[i], 1); });
    }
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    VELOX_CHECK_EQ(args.size(), 1);
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (plans_.merge.active() &&
        !v3::preferNativeLazyPushdown(args, mayPushdown)) {
      DecodedVector decoded(*args[0], rows, true);
      OmniSubOpCountMergeBatch batch{};
      batch.rows = v3::makeRowWindow(rows);
      v3::fillI64PartialColumn(decoded, args[0], batch.partials);
      v3::fillNullMask(decoded, args[0], rows, batch.nulls);
      v3::fillI64CounterState(
          groups, nullptr, false, this->offset_, batch.state);
      if (handleKernelStatus(
              plans_.merge.entry(
                  plans_.merge.plan,
                  &batch,
                  plans_.options.metricsPtr()),
              "COUNT merge grouped")) {
        return;
      }
    }
#endif

    DecodedVector decoded(*args[0], rows);
    if (decoded.isConstantMapping()) {
      if (!decoded.isNullAt(0)) {
        const auto delta = decoded.valueAt<int64_t>(0);
        rows.applyToSelected(
            [&](vector_size_t i) { addToGroup(groups[i], delta); });
      }
    } else if (decoded.mayHaveNulls()) {
      rows.applyToSelected([&](vector_size_t i) {
        if (!decoded.isNullAt(i)) {
          addToGroup(groups[i], decoded.valueAt<int64_t>(i));
        }
      });
    } else if (decoded.isIdentityMapping()) {
      const auto* data = decoded.data<int64_t>();
      rows.applyToSelected(
          [&](vector_size_t i) { addToGroup(groups[i], data[i]); });
    } else {
      rows.applyToSelected([&](vector_size_t i) {
        addToGroup(groups[i], decoded.valueAt<int64_t>(i));
      });
    }
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (plans_.update.active() &&
        !v3::preferNativeLazyPushdown(args, mayPushdown)) {
      OmniSubOpCountBatch batch{};
      batch.rows = v3::makeRowWindow(rows);
      v3::fillI64CounterState(
          nullptr, group, true, this->offset_, batch.state);
      if (args.empty()) {
        batch.nulls.layout = OMNI_SUBOP_MASK_NONE;
      } else {
        VELOX_CHECK_EQ(args.size(), 1);
        DecodedVector decoded(*args[0], rows, true);
        v3::fillNullMask(decoded, args[0], rows, batch.nulls);
      }
      if (handleKernelStatus(
              plans_.update.entry(
                  plans_.update.plan,
                  &batch,
                  plans_.options.metricsPtr()),
              "COUNT raw single")) {
        return;
      }
    }
#endif
    if (args.empty()) {
      addToGroup(group, rows.countSelected());
      return;
    }

    DecodedVector decoded(*args[0], rows);
    if (decoded.isConstantMapping()) {
      if (!decoded.isNullAt(0)) {
        addToGroup(group, rows.countSelected());
      }
    } else if (decoded.mayHaveNulls()) {
      int64_t nonNullCount = 0;
      rows.applyToSelected([&](vector_size_t i) {
        if (!decoded.isNullAt(i)) {
          ++nonNullCount;
        }
      });
      addToGroup(group, nonNullCount);
    } else {
      addToGroup(group, rows.countSelected());
    }
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool mayPushdown) override {
    VELOX_CHECK_EQ(args.size(), 1);
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
    if (plans_.merge.active() &&
        !v3::preferNativeLazyPushdown(args, mayPushdown)) {
      DecodedVector decoded(*args[0], rows, true);
      OmniSubOpCountMergeBatch batch{};
      batch.rows = v3::makeRowWindow(rows);
      v3::fillI64PartialColumn(decoded, args[0], batch.partials);
      v3::fillNullMask(decoded, args[0], rows, batch.nulls);
      v3::fillI64CounterState(
          nullptr, group, true, this->offset_, batch.state);
      if (handleKernelStatus(
              plans_.merge.entry(
                  plans_.merge.plan,
                  &batch,
                  plans_.options.metricsPtr()),
              "COUNT merge single")) {
        return;
      }
    }
#endif

    DecodedVector decoded(*args[0], rows);
    int64_t count = 0;
    if (decoded.mayHaveNulls()) {
      rows.applyToSelected([&](vector_size_t i) {
        if (!decoded.isNullAt(i)) {
          count += decoded.valueAt<int64_t>(i);
        }
      });
    } else {
      rows.applyToSelected([&](vector_size_t i) {
        count += decoded.valueAt<int64_t>(i);
      });
    }
    addToGroup(group, count);
  }

 protected:
  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    for (auto i : indices) {
      // The result of count is never null.
      *value<int64_t>(groups[i]) = 0;
    }
  }

 private:
  inline void addToGroup(char* group, int64_t count) {
    *value<int64_t>(group) += count;
  }

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
  bool handleKernelStatus(int32_t status, const char* operation) const {
    const bool handled = v3::handleUpdateStatus(status, operation);
    if (handled) {
      v3::logExecutionOnce("count", operation, plans_.options.metricsPtr());
    }
    return handled;
  }

  exec::AggregateV3CountPlans plans_;
#endif
};

} // namespace

exec::AggregateRegistrationResult registerCount(
    const std::string& name,
    bool withCompanionFunctions,
    bool overwrite) {
  std::vector<std::shared_ptr<exec::AggregateFunctionSignature>> signatures{
      exec::AggregateFunctionSignatureBuilder()
          .returnType("bigint")
          .intermediateType("bigint")
          .build(),
      exec::AggregateFunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("bigint")
          .intermediateType("bigint")
          .argumentType("T")
          .build(),
  };

  return exec::registerAggregateFunction(
      name,
      std::move(signatures),
      [name](
          core::AggregationNode::Step step,
          const std::vector<TypePtr>& argTypes,
          const TypePtr& /*resultType*/,
          const core::QueryConfig& config)
          -> std::unique_ptr<exec::Aggregate> {
        VELOX_CHECK_LE(
            argTypes.size(), 1, "{} takes at most one argument", name);
#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
        return std::make_unique<CountAggregate>(
            exec::createCountPlans(step, argTypes.empty(), config));
#else
        (void)step;
        (void)config;
        return std::make_unique<CountAggregate>();
#endif
      },
      {false /*orderSensitive*/},
      withCompanionFunctions,
      overwrite);
}

} // namespace facebook::velox::functions::aggregate::sparksql
