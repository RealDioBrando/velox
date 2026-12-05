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

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

#include "omni_subop/aggregate/aggregate_v3.h"
#include "omni_subop/aggregate/aggregate_v3_provider.h"
#include "velox/core/QueryConfig.h"
#include "velox/exec/Aggregate.h"

namespace facebook::velox::exec {

/// Owns one immutable provider plan and keeps its provider alive. The handle is
/// move-only and releases the plan in its destructor.
class AggregateV3PlanHandle {
 public:
  AggregateV3PlanHandle() = default;
  ~AggregateV3PlanHandle();

  AggregateV3PlanHandle(AggregateV3PlanHandle&& other) noexcept;
  AggregateV3PlanHandle& operator=(AggregateV3PlanHandle&& other) noexcept;

  AggregateV3PlanHandle(const AggregateV3PlanHandle&) = delete;
  AggregateV3PlanHandle& operator=(const AggregateV3PlanHandle&) = delete;

  explicit operator bool() const {
    return plan_ != nullptr;
  }

  const OmniSubOpAggregatePlanHeader* plan() const {
    return plan_;
  }

  void reset();

  using ReleasePlanFn = int32_t (*)(
      const OmniSubOpAggregatePlanHeader*) noexcept;

  AggregateV3PlanHandle(
      std::shared_ptr<void> provider,
      const OmniSubOpAggregatePlanHeader* plan,
      ReleasePlanFn releasePlan);

 private:
  std::shared_ptr<void> provider_;
  const OmniSubOpAggregatePlanHeader* plan_{nullptr};
  ReleasePlanFn releasePlan_{nullptr};
};

template <typename Plan, typename Entry>
struct AggregateV3TypedPlan {
  const Plan* plan{nullptr};
  AggregateV3PlanHandle handle;
  Entry entry{nullptr};
  // A provider plan may be overlaid with adapter semantics without changing
  // the provider-owned allocation that handle releases.
  std::unique_ptr<Plan> ownedPlan;

  bool active() const {
    return handle && entry != nullptr && plan != nullptr;
  }

  void reset() {
    entry = nullptr;
    plan = nullptr;
    ownedPlan.reset();
    handle.reset();
  }
};

enum class AggregateV3PlanCreationAction {
  Created,
  NativeFallback,
  Reject,
};

AggregateV3PlanCreationAction classifyAggregateV3PlanCreationStatus(
    int32_t status);
struct AggregateV3PlanOptions {
  uint32_t flags{0};
  OmniSubOpAggregateMetrics metrics{};

  OmniSubOpAggregateMetrics* metricsPtr() {
    return (flags & OMNI_SUBOP_PLAN_METRICS) != 0 ? &metrics : nullptr;
  }

  const OmniSubOpAggregateMetrics* metricsPtr() const {
    return (flags & OMNI_SUBOP_PLAN_METRICS) != 0 ? &metrics : nullptr;
  }
};

struct AggregateV3SumI64Plans {
  AggregateV3PlanOptions options;
  OmniSubOpSumOverflowPolicy policy{OMNI_SUBOP_SUM_WRAP};
  AggregateV3TypedPlan<OmniSubOpSumI64Plan, OmniSubOpSumI64UpdateV3> update;
  AggregateV3TypedPlan<OmniSubOpSumI64Plan, OmniSubOpSumI64MergeV3> merge;
  AggregateV3TypedPlan<OmniSubOpSumI64Plan, OmniSubOpSumI64ExtractV3> extract;

  bool active() const {
    return extract.active() && (update.active() || merge.active());
  }
};

struct AggregateV3CountPlans {
  AggregateV3PlanOptions options;
  AggregateV3TypedPlan<OmniSubOpCountPlan, OmniSubOpCountUpdateV3> update;
  AggregateV3TypedPlan<OmniSubOpCountPlan, OmniSubOpCountMergeV3> merge;
  AggregateV3TypedPlan<OmniSubOpCountPlan, OmniSubOpCountExtractV3> extract;

  bool active() const {
    return extract.active() && (update.active() || merge.active());
  }
};

struct AggregateV3MinMaxI64Plans {
  AggregateV3PlanOptions options;
  AggregateV3TypedPlan<OmniSubOpMinMaxI64Plan, OmniSubOpMinMaxI64UpdateV3> update;
  AggregateV3TypedPlan<OmniSubOpMinMaxI64Plan, OmniSubOpMinMaxI64MergeV3> merge;
  AggregateV3TypedPlan<OmniSubOpMinMaxI64Plan, OmniSubOpMinMaxI64ExtractV3> extract;

  bool active() const {
    return extract.active() && (update.active() || merge.active());
  }
};

struct AggregateV3DecimalSumPlans {
  AggregateV3PlanOptions options;
  OmniSubOpDecimalOverflowPolicy policy{OMNI_SUBOP_DECIMAL_WRAP_TRACK};
  // accumulatorScale - inputScale for raw input normalization.
  int16_t scaleDelta{0};
  // Velox's DecimalSumAggregate accumulator is always a 128-bit
  // AccumulatorType. The I64 update entry is used only for a Decimal64 input;
  // its plan is overlaid with accumulator_kind = I128 before use.
  AggregateV3TypedPlan<OmniSubOpDecimalSumPlan, OmniSubOpDecimalSumI64UpdateV3> updateI64;
  AggregateV3TypedPlan<OmniSubOpDecimalSumPlan, OmniSubOpDecimalSumI128UpdateV3> updateI128;
  AggregateV3TypedPlan<OmniSubOpDecimalSumPlan, OmniSubOpDecimalSumSoAMergeV3> soaMerge;
  AggregateV3TypedPlan<OmniSubOpDecimalSumPlan, OmniSubOpDecimalSumExtractV3> extract;
  AggregateV3TypedPlan<OmniSubOpDecimalSumPlan, OmniSubOpDecimalSumPartialExtractV3> partialExtract;

  bool activeForInput(bool shortDecimal) const {
    return (shortDecimal ? updateI64.active() : updateI128.active()) ||
        soaMerge.active();
  }
};

bool aggregateV3Enabled(
    const core::QueryConfig& config,
    const std::string& configKey,
    const std::string& implementationConfigKey = "",
    const std::string& legacyConfigKey = "");

OmniSubOpSumOverflowPolicy aggregateV3SumPolicy(
    const core::QueryConfig& config);

OmniSubOpDecimalOverflowPolicy aggregateV3DecimalPolicy(
    const core::QueryConfig& config);
OmniSubOpBackendPolicy aggregateV3Backend(
    const core::QueryConfig& config);

uint32_t aggregateV3PlanFlags(const core::QueryConfig& config);

AggregateV3SumI64Plans createSumI64Plans(
    core::AggregationNode::Step step,
    const core::QueryConfig& config);

AggregateV3CountPlans createCountPlans(
    core::AggregationNode::Step step,
    bool countAll,
    const core::QueryConfig& config);

AggregateV3MinMaxI64Plans createMinMaxI64Plans(
    core::AggregationNode::Step step,
    OmniSubOpMinMaxKind kind,
    const core::QueryConfig& config);

AggregateV3DecimalSumPlans createDecimalSumPlans(
    core::AggregationNode::Step step,
    bool shortDecimal,
    uint8_t resultPrecision,
    uint8_t inputScale,
    uint8_t accumulatorScale,
    const core::QueryConfig& config);

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
namespace aggregateV3TestHooks {
enum class AggregateV3TestCreator : uint8_t {
  SumUpdate = 0,
  SumMerge = 1,
  SumExtract = 2,
  DecimalUpdateI64 = 3,
  DecimalUpdateI128 = 4,
  DecimalSoAMerge = 5,
  DecimalPartialExtract = 6,
  DecimalExtract = 7,
};

enum class AggregateV3TestEntry : uint8_t {
  SumUpdate = 0,
  SumMerge = 1,
  SumExtract = 2,
  DecimalUpdateI64 = 3,
  DecimalUpdateI128 = 4,
  DecimalSoAMerge = 5,
  DecimalPartialExtract = 6,
  DecimalExtract = 7,
};

enum class AggregateV3TestCreatorResult : uint8_t {
  Valid = 0,
  ReturnOkWithNullPlan = 1,
  ReturnOkWithNullEntry = 2,
};

void setMissingAggregateV3Creator(
    AggregateV3TestCreator creator,
    bool missing);

void setAggregateV3CreatorResult(
    AggregateV3TestCreator creator,
    AggregateV3TestCreatorResult result);

void setAggregateV3EntryStatus(
    AggregateV3TestEntry entry,
    bool enabled,
    int32_t status);

void resetAggregateV3TestHooks();
} // namespace aggregateV3TestHooks
#endif

} // namespace facebook::velox::exec

extern "C" OMNI_SUBOP_AGGREGATE_API int32_t
omniSubOpSetAggregateProviderPluginV3(
    const OmniSubOpAggregatePluginDesc* descriptor) noexcept;

extern "C" OMNI_SUBOP_AGGREGATE_API int32_t
omniSubOpClearAggregateProviderPluginV3(
    const OmniSubOpAggregatePluginDesc* descriptor) noexcept;

#endif // VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
