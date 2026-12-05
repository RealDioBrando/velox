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

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "velox/buffer/Buffer.h"
#include "velox/common/memory/HashStringAllocator.h"
#include "velox/common/base/Nulls.h"
#include "velox/exec/OmniSubOpAggregateV3.h"
#include "velox/functions/lib/aggregates/OmniSubOpAggregateV3Helpers.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/DecimalSumAggregate.h"
#include "velox/functions/sparksql/aggregates/Register.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/LazyVector.h"
#include "velox/vector/SequenceVector.h"
#include "velox/vector/tests/utils/VectorMaker.h"

using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::functions::aggregate::sparksql::test {
namespace {

class AggregateV3IntegrationTest : public AggregationTestBase {
 protected:
  void SetUp() override {
    AggregationTestBase::SetUp();
    registerAggregateFunctions("spark_", true);
  }

  static std::unordered_map<std::string, std::string> config(bool enabled) {
    return {
        {"omni_subop.aggregate.enabled", enabled ? "true" : "false"},
        {"omni_subop.sum_i64.enabled", "true"},
        {"omni_subop.count.enabled", "true"},
        {"omni_subop.min_max_i64.enabled", "true"},
        {"omni_subop.decimal_sum.enabled", "true"},
        {"omni_subop.backend", "auto"},
        {"omni_subop.metrics.enabled", "false"},
    };
  }

  static std::unordered_map<std::string, std::string> legacyConfig(
      bool enabled) {
    return {
        {"omni_subop.aggregate_v3.enabled", enabled ? "true" : "false"},
        {"omni_subop.sum_i64_v3.enabled", "true"},
        {"omni_subop.count_v3.enabled", "true"},
        {"omni_subop.minmax_i64_v3.enabled", "true"},
        {"omni_subop.decimal_sum_v3.enabled", "true"},
        {"omni_subop.aggregate_v3.backend", "auto"},
        {"omni_subop.aggregate_v3.metrics", "false"},
    };
  }
};

constexpr int32_t kLazyTestStateOffset = 32;

// Lazy loaders used by the policy tests must tolerate the ValueHook path used
// by the native SUM/MIN/MAX fallback as well as the materializing path used by
// v3 and COUNT. The production loader is free to optimize either path.
class HookAwareInt64Loader : public VectorLoader {
 public:
  HookAwareInt64Loader(memory::MemoryPool* pool, int* loadCount)
      : pool_(pool), loadCount_(loadCount) {}

 private:
  void loadInternal(
      RowSet rows,
      ValueHook* hook,
      vector_size_t resultSize,
      VectorPtr* result) override {
    ++*loadCount_;
    const vector_size_t rowCount =
        rows.size() == 0 ? 0 : rows.back() + 1;
    const auto size = std::max(rowCount, resultSize);
    auto values = BaseVector::create(BIGINT(), size, pool_);
    auto* flat = values->as<FlatVector<int64_t>>();
    for (vector_size_t i = 0; i < size; ++i) {
      flat->mutableRawValues()[i] = static_cast<int64_t>(i + 1);
    }
    if (hook != nullptr) {
      for (auto row : rows) {
        hook->addValue(row, static_cast<int64_t>(row + 1));
      }
      return;
    }
    *result = std::move(values);
  }

  memory::MemoryPool* pool_;
  int* loadCount_;
};

std::unique_ptr<exec::Aggregate> createLazyTestAggregate(
    const std::string& name,
    const TypePtr& inputType,
    const TypePtr& resultType,
    const core::QueryConfig& config,
    HashStringAllocator& allocator) {
  auto aggregate = exec::Aggregate::create(
      name,
      core::AggregationNode::Step::kSingle,
      {inputType},
      resultType,
      config);
  aggregate->setAllocator(&allocator);
  aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
  return aggregate;
}

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
class ScopedAggregateV3TestHooks {
 public:
  ScopedAggregateV3TestHooks() {
    exec::aggregateV3TestHooks::resetAggregateV3TestHooks();
  }

  ~ScopedAggregateV3TestHooks() {
    exec::aggregateV3TestHooks::resetAggregateV3TestHooks();
  }
};
#endif

template <typename TSumType, uint8_t ResultPrecision>
void verifyStagedDecimalPartialExtract(
    memory::MemoryPool* pool,
    const core::QueryConfig& queryConfig,
    bool singleGroup,
    int128_t rawSum,
    int64_t inputOverflow,
    std::optional<int128_t> expectedSum) {
  using DecimalBase =
      DecimalSumAggregate<int128_t, TSumType, ResultPrecision>;
  using Acc = typename DecimalBase::AccumulatorType;

  HashStringAllocator allocator(pool);
  auto mergePlans = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      ResultPrecision,
      2,
      2,
      queryConfig);
  ASSERT_TRUE(mergePlans.soaMerge.active());

  auto stateStorage = AlignedBuffer::allocate<char>(
      kLazyTestStateOffset + sizeof(Acc), pool);
  auto* base = stateStorage->asMutable<char>();
  auto* accumulator = new (base + kLazyTestStateOffset) Acc(&allocator);
  auto stateLayout = v3::makeDecimalStateLayout(
      kLazyTestStateOffset + static_cast<int32_t>(offsetof(Acc, sum)),
      kLazyTestStateOffset + static_cast<int32_t>(offsetof(Acc, overflow)),
      kLazyTestStateOffset + static_cast<int32_t>(offsetof(Acc, flags)));

  uint64_t emptyBits = 0;
  OmniSubOpDecimalSumSoAMergeBatch mergeBatch{};
  mergeBatch.rows.begin = 0;
  mergeBatch.rows.end = 1;
  mergeBatch.rows.value_row_offset = 0;
  mergeBatch.sums.layout = OMNI_SUBOP_VALUE_FLAT_NATIVE_I128;
  mergeBatch.sums.values =
      reinterpret_cast<const OmniSubOpDecimalValueI128*>(&rawSum);
  mergeBatch.sums.value_count = 1;
  mergeBatch.empty_flags.layout = OMNI_SUBOP_VALUE_FLAT_BITPACKED_U8;
  mergeBatch.empty_flags.values = reinterpret_cast<const uint8_t*>(&emptyBits);
  mergeBatch.empty_flags.value_count = 1;
  mergeBatch.invalid_flags.layout = OMNI_SUBOP_VALUE_FLAT;
  mergeBatch.invalid_flags.values = nullptr;
  mergeBatch.invalid_flags.value_count = 0;
  mergeBatch.overflows.layout = OMNI_SUBOP_VALUE_FLAT;
  mergeBatch.overflows.values = &inputOverflow;
  mergeBatch.overflows.value_count = 1;
  mergeBatch.state_mapping = singleGroup ? OMNI_SUBOP_STATE_SINGLE
                                         : OMNI_SUBOP_STATE_GROUP_BASES;
  mergeBatch.single_base = singleGroup ? base : nullptr;
  std::vector<char*> groups{base};
  mergeBatch.group_bases = singleGroup ? nullptr : groups.data();
  mergeBatch.state_layout = stateLayout;

  const auto mergeStatus = mergePlans.soaMerge.entry(
      mergePlans.soaMerge.plan,
      &mergeBatch,
      mergePlans.options.metricsPtr());
  ASSERT_EQ(mergeStatus, OMNI_SUBOP_AGG_OK);

  auto extractPlans = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      ResultPrecision,
      2,
      2,
      queryConfig);
  ASSERT_TRUE(extractPlans.partialExtract.active());
  const TypePtr sumOutputType = std::is_same_v<TSumType, int64_t>
      ? BIGINT()
      : DECIMAL(ResultPrecision, 2);
  auto extractAggregate =
      std::make_unique<
          OmniSparkDecimalSumAggregate<int128_t, TSumType, ResultPrecision>>(
          sumOutputType, std::move(extractPlans));
  extractAggregate->setAllocator(&allocator);
  extractAggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);

  VectorPtr result = BaseVector::create(
      ROW({{"sum", sumOutputType}, {"isEmpty", BOOLEAN()}}), 1, pool);
  std::vector<char*> extractGroups{base};
  extractAggregate->extractAccumulators(
      extractGroups.data(), 1, &result);

  auto* row = result->as<RowVector>();
  ASSERT_NE(row, nullptr);
  auto* sumVector = row->childAt(0)->as<FlatVector<TSumType>>();
  ASSERT_NE(sumVector, nullptr);
  auto* emptyVector = row->childAt(1)->as<FlatVector<bool>>();
  ASSERT_NE(emptyVector, nullptr);
  EXPECT_FALSE(emptyVector->valueAt(0));
  if (expectedSum.has_value()) {
    ASSERT_FALSE(sumVector->isNullAt(0));
    EXPECT_EQ(sumVector->valueAt(0), static_cast<TSumType>(*expectedSum));
  } else {
    EXPECT_TRUE(sumVector->isNullAt(0));
  }
}

TEST_F(AggregateV3IntegrationTest, stagedDecimalPartialExtractAdjustsOverflow) {
  const auto queryConfig =
      core::QueryConfig(AggregateV3IntegrationTest::config(true));
  const int128_t recoverable = 12345;
  const int128_t multiplier =
      static_cast<int128_t>(DecimalUtil::kOverflowMultiplier);
  const int128_t recoverableRaw = multiplier + recoverable;
  const int128_t precisionRaw =
      multiplier + DecimalUtil::kPowersOfTen[38];
  const int128_t int64RangeRaw =
      multiplier + static_cast<int128_t>(std::numeric_limits<int64_t>::max()) +
      1;

  for (const bool singleGroup : {false, true}) {
    SCOPED_TRACE(std::string("single=") + std::to_string(singleGroup));
    verifyStagedDecimalPartialExtract<int128_t, 38>(
        pool(), queryConfig, singleGroup, recoverableRaw, 1, recoverable);
    verifyStagedDecimalPartialExtract<int128_t, 38>(
        pool(), queryConfig, singleGroup, recoverableRaw, 2, std::nullopt);
    verifyStagedDecimalPartialExtract<int128_t, 38>(
        pool(), queryConfig, singleGroup, precisionRaw, 1, std::nullopt);
  }

  // This synthetic TSumType=int64/P=38 combination reaches the explicit
  // int64 range guard even though the adjusted value fits Decimal(38,2).
  verifyStagedDecimalPartialExtract<int64_t, 38>(
      pool(), queryConfig, false, int64RangeRaw, 1, std::nullopt);
}

TEST_F(AggregateV3IntegrationTest, sumAndCountGroupedAndSingle) {
  auto groups = makeFlatVector<int32_t>({0, 0, 1, 1, 2, 2});
  auto values = makeNullableFlatVector<int64_t>(
      std::vector<std::optional<int64_t>>{1, 2, std::nullopt, 4, 5, 6});
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};

  auto expectedGrouped = makeRowVector(
      {makeFlatVector<int32_t>({0, 1, 2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{3, 4, 11}),
       makeFlatVector<int64_t>(std::vector<int64_t>{2, 2, 2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{2, 1, 2})});
  auto expectedSingle = makeRowVector(
      {makeFlatVector<int64_t>(std::vector<int64_t>{18}),
       makeFlatVector<int64_t>(std::vector<int64_t>{6}),
       makeFlatVector<int64_t>(std::vector<int64_t>{5})});

  for (const bool enabled : {false, true}) {
    const auto config = AggregateV3IntegrationTest::config(enabled);
    testAggregations(
        data,
        {"c0"},
        {"spark_sum(c1)", "spark_count(c0)", "spark_count(c1)"},
        {expectedGrouped},
        config);
    testAggregations(
        data,
        {},
        {"spark_sum(c1)", "spark_count(c0)", "spark_count(c1)"},
        {expectedSingle},
        config);
  }
}

TEST_F(AggregateV3IntegrationTest, minMaxGroupedAndSingle) {
  auto groups = makeFlatVector<int32_t>({0, 0, 1, 1, 2, 2});
  auto values = makeNullableFlatVector<int64_t>(
      std::vector<std::optional<int64_t>>{-5, 10, std::nullopt, 3, 9, -2});
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};

  auto expectedGrouped = makeRowVector(
      {makeFlatVector<int32_t>({0, 1, 2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{-5, 3, -2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{10, 3, 9})});
  auto expectedSingle = makeRowVector(
      {makeFlatVector<int64_t>(std::vector<int64_t>{-5}),
       makeFlatVector<int64_t>(std::vector<int64_t>{10})});

  for (const bool enabled : {false, true}) {
    const auto config = AggregateV3IntegrationTest::config(enabled);
    testAggregations(
        data,
        {"c0"},
        {"spark_min(c1)", "spark_max(c1)"},
        {expectedGrouped},
        config);
    testAggregations(
        data,
        {},
        {"spark_min(c1)", "spark_max(c1)"},
        {expectedSingle},
        config);
  }
}

TEST_F(AggregateV3IntegrationTest, decimalSumGroupedAndSingle) {
  const auto inputType = DECIMAL(18, 2);
  const auto outputType = DECIMAL(28, 2);
  auto groups = makeFlatVector<int32_t>({0, 0, 1, 1, 2, 2, 3, 3});
  auto values = makeNullableFlatVector<int64_t>(
      std::vector<std::optional<int64_t>>{
          100, 250, std::nullopt, -50, 400, -100, std::nullopt,
          std::nullopt},
      inputType);
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  auto expectedGrouped = makeRowVector(
      {makeFlatVector<int32_t>({0, 1, 2, 3}),
       makeNullableFlatVector<int128_t>(
           std::vector<std::optional<int128_t>>{
               int128_t(350), int128_t(-50), int128_t(300), std::nullopt},
           outputType)});
  auto expectedSingle = makeRowVector(
      {makeNullableFlatVector<int128_t>(
          std::vector<std::optional<int128_t>>{int128_t(600)}, outputType)});

  for (const bool enabled : {false, true}) {
    const auto config = AggregateV3IntegrationTest::config(enabled);
    testAggregations(
        data, {"c0"}, {"spark_sum(c1)"}, {expectedGrouped}, config);
    testAggregations(data, {}, {"spark_sum(c1)"}, {expectedSingle}, config);
  }
}

TEST_F(AggregateV3IntegrationTest, shortDecimalRawGroupedKeepsI128State) {
  // Each input fits Decimal(18, 2), but the group sum exceeds int64. Velox's
  // accumulator remains int128 even though the raw input column is Decimal64.
  const auto inputType = DECIMAL(18, 2);
  const auto outputType = DECIMAL(28, 2);
  constexpr int64_t kLarge = int64_t(900000000000000000ULL);
  constexpr uint64_t kExpectedSum = 9000000000000000000ULL;

  auto groups = makeFlatVector<int32_t>(
      std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  auto values = makeFlatVector<int64_t>(
      std::vector<int64_t>{
          kLarge,
          kLarge,
          kLarge,
          kLarge,
          kLarge,
          kLarge,
          kLarge,
          kLarge,
          kLarge,
          kLarge},
      inputType);
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  auto expected = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0}),
       makeFlatVector<int128_t>(
           std::vector<int128_t>{static_cast<int128_t>(kExpectedSum)},
           outputType)});

  const auto config = AggregateV3IntegrationTest::config(true);
  testAggregations(data, {"c0"}, {"spark_sum(c1)"}, {expected}, config);
}
} // namespace
TEST_F(AggregateV3IntegrationTest, configAndStatusContract) {
  const std::unordered_map<std::string, std::string> designConfig{
      {"omni_subop.aggregate.enabled", "true"},
      {"omni_subop.sum_i64.enabled", "true"},
      {"omni_subop.count.enabled", "false"},
      {"omni_subop.min_max_i64.enabled", "true"},
      {"omni_subop.decimal_sum.enabled", "true"},
      {"omni_subop.backend", "scalar"},
      {"omni_subop.metrics.enabled", "true"},
      {"omni_subop.sum_i64.overflow_policy", "checked"},
      {"omni_subop.decimal_sum.overflow_policy", "strict_null"},
  };
  core::QueryConfig queryConfig(designConfig);
  EXPECT_TRUE(exec::aggregateV3Enabled(
      queryConfig,
      "omni_subop.sum_i64.enabled",
      "omni_subop.sum_i64_v3.enabled",
      "omni_subop.sum_enabled"));
  EXPECT_FALSE(exec::aggregateV3Enabled(
      queryConfig,
      "omni_subop.count.enabled",
      "omni_subop.count_v3.enabled"));
  EXPECT_EQ(exec::aggregateV3Backend(queryConfig), OMNI_SUBOP_BACKEND_SCALAR);
  EXPECT_EQ(exec::aggregateV3PlanFlags(queryConfig), OMNI_SUBOP_PLAN_METRICS);
  EXPECT_EQ(exec::aggregateV3SumPolicy(queryConfig), OMNI_SUBOP_SUM_CHECKED);
  EXPECT_EQ(
      exec::aggregateV3DecimalPolicy(queryConfig),
      OMNI_SUBOP_DECIMAL_STRICT_NULL);

  core::QueryConfig legacyQueryConfig(legacyConfig(true));
  EXPECT_TRUE(exec::aggregateV3Enabled(
      legacyQueryConfig,
      "omni_subop.sum_i64.enabled",
      "omni_subop.sum_i64_v3.enabled",
      "omni_subop.sum_enabled"));

  core::QueryConfig canonicalWins(std::unordered_map<std::string, std::string>{
      {"omni_subop.aggregate.enabled", "true"},
      {"omni_subop.sum_i64.enabled", "true"},
      {"omni_subop.sum_i64_v3.enabled", "not_a_bool"},
      {"omni_subop.sum_enabled", "not_a_bool"}});
  bool canonicalEnabled = false;
  EXPECT_NO_THROW(
      canonicalEnabled = exec::aggregateV3Enabled(
          canonicalWins,
          "omni_subop.sum_i64.enabled",
          "omni_subop.sum_i64_v3.enabled",
          "omni_subop.sum_enabled"));
  EXPECT_TRUE(canonicalEnabled);

  core::QueryConfig legacyFamilyAlias(std::unordered_map<std::string, std::string>{
      {"omni_subop.aggregate.enabled", "true"},
      {"omni_subop.sum_i64.enabled", "false"},
      {"omni_subop.sum_enabled", "true"}});
  EXPECT_TRUE(exec::aggregateV3Enabled(
      legacyFamilyAlias,
      "omni_subop.sum_i64.enabled",
      "omni_subop.sum_i64_v3.enabled",
      "omni_subop.sum_enabled"));

  core::QueryConfig canonicalBackend(std::unordered_map<std::string, std::string>{
      {"omni_subop.backend", "scalar"},
      {"omni_subop.aggregate_v3.backend", "not_a_backend"}});
  EXPECT_EQ(exec::aggregateV3Backend(canonicalBackend), OMNI_SUBOP_BACKEND_SCALAR);
  core::QueryConfig canonicalMetrics(std::unordered_map<std::string, std::string>{
      {"omni_subop.metrics.enabled", "true"},
      {"omni_subop.aggregate_v3.metrics", "not_a_bool"}});
  EXPECT_EQ(exec::aggregateV3PlanFlags(canonicalMetrics), OMNI_SUBOP_PLAN_METRICS);

  core::QueryConfig badSumPolicy(std::unordered_map<std::string, std::string>{
      {"omni_subop.sum_i64.overflow_policy", "silent_wrap"}});
  EXPECT_ANY_THROW(exec::aggregateV3SumPolicy(badSumPolicy));
  core::QueryConfig badDecimalPolicy(std::unordered_map<std::string, std::string>{
      {"omni_subop.decimal_sum.overflow_policy", "strict"}});
  EXPECT_ANY_THROW(exec::aggregateV3DecimalPolicy(badDecimalPolicy));

  EXPECT_TRUE(v3::handleUpdateStatus(OMNI_SUBOP_AGG_OK, "test"));
  EXPECT_FALSE(v3::handleUpdateStatus(
      OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE, "test"));
  EXPECT_FALSE(v3::handleUpdateStatus(
      OMNI_SUBOP_AGG_INVALID_BATCH, "test"));
  EXPECT_ANY_THROW(v3::handleUpdateStatus(
      OMNI_SUBOP_AGG_FATAL_AFTER_WRITE, "test"));
  EXPECT_ANY_THROW(v3::handleUpdateStatus(
      OMNI_SUBOP_AGG_INVALID_PLAN, "test"));

  EXPECT_EQ(
      exec::classifyAggregateV3PlanCreationStatus(OMNI_SUBOP_AGG_OK),
      exec::AggregateV3PlanCreationAction::Created);
  EXPECT_EQ(
      exec::classifyAggregateV3PlanCreationStatus(
          OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE),
      exec::AggregateV3PlanCreationAction::NativeFallback);
  EXPECT_EQ(
      exec::classifyAggregateV3PlanCreationStatus(
          OMNI_SUBOP_AGG_INVALID_PLAN),
      exec::AggregateV3PlanCreationAction::Reject);
}

TEST_F(AggregateV3IntegrationTest, configGateAliasPrecedence) {
  const std::string canonicalKey = "omni_subop.sum_i64.enabled";
  const std::string implementationKey = "omni_subop.sum_i64_v3.enabled";
  const std::string legacyKey = "omni_subop.sum_enabled";
  auto enabled =
      [&](const std::unordered_map<std::string, std::string>& values) {
        core::QueryConfig queryConfig(values);
        return exec::aggregateV3Enabled(
            queryConfig, canonicalKey, implementationKey, legacyKey);
      };

  // A present canonical family gate wins over the implementation alias.
  EXPECT_FALSE(enabled({
      {"omni_subop.aggregate.enabled", "true"},
      {canonicalKey, "false"},
      {implementationKey, "true"},
  }));
  // If the canonical family gate is absent, the implementation alias is used.
  EXPECT_TRUE(enabled({
      {"omni_subop.aggregate.enabled", "true"},
      {implementationKey, "true"},
  }));
  // A legacy family switch is an OR-switch after the canonical gate.
  EXPECT_TRUE(enabled({
      {"omni_subop.aggregate.enabled", "true"},
      {canonicalKey, "false"},
      {legacyKey, "true"},
  }));

  core::QueryConfig canonicalGlobal({
      {"omni_subop.aggregate.enabled", "false"},
      {"omni_subop.aggregate_v3.enabled", "true"},
  });
  EXPECT_FALSE(exec::aggregateV3Enabled(
      canonicalGlobal, canonicalKey, implementationKey, legacyKey));
  core::QueryConfig legacyGlobal({
      {"omni_subop.aggregate_v3.enabled", "true"},
      {canonicalKey, "true"},
  });
  EXPECT_TRUE(exec::aggregateV3Enabled(
      legacyGlobal, canonicalKey, implementationKey, legacyKey));
}

TEST_F(AggregateV3IntegrationTest, configGateAbsentAndUnusedAliases) {
  const std::string canonicalKey = "omni_subop.sum_i64.enabled";
  const std::string implementationKey = "omni_subop.sum_i64_v3.enabled";
  const std::string legacyKey = "omni_subop.sum_enabled";
  auto enabled =
      [&](const std::unordered_map<std::string, std::string>& values) {
        core::QueryConfig queryConfig(values);
        return exec::aggregateV3Enabled(
            queryConfig, canonicalKey, implementationKey, legacyKey);
      };

  EXPECT_FALSE(enabled({{"omni_subop.aggregate.enabled", "true"}}));
  EXPECT_FALSE(enabled({}));
  // Present canonical keys are parsed and malformed values fail closed.
  EXPECT_THROW(
      enabled({
          {"omni_subop.aggregate.enabled", "not_a_bool"},
      }),
      std::exception);
  EXPECT_THROW(
      enabled({
          {"omni_subop.aggregate.enabled", "true"},
          {canonicalKey, "not_a_bool"},
      }),
      std::exception);
  // Malformed aliases are not parsed once a present canonical gate selected v3.
  EXPECT_TRUE(enabled({
      {"omni_subop.aggregate.enabled", "true"},
      {canonicalKey, "true"},
      {implementationKey, "not_a_bool"},
      {legacyKey, "not_a_bool"},
  }));
  // The legacy OR-switch is unused after the implementation alias selects v3.
  EXPECT_TRUE(enabled({
      {"omni_subop.aggregate.enabled", "true"},
      {implementationKey, "true"},
      {legacyKey, "not_a_bool"},
  }));
  // The implementation alias is unused when the canonical key is present.
  EXPECT_FALSE(enabled({
      {"omni_subop.aggregate.enabled", "true"},
      {canonicalKey, "false"},
      {implementationKey, "not_a_bool"},
      {legacyKey, "false"},
  }));

  core::QueryConfig absent(std::unordered_map<std::string, std::string>{});
  EXPECT_EQ(exec::aggregateV3Backend(absent), OMNI_SUBOP_BACKEND_AUTO);
  EXPECT_EQ(exec::aggregateV3PlanFlags(absent), 0u);
}

TEST_F(AggregateV3IntegrationTest, providerPluginAbiMismatchRejected) {
  auto createProvider =
      +[](OmniSubOpAggregateProvider** provider) noexcept -> int32_t {
    *provider = nullptr;
    return OMNI_SUBOP_AGG_INVALID_PLAN;
  };
  auto destroyProvider =
      +[](OmniSubOpAggregateProvider*) noexcept -> int32_t {
    return OMNI_SUBOP_AGG_OK;
  };
  OmniSubOpAggregatePluginDesc descriptor{};
  descriptor.plugin_abi_version = OMNI_SUBOP_AGGREGATE_ABI_VERSION + 1;
  descriptor.provider_abi_version = OMNI_SUBOP_AGGREGATE_ABI_VERSION;
  descriptor.name = "mismatched-test-plugin";
  descriptor.create_provider = createProvider;
  descriptor.destroy_provider = destroyProvider;
  EXPECT_EQ(
      omniSubOpSetAggregateProviderPluginV3(&descriptor),
      OMNI_SUBOP_AGG_INVALID_PLAN);
  EXPECT_EQ(
      omniSubOpClearAggregateProviderPluginV3(nullptr), OMNI_SUBOP_AGG_OK);
}

TEST_F(AggregateV3IntegrationTest, lazyInputPrefersNativePushdown) {
  constexpr vector_size_t kSize = 8;
  int loadCount = 0;
  auto makeLazy = [&](vector_size_t size) {
    return std::make_shared<LazyVector>(
        pool(),
        BIGINT(),
        size,
        std::make_unique<facebook::velox::test::SimpleVectorLoader>(
            [&](auto rows) {
              ++loadCount;
              return makeFlatVector<int64_t>(
                  rows.back() + 1, [](auto row) { return row; });
            }));
  };

  const std::vector<VectorPtr> args{makeLazy(kSize)};
  EXPECT_TRUE(v3::containsLazyInput(args[0]));
  EXPECT_TRUE(v3::preferNativeLazyPushdown(args, true));
  EXPECT_FALSE(v3::preferNativeLazyPushdown(args, false));

  auto nestedRow = makeRowVector({makeLazy(kSize)});
  const std::vector<VectorPtr> nestedArgs{nestedRow};
  EXPECT_TRUE(v3::containsLazyInput(nestedRow));

  auto decimalPartial = makeRowVector(
      {makeLazy(kSize),
       makeFlatVector<bool>(
           std::vector<bool>{true, false, true, false, true, false, true, false})});
  const std::vector<VectorPtr> decimalPartialArgs{decimalPartial};
  EXPECT_TRUE(v3::containsLazyInput(decimalPartial));

  // Wrappers must not hide a lazy child from the pre-decode predicate. Use a
  // fresh lazy vector per top-level wrapper; an unloaded lazy vector may not be
  // shared by multiple top-level vectors.
  auto partialIndices = makeIndices(
      std::vector<vector_size_t>{0, 1, 2, 3, 0, 1, 2, 3});
  auto dictionaryPartial = BaseVector::wrapInDictionary(
      nullptr,
      partialIndices,
      kSize,
      makeRowVector(
          {makeLazy(kSize),
           makeFlatVector<bool>(
               std::vector<bool>{true, false, true, false, true, false, true, false})}));
  auto constantPartial = BaseVector::wrapInConstant(
      kSize,
      0,
      makeRowVector(
          {makeLazy(kSize),
           makeFlatVector<bool>(
               std::vector<bool>{true, false, true, false, true, false, true, false})}));
  const std::vector<VectorPtr> dictionaryArgs{dictionaryPartial};
  const std::vector<VectorPtr> constantArgs{constantPartial};
  EXPECT_TRUE(v3::containsLazyInput(dictionaryPartial));
  EXPECT_TRUE(v3::containsLazyInput(constantPartial));

  auto sequenceLengths = AlignedBuffer::allocate<SequenceLength>(1, pool());
  sequenceLengths->asMutable<SequenceLength>()[0] = kSize;
  auto sequencePartial = std::make_shared<SequenceVector<ComplexType>>(
      pool(),
      kSize,
      makeRowVector(
          {makeLazy(1),
           makeFlatVector<bool>(std::vector<bool>{false})}),
      sequenceLengths);
  const std::vector<VectorPtr> sequenceArgs{sequencePartial};
  EXPECT_TRUE(v3::containsLazyInput(sequencePartial));

  const std::vector<std::vector<VectorPtr>> wrapperCases{
      nestedArgs,
      decimalPartialArgs,
      dictionaryArgs,
      constantArgs,
      sequenceArgs};
  for (const auto& caseArgs : wrapperCases) {
    EXPECT_TRUE(v3::preferNativeLazyPushdown(caseArgs, true));
    EXPECT_FALSE(v3::preferNativeLazyPushdown(caseArgs, false));
  }
  EXPECT_EQ(loadCount, 0);
}

TEST_F(AggregateV3IntegrationTest, lazyRawEntrypointsHonorPushdown) {
  constexpr vector_size_t kSize = 4;
  const auto queryConfig =
      core::QueryConfig(AggregateV3IntegrationTest::config(true));
  const std::vector<std::string> functions{
      "spark_sum", "spark_count", "spark_min", "spark_max"};
  for (const auto& name : functions) {
    for (const bool singleGroup : {false, true}) {
      for (const bool mayPushdown : {false, true}) {
        SCOPED_TRACE(
            name + " single=" + std::to_string(singleGroup) +
            " mayPushdown=" + std::to_string(mayPushdown));
        int loadCount = 0;
        auto lazy = std::make_shared<LazyVector>(
            pool(),
            BIGINT(),
            kSize,
            std::make_unique<HookAwareInt64Loader>(pool(), &loadCount));
        HashStringAllocator allocator(pool());
        auto aggregate = createLazyTestAggregate(
            name, BIGINT(), BIGINT(), queryConfig, allocator);
        auto stateStorage = AlignedBuffer::allocate<char>(
            kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(),
            pool());
        auto* group = stateStorage->asMutable<char>();
        std::vector<char*> groups(kSize, group);
        std::vector<vector_size_t> indices{0};
        aggregate->initializeNewGroups(groups.data(), indices);
        std::vector<VectorPtr> args{lazy};
        SelectivityVector rows(kSize);
        const auto before = v3::updateCallCount();
        if (singleGroup) {
          aggregate->addSingleGroupRawInput(
              group, rows, args, mayPushdown);
        } else {
          aggregate->addRawInput(
              groups.data(), rows, args, mayPushdown);
        }
        EXPECT_GT(loadCount, 0);
        if (mayPushdown) {
          EXPECT_EQ(v3::updateCallCount(), before);
        } else {
          EXPECT_GT(v3::updateCallCount(), before);
        }
      }
    }
  }
}

TEST_F(AggregateV3IntegrationTest, lazyDecimalRowMergeHonorsPushdown) {
  constexpr vector_size_t kSize = 4;
  const auto queryConfig =
      core::QueryConfig(AggregateV3IntegrationTest::config(true));
  for (const bool singleGroup : {false, true}) {
    for (const bool mayPushdown : {false, true}) {
      SCOPED_TRACE(
          std::string("single=") + std::to_string(singleGroup) +
          " mayPushdown=" + std::to_string(mayPushdown));
      int loadCount = 0;
      auto lazySum = std::make_shared<LazyVector>(
          pool(),
          DECIMAL(28, 2),
          kSize,
          std::make_unique<facebook::velox::test::SimpleVectorLoader>(
              [&](auto rows) {
                ++loadCount;
                return makeFlatVector<int128_t>(
                    rows.back() + 1,
                    [](auto row) { return int128_t(row + 1); },
                    nullptr,
                    DECIMAL(28, 2));
              }));
      auto emptyFlags =
          makeFlatVector<bool>(std::vector<bool>{false, false, false, false});
      auto partial = makeRowVector({lazySum, emptyFlags});
      SelectivityVector rows(kSize);
      HashStringAllocator allocator(pool());
      auto plans = exec::createDecimalSumPlans(
          core::AggregationNode::Step::kIntermediate,
          false,
          28,
          2,
          2,
          queryConfig);
      ASSERT_TRUE(plans.soaMerge.active());
      auto aggregate =
          std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 28>>(
              DECIMAL(28, 2), std::move(plans));
      aggregate->setAllocator(&allocator);
      aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
      auto stateStorage = AlignedBuffer::allocate<char>(
          kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(),
          pool());
      auto* group = stateStorage->asMutable<char>();
      std::vector<char*> groups(kSize, group);
      std::vector<vector_size_t> indices{0};
      aggregate->initializeNewGroups(groups.data(), indices);
      std::vector<VectorPtr> args{partial};
      const auto before = v3::updateCallCount();
      if (singleGroup) {
        aggregate->addSingleGroupIntermediateResults(
            group, rows, args, mayPushdown);
      } else {
        aggregate->addIntermediateResults(
            groups.data(), rows, args, mayPushdown);
      }
      EXPECT_GT(loadCount, 0);
      if (mayPushdown) {
        EXPECT_EQ(v3::updateCallCount(), before);
      } else {
        EXPECT_GT(v3::updateCallCount(), before);
      }
    }
  }
}

TEST_F(AggregateV3IntegrationTest, lazyCheckedAndStrictPolicyRejectsPushdown) {
  constexpr vector_size_t kSize = 4;
  auto checkedConfig = AggregateV3IntegrationTest::config(true);
  checkedConfig["omni_subop.sum_i64.overflow_policy"] = "checked";
  core::QueryConfig checkedQuery(checkedConfig);
  auto strictConfig = AggregateV3IntegrationTest::config(true);
  strictConfig["omni_subop.decimal_sum.overflow_policy"] = "strict_null";
  core::QueryConfig strictQuery(strictConfig);

  for (const bool singleGroup : {false, true}) {
    SCOPED_TRACE(std::string("single=") + std::to_string(singleGroup));

    // Checked int64 SUM: both raw and merge modes must reject a lazy native
    // fallback, for grouped and single-group entry points.
    for (const bool merge : {false, true}) {
      int loadCount = 0;
      auto lazy = std::make_shared<LazyVector>(
          pool(),
          BIGINT(),
          kSize,
          std::make_unique<HookAwareInt64Loader>(pool(), &loadCount));
      HashStringAllocator allocator(pool());
      auto aggregate = createLazyTestAggregate(
          "spark_sum", BIGINT(), BIGINT(), checkedQuery, allocator);
      auto stateStorage = AlignedBuffer::allocate<char>(
          kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
      auto* group = stateStorage->asMutable<char>();
      std::vector<char*> groups(kSize, group);
      std::vector<vector_size_t> indices{0};
      aggregate->initializeNewGroups(groups.data(), indices);
      std::vector<VectorPtr> args{lazy};
      SelectivityVector rows(kSize);
      if (merge) {
        if (singleGroup) {
          EXPECT_ANY_THROW(aggregate->addSingleGroupIntermediateResults(
              group, rows, args, true));
        } else {
          EXPECT_ANY_THROW(aggregate->addIntermediateResults(
              groups.data(), rows, args, true));
        }
      } else {
        if (singleGroup) {
          EXPECT_ANY_THROW(aggregate->addSingleGroupRawInput(
              group, rows, args, true));
        } else {
          EXPECT_ANY_THROW(aggregate->addRawInput(
              groups.data(), rows, args, true));
        }
      }
      EXPECT_EQ(loadCount, 0);
    }

    // Strict-null decimal SUM raw and merge paths have the same rejection
    // contract.
    {
      int loadCount = 0;
      auto lazy = std::make_shared<LazyVector>(
          pool(),
          DECIMAL(18, 2),
          kSize,
          std::make_unique<facebook::velox::test::SimpleVectorLoader>(
              [&](auto rows) {
                ++loadCount;
                return makeFlatVector<int64_t>(
                    rows.back() + 1,
                    [](auto row) { return int64_t(row + 1); },
                    nullptr,
                    DECIMAL(18, 2));
              }));
      auto plans = exec::createDecimalSumPlans(
          core::AggregationNode::Step::kPartial,
          true,
          18,
          2,
          2,
          strictQuery);
      ASSERT_TRUE(plans.updateI64.active());
      HashStringAllocator allocator(pool());
      auto aggregate =
          std::make_unique<OmniSparkDecimalSumAggregate<int64_t, int64_t, 18>>(
              DECIMAL(18, 2), std::move(plans));
      aggregate->setAllocator(&allocator);
      aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
      auto stateStorage = AlignedBuffer::allocate<char>(
          kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
      auto* group = stateStorage->asMutable<char>();
      std::vector<char*> groups(kSize, group);
      std::vector<vector_size_t> indices{0};
      aggregate->initializeNewGroups(groups.data(), indices);
      std::vector<VectorPtr> args{lazy};
      SelectivityVector rows(kSize);
      if (singleGroup) {
        EXPECT_ANY_THROW(aggregate->addSingleGroupRawInput(
            group, rows, args, true));
      } else {
        EXPECT_ANY_THROW(aggregate->addRawInput(
            groups.data(), rows, args, true));
      }
      EXPECT_EQ(loadCount, 0);
    }

    {
      int loadCount = 0;
      auto lazySum = std::make_shared<LazyVector>(
          pool(),
          DECIMAL(38, 2),
          kSize,
          std::make_unique<facebook::velox::test::SimpleVectorLoader>(
              [&](auto rows) {
                ++loadCount;
                return makeFlatVector<int128_t>(
                    rows.back() + 1,
                    [](auto row) { return int128_t(row + 1); },
                    nullptr,
                    DECIMAL(38, 2));
              }));
      auto partial = makeRowVector(
          {lazySum,
           makeFlatVector<bool>(std::vector<bool>{false, false, false, false})});
      auto plans = exec::createDecimalSumPlans(
          core::AggregationNode::Step::kIntermediate,
          false,
          38,
          2,
          2,
          strictQuery);
      ASSERT_TRUE(plans.soaMerge.active());
      HashStringAllocator allocator(pool());
      auto aggregate =
          std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 38>>(
              DECIMAL(38, 2), std::move(plans));
      aggregate->setAllocator(&allocator);
      aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
      auto stateStorage = AlignedBuffer::allocate<char>(
          kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
      auto* group = stateStorage->asMutable<char>();
      std::vector<char*> groups(kSize, group);
      std::vector<vector_size_t> indices{0};
      aggregate->initializeNewGroups(groups.data(), indices);
      std::vector<VectorPtr> args{partial};
      SelectivityVector rows(kSize);
      if (singleGroup) {
        EXPECT_ANY_THROW(aggregate->addSingleGroupIntermediateResults(
            group, rows, args, true));
      } else {
        EXPECT_ANY_THROW(aggregate->addIntermediateResults(
            groups.data(), rows, args, true));
      }
      EXPECT_EQ(loadCount, 0);
    }
  }
}

TEST_F(AggregateV3IntegrationTest, dictionaryNullRowPartialMergeContract) {
  const auto sumType = DECIMAL(28, 2);
  auto baseSums = makeNullableFlatVector<int128_t>(
      std::vector<std::optional<int128_t>>{
          int128_t(100), std::nullopt, int128_t(300)},
      sumType);
  auto baseEmpty = makeNullableFlatVector<bool>(
      std::vector<std::optional<bool>>{false, false, std::nullopt});
  auto baseRow = makeRowVector({baseSums, baseEmpty});
  auto indices = makeIndices(
      std::vector<vector_size_t>{0, 1, 2, 0});
  auto outerNulls = AlignedBuffer::allocate<uint64_t>(
      bits::nwords(4), pool(), bits::kNotNull64);
  bits::setNull(outerNulls->asMutable<uint64_t>(), 1);
  auto dictionaryRow = BaseVector::wrapInDictionary(
      outerNulls, indices, 4, baseRow);
  SelectivityVector rows(4);
  DecodedVector decoded(*dictionaryRow, rows, true);
  v3::DecimalSoAMergeConstantStorage storage;
  OmniSubOpDecimalSumSoAMergeBatch batch;
  ASSERT_TRUE(v3::fillDecimalSoAMergeInput<int128_t>(
      decoded, dictionaryRow, rows, storage, batch));
  EXPECT_EQ(batch.sums.layout, OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I128);
  EXPECT_NE(batch.nulls.layout, OMNI_SUBOP_MASK_NONE);
  EXPECT_NE(batch.sum_nulls.layout, OMNI_SUBOP_MASK_NONE);
  EXPECT_EQ(
      batch.empty_flags.layout,
      OMNI_SUBOP_VALUE_DICTIONARY_BITPACKED_U8);
  EXPECT_NE(batch.empty_nulls.layout, OMNI_SUBOP_MASK_NONE);

  // Drive the same dictionary/null ROW through the real merge entry point so
  // the contract covers the kernel update, not only batch construction.
  const auto queryConfig =
      core::QueryConfig(AggregateV3IntegrationTest::config(true));
  auto plans = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      28,
      2,
      2,
      queryConfig);
  ASSERT_TRUE(plans.soaMerge.active());
  HashStringAllocator allocator(pool());
  auto aggregate =
      std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 28>>(
          DECIMAL(28, 2), std::move(plans));
  aggregate->setAllocator(&allocator);
  aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
  auto stateStorage = AlignedBuffer::allocate<char>(
      kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
  auto* group = stateStorage->asMutable<char>();
  std::vector<char*> groups(4, group);
  std::vector<vector_size_t> groupIndices{0};
  aggregate->initializeNewGroups(groups.data(), groupIndices);
  std::vector<VectorPtr> args{dictionaryRow};
  const auto before = v3::updateCallCount();
  aggregate->addIntermediateResults(groups.data(), rows, args, false);
  EXPECT_GT(v3::updateCallCount(), before);
}
TEST_F(AggregateV3IntegrationTest, allNullDecimalHasNoValueDereference) {
  constexpr vector_size_t kSize = 4;
  auto nulls = AlignedBuffer::allocate<uint64_t>(
      bits::nwords(kSize), pool(), bits::kNull64);
  auto shortDecimal = std::make_shared<FlatVector<int64_t>>(
      pool(),
      DECIMAL(18, 2),
      nulls,
      kSize,
      nullptr,
      std::vector<BufferPtr>{});
  auto longDecimal = std::make_shared<FlatVector<int128_t>>(
      pool(),
      DECIMAL(38, 2),
      nulls,
      kSize,
      nullptr,
      std::vector<BufferPtr>{});

  SelectivityVector rows(kSize);
  DecodedVector shortDecoded(*shortDecimal, rows, true);
  DecodedVector longDecoded(*longDecimal, rows, true);
  int128_t longConstant = 0;
  OmniSubOpDecimalI128Column column;
  OmniSubOpDecimalI64Column shortColumn;
  EXPECT_FALSE(v3::fillDecimalI64Column(shortDecoded, shortDecimal, shortColumn));
  EXPECT_TRUE(v3::fillDecimalI128Column(
      longDecoded, longDecimal, longConstant, column));
  EXPECT_EQ(column.layout, OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I128);

}
TEST_F(AggregateV3IntegrationTest, allNullDecimalGroupedAndSingle) {
  for (const bool longDecimal : {false, true}) {
    const auto inputType = longDecimal ? DECIMAL(38, 2) : DECIMAL(18, 2);
    const auto outputType = longDecimal ? DECIMAL(38, 2) : DECIMAL(28, 2);
    constexpr vector_size_t kSize = 4;
    auto groups = makeFlatVector<int32_t>(
        std::vector<int32_t>{0, 0, 1, 1});
    auto nulls = AlignedBuffer::allocate<uint64_t>(
        bits::nwords(kSize), pool(), bits::kNull64);
    VectorPtr values;
    if (longDecimal) {
      values = std::make_shared<FlatVector<int128_t>>(
          pool(),
          inputType,
          nulls,
          kSize,
          nullptr,
          std::vector<BufferPtr>{});
    } else {
      values = std::make_shared<FlatVector<int64_t>>(
          pool(),
          inputType,
          nulls,
          kSize,
          nullptr,
          std::vector<BufferPtr>{});
    }

    std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
    auto expectedGrouped = makeRowVector(
        {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1}),
         makeNullableFlatVector<int128_t>(
             std::vector<std::optional<int128_t>>{std::nullopt, std::nullopt},
             outputType)});
    auto expectedSingle = makeRowVector(
        {makeNullableFlatVector<int128_t>(
            std::vector<std::optional<int128_t>>{std::nullopt}, outputType)});
    const auto config = AggregateV3IntegrationTest::config(true);
    testAggregations(
        data, {"c0"}, {"spark_sum(c1)"}, {expectedGrouped}, config);
    testAggregations(data, {}, {"spark_sum(c1)"}, {expectedSingle}, config);
  }
}

TEST_F(AggregateV3IntegrationTest, constantAndDictionaryShapes) {
  constexpr vector_size_t kSize = 6;
  auto groups = makeFlatVector<int32_t>(
      std::vector<int32_t>{0, 0, 1, 1, 2, 2});
  auto constantValues = makeConstant<int64_t>(5, kSize);
  std::vector<RowVectorPtr> constantData{
      makeRowVector({groups, constantValues})};
  auto constantExpected = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{10, 10, 10}),
       makeFlatVector<int64_t>(std::vector<int64_t>{5, 5, 5}),
       makeFlatVector<int64_t>(std::vector<int64_t>{2, 2, 2})});
  auto config = AggregateV3IntegrationTest::config(true);
  testAggregations(
      constantData,
      {"c0"},
      {"spark_sum(c1)", "spark_min(c1)", "spark_count(c1)"},
      {constantExpected},
      config);

  auto baseValues = makeNullableFlatVector<int64_t>(
      std::vector<std::optional<int64_t>>{1, std::nullopt, 3, 4});
  auto indices = makeIndices(
      std::vector<vector_size_t>{0, 1, 2, 3, 0, 2});
  auto dictionaryValues = BaseVector::wrapInDictionary(
      nullptr, indices, kSize, baseValues);
  std::vector<RowVectorPtr> dictionaryData{
      makeRowVector({groups, dictionaryValues})};
  auto dictionaryExpected = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{1, 7, 4}),
       makeFlatVector<int64_t>(std::vector<int64_t>{1, 3, 1}),
       makeFlatVector<int64_t>(std::vector<int64_t>{1, 2, 2})});
  v3::resetScratchBytesMaterialized();
  v3::resetUpdateCallCount();
  testAggregations(
      dictionaryData,
      {"c0"},
      {"spark_sum(c1)", "spark_min(c1)", "spark_count(c1)"},
      {dictionaryExpected},
      config);

  const auto inputType = DECIMAL(18, 2);
  const auto outputType = DECIMAL(28, 2);
  auto constantDecimal = makeConstant<int64_t>(5, kSize, inputType);
  std::vector<RowVectorPtr> constantDecimalData{
      makeRowVector({groups, constantDecimal})};
  auto constantDecimalExpected = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
       makeFlatVector<int128_t>(
           std::vector<int128_t>{10, 10, 10}, outputType)});
  testAggregations(
      constantDecimalData,
      {"c0"},
      {"spark_sum(c1)"},
      {constantDecimalExpected},
      config);
}
TEST_F(AggregateV3IntegrationTest, decimalRescaleAndPlanMatrix) {
  const auto inputType = DECIMAL(10, 2);
  auto i64Values = makeFlatVector<int64_t>(
      std::vector<int64_t>{123, -45}, inputType);
  SelectivityVector rows(2);
  DecodedVector i64Decoded(*i64Values, rows, true);
  std::vector<OmniSubOpDecimalValueI128> scratch;
  OmniSubOpDecimalI128Column upscaled;
  ASSERT_TRUE(v3::fillRescaledDecimalI128Column<int64_t>(
      i64Decoded, i64Values, 2, 4, scratch, upscaled));
  ASSERT_EQ(upscaled.value_count, 2);
  EXPECT_EQ(
      HugeInt::build(
          upscaled.values[0].high, upscaled.values[0].low),
      int128_t(12300));
  EXPECT_EQ(
      HugeInt::build(
          upscaled.values[1].high, upscaled.values[1].low),
      int128_t(-4500));

  auto i128Values = makeFlatVector<int128_t>(
      std::vector<int128_t>{12345, -12345}, DECIMAL(20, 4));
  DecodedVector i128Decoded(*i128Values, rows, true);
  OmniSubOpDecimalI128Column downscaled;
  ASSERT_TRUE(v3::fillRescaledDecimalI128Column<int128_t>(
      i128Decoded, i128Values, 4, 2, scratch, downscaled));
  EXPECT_EQ(
      HugeInt::build(
          downscaled.values[0].high, downscaled.values[0].low),
      int128_t(123));
  EXPECT_EQ(
      HugeInt::build(
          downscaled.values[1].high, downscaled.values[1].low),
      int128_t(-123));

  core::QueryConfig queryConfig(config(true));
  auto shortToLongScaled = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kPartial,
      true,
      28,
      2,
      4,
      queryConfig);
  EXPECT_EQ(shortToLongScaled.scaleDelta, 2);
  EXPECT_TRUE(shortToLongScaled.updateI128.active());
  EXPECT_FALSE(shortToLongScaled.updateI64.active());

  auto longToShortAggregate =
      std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int64_t, 18>>(
          DECIMAL(18, 2), exec::AggregateV3DecimalSumPlans{});
  EXPECT_NE(longToShortAggregate, nullptr);
}

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
TEST_F(AggregateV3IntegrationTest, providerSuccessWithNullPlanOrEntryFailsClosed) {
  ScopedAggregateV3TestHooks hooks;
  const auto queryConfig =
      core::QueryConfig(AggregateV3IntegrationTest::config(true));
  const auto verifyRejected =
      [&](exec::aggregateV3TestHooks::AggregateV3TestCreatorResult result) {
    SCOPED_TRACE(static_cast<int>(result));
    exec::aggregateV3TestHooks::setAggregateV3CreatorResult(
        exec::aggregateV3TestHooks::AggregateV3TestCreator::SumUpdate, result);
    bool rejected = false;
    try {
      exec::createSumI64Plans(
          core::AggregationNode::Step::kPartial, queryConfig);
    } catch (const std::exception& error) {
      rejected = true;
      EXPECT_NE(
          std::string(error.what()).find("returned success with a null"),
          std::string::npos);
    }
    EXPECT_TRUE(rejected);
    exec::aggregateV3TestHooks::resetAggregateV3TestHooks();
  };

  verifyRejected(
      exec::aggregateV3TestHooks::AggregateV3TestCreatorResult::
          ReturnOkWithNullPlan);
  verifyRejected(
      exec::aggregateV3TestHooks::AggregateV3TestCreatorResult::
          ReturnOkWithNullEntry);

  auto plans = exec::createSumI64Plans(
      core::AggregationNode::Step::kPartial, queryConfig);
  EXPECT_TRUE(plans.active());
}

TEST_F(AggregateV3IntegrationTest, strictPolicyMissingPlanCreatorsReject) {
  ScopedAggregateV3TestHooks hooks;
  auto checkedConfig = AggregateV3IntegrationTest::config(true);
  checkedConfig["omni_subop.sum_i64.overflow_policy"] = "checked";
  core::QueryConfig checkedQuery(checkedConfig);

  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::SumUpdate, true);
  EXPECT_ANY_THROW(exec::createSumI64Plans(
      core::AggregationNode::Step::kPartial, checkedQuery));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::SumMerge, true);
  EXPECT_ANY_THROW(exec::createSumI64Plans(
      core::AggregationNode::Step::kFinal, checkedQuery));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::SumExtract, true);
  EXPECT_ANY_THROW(exec::createSumI64Plans(
      core::AggregationNode::Step::kPartial, checkedQuery));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  auto strictConfig = AggregateV3IntegrationTest::config(true);
  strictConfig["omni_subop.decimal_sum.overflow_policy"] = "strict_null";
  core::QueryConfig strictQuery(strictConfig);
  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::DecimalSoAMerge, true);
  EXPECT_ANY_THROW(exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      38,
      2,
      2,
      strictQuery));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::DecimalPartialExtract, true);
  EXPECT_ANY_THROW(exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      38,
      2,
      2,
      strictQuery));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::DecimalExtract, true);
  EXPECT_ANY_THROW(exec::createDecimalSumPlans(
      core::AggregationNode::Step::kFinal,
      false,
      38,
      2,
      2,
      strictQuery));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  core::QueryConfig wrapQuery(AggregateV3IntegrationTest::config(true));
  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::SumUpdate, true);
  auto wrapSumPlans = exec::createSumI64Plans(
      core::AggregationNode::Step::kPartial, wrapQuery);
  EXPECT_FALSE(wrapSumPlans.active());
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  exec::aggregateV3TestHooks::setMissingAggregateV3Creator(
      exec::aggregateV3TestHooks::AggregateV3TestCreator::DecimalSoAMerge, true);
  auto wrapDecimalPlans = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      38,
      2,
      2,
      wrapQuery);
  EXPECT_FALSE(wrapDecimalPlans.activeForInput(false));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  // Phase binding is deliberate: AggregateInfo maps intermediate phases to
  // kPartial, so both the raw update and merge handles must remain bound.
  auto checkedBoth = exec::createSumI64Plans(
      core::AggregationNode::Step::kPartial, checkedQuery);
  EXPECT_TRUE(checkedBoth.update.active());
  EXPECT_TRUE(checkedBoth.merge.active());
  EXPECT_TRUE(checkedBoth.extract.active());

  auto strictBoth = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kPartial,
      true,
      18,
      2,
      2,
      strictQuery);
  EXPECT_TRUE(strictBoth.updateI64.active());
  EXPECT_TRUE(strictBoth.soaMerge.active());
  EXPECT_TRUE(strictBoth.partialExtract.active());
  EXPECT_TRUE(strictBoth.extract.active());
}
#endif

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
TEST_F(AggregateV3IntegrationTest, checkedSumPolicyRejectsRuntimeEntryFaults) {
  ScopedAggregateV3TestHooks hooks;
  auto checkedConfig = AggregateV3IntegrationTest::config(true);
  checkedConfig["omni_subop.sum_i64.overflow_policy"] = "checked";
  core::QueryConfig checkedQuery(checkedConfig);

  for (const int32_t status :
       {OMNI_SUBOP_AGG_INVALID_BATCH,
        OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE}) {
    exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
        exec::aggregateV3TestHooks::AggregateV3TestEntry::SumUpdate, true, status);
    HashStringAllocator allocator(pool());
    auto aggregate = createLazyTestAggregate(
        "spark_sum", BIGINT(), BIGINT(), checkedQuery, allocator);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    std::vector<VectorPtr> args{
        makeFlatVector<int64_t>(std::vector<int64_t>{1, 2})};
    EXPECT_ANY_THROW(aggregate->addRawInput(
        groups.data(), SelectivityVector(2), args, false));
    exec::aggregateV3TestHooks::resetAggregateV3TestHooks();
  }

  exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
      exec::aggregateV3TestHooks::AggregateV3TestEntry::SumExtract,
      true,
      OMNI_SUBOP_AGG_INVALID_BATCH);
  {
    HashStringAllocator allocator(pool());
    auto aggregate = createLazyTestAggregate(
        "spark_sum", BIGINT(), BIGINT(), checkedQuery, allocator);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups{group};
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    VectorPtr result = BaseVector::create(BIGINT(), 1, pool());
    EXPECT_ANY_THROW(aggregate->extractValues(groups.data(), 1, &result));
  }
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  // The ordinary wrap policy still permits native fallback.
  exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
      exec::aggregateV3TestHooks::AggregateV3TestEntry::SumUpdate,
      true,
      OMNI_SUBOP_AGG_INVALID_BATCH);
  core::QueryConfig wrapQuery(AggregateV3IntegrationTest::config(true));
  HashStringAllocator fallbackAllocator(pool());
  auto fallbackAggregate = createLazyTestAggregate(
      "spark_sum", BIGINT(), BIGINT(), wrapQuery, fallbackAllocator);
  auto fallbackStorage = AlignedBuffer::allocate<char>(
      kLazyTestStateOffset + fallbackAggregate->accumulatorFixedWidthSize(),
      pool());
  auto* fallbackGroup = fallbackStorage->asMutable<char>();
  std::vector<char*> fallbackGroups(2, fallbackGroup);
  std::vector<vector_size_t> fallbackIndices{0};
  fallbackAggregate->initializeNewGroups(
      fallbackGroups.data(), fallbackIndices);
  std::vector<VectorPtr> fallbackArgs{
      makeFlatVector<int64_t>(std::vector<int64_t>{1, 2})};
  EXPECT_NO_THROW(fallbackAggregate->addRawInput(
      fallbackGroups.data(), SelectivityVector(2), fallbackArgs, false));
}
#endif

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
TEST_F(AggregateV3IntegrationTest, strictDecimalPolicyRejectsRuntimeEntryFaults) {
  ScopedAggregateV3TestHooks hooks;
  auto strictConfig = AggregateV3IntegrationTest::config(true);
  strictConfig["omni_subop.decimal_sum.overflow_policy"] = "strict_null";
  core::QueryConfig strictQuery(strictConfig);
  auto partial = makeRowVector(
      {makeFlatVector<int128_t>(
           std::vector<int128_t>{1, 2}, DECIMAL(38, 2)),
       makeFlatVector<bool>(std::vector<bool>{false, false})});
  std::vector<VectorPtr> partialArgs{partial};

  for (const int32_t status :
       {OMNI_SUBOP_AGG_INVALID_BATCH,
        OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE}) {
    exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
        exec::aggregateV3TestHooks::AggregateV3TestEntry::DecimalSoAMerge, true, status);
    auto plans = exec::createDecimalSumPlans(
        core::AggregationNode::Step::kIntermediate,
        false,
        38,
        2,
        2,
        strictQuery);
    ASSERT_TRUE(plans.soaMerge.active());
    HashStringAllocator allocator(pool());
    auto aggregate =
        std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 38>>(
            DECIMAL(38, 2), std::move(plans));
    aggregate->setAllocator(&allocator);
    aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    EXPECT_ANY_THROW(aggregate->addIntermediateResults(
        groups.data(), SelectivityVector(2), partialArgs, false));
    exec::aggregateV3TestHooks::resetAggregateV3TestHooks();
  }

  exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
      exec::aggregateV3TestHooks::AggregateV3TestEntry::DecimalPartialExtract,
      true,
      OMNI_SUBOP_AGG_INVALID_BATCH);
  {
    auto plans = exec::createDecimalSumPlans(
        core::AggregationNode::Step::kIntermediate,
        false,
        38,
        2,
        2,
        strictQuery);
    ASSERT_TRUE(plans.partialExtract.active());
    HashStringAllocator allocator(pool());
    auto aggregate =
        std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 38>>(
            DECIMAL(38, 2), std::move(plans));
    aggregate->setAllocator(&allocator);
    aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups{group};
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    VectorPtr result = BaseVector::create(
        ROW({{"sum", DECIMAL(38, 2)}, {"isEmpty", BOOLEAN()}}), 1, pool());
    EXPECT_ANY_THROW(aggregate->extractAccumulators(
        groups.data(), 1, &result));
  }
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
      exec::aggregateV3TestHooks::AggregateV3TestEntry::DecimalUpdateI64,
      true,
      OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE);
  {
    auto plans = exec::createDecimalSumPlans(
        core::AggregationNode::Step::kPartial,
        true,
        18,
        2,
        2,
        strictQuery);
    ASSERT_TRUE(plans.updateI64.active());
    HashStringAllocator allocator(pool());
    auto aggregate =
        std::make_unique<OmniSparkDecimalSumAggregate<int64_t, int64_t, 18>>(
            DECIMAL(18, 2), std::move(plans));
    aggregate->setAllocator(&allocator);
    aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    std::vector<VectorPtr> args{makeFlatVector<int64_t>(
        std::vector<int64_t>{1, 2}, DECIMAL(18, 2))};
    EXPECT_ANY_THROW(aggregate->addRawInput(
        groups.data(), SelectivityVector(2), args, false));
  }
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();

  // The default wrap_track policy still permits native fallback.
  exec::aggregateV3TestHooks::setAggregateV3EntryStatus(
      exec::aggregateV3TestHooks::AggregateV3TestEntry::DecimalSoAMerge,
      true,
      OMNI_SUBOP_AGG_INVALID_BATCH);
  core::QueryConfig wrapQuery(AggregateV3IntegrationTest::config(true));
  auto wrapPlans = exec::createDecimalSumPlans(
      core::AggregationNode::Step::kIntermediate,
      false,
      38,
      2,
      2,
      wrapQuery);
  ASSERT_TRUE(wrapPlans.soaMerge.active());
  HashStringAllocator fallbackAllocator(pool());
  auto fallbackAggregate =
      std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 38>>(
          DECIMAL(38, 2), std::move(wrapPlans));
  fallbackAggregate->setAllocator(&fallbackAllocator);
  fallbackAggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
  auto fallbackStorage = AlignedBuffer::allocate<char>(
      kLazyTestStateOffset + fallbackAggregate->accumulatorFixedWidthSize(),
      pool());
  auto* fallbackGroup = fallbackStorage->asMutable<char>();
  std::vector<char*> fallbackGroups(2, fallbackGroup);
  std::vector<vector_size_t> fallbackIndices{0};
  fallbackAggregate->initializeNewGroups(
      fallbackGroups.data(), fallbackIndices);
  EXPECT_NO_THROW(fallbackAggregate->addIntermediateResults(
      fallbackGroups.data(), SelectivityVector(2), partialArgs, false));
  exec::aggregateV3TestHooks::resetAggregateV3TestHooks();
}
#endif

TEST_F(AggregateV3IntegrationTest, checkedSumAndStrictDecimalPolicies) {
  auto checkedConfig = AggregateV3IntegrationTest::config(true);
  checkedConfig["omni_subop.sum_i64.overflow_policy"] = "checked";
  core::QueryConfig checkedQuery(checkedConfig);
  auto checkedValues =
      makeFlatVector<int64_t>(std::vector<int64_t>{1, 2});
  for (const bool singleGroup : {false, true}) {
    HashStringAllocator allocator(pool());
    auto aggregate = createLazyTestAggregate(
        "spark_sum", BIGINT(), BIGINT(), checkedQuery, allocator);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    std::vector<VectorPtr> args{checkedValues};
    if (singleGroup) {
      aggregate->addSingleGroupRawInput(
          group, SelectivityVector(2), args, false);
    } else {
      aggregate->addRawInput(
          groups.data(), SelectivityVector(2), args, false);
    }
    VectorPtr result = BaseVector::create(BIGINT(), 1, pool());
    aggregate->extractValues(groups.data(), 1, &result);
    EXPECT_FALSE(result->isNullAt(0));
    EXPECT_EQ(result->as<FlatVector<int64_t>>()->valueAt(0), 3);
  }

  auto overflowValues = makeFlatVector<int64_t>(
      std::vector<int64_t>{std::numeric_limits<int64_t>::max(), 1});
  {
    HashStringAllocator allocator(pool());
    auto aggregate = createLazyTestAggregate(
        "spark_sum", BIGINT(), BIGINT(), checkedQuery, allocator);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    std::vector<VectorPtr> args{overflowValues};
    EXPECT_ANY_THROW(aggregate->addRawInput(
        groups.data(), SelectivityVector(2), args, false));
  }

  auto strictConfig = AggregateV3IntegrationTest::config(true);
  strictConfig["omni_subop.decimal_sum.overflow_policy"] = "strict_null";
  core::QueryConfig strictQuery(strictConfig);

  // A valid strict-null decimal SUM still executes through v3.
  auto decimalValues = makeFlatVector<int64_t>(
      std::vector<int64_t>{1, 2}, DECIMAL(18, 2));
  for (const bool singleGroup : {false, true}) {
    auto plans = exec::createDecimalSumPlans(
        core::AggregationNode::Step::kPartial,
        true,
        28,
        2,
        2,
        strictQuery);
    ASSERT_TRUE(plans.updateI64.active());
    HashStringAllocator allocator(pool());
    auto aggregate =
        std::make_unique<OmniSparkDecimalSumAggregate<int64_t, int128_t, 28>>(
            DECIMAL(28, 2), std::move(plans));
    aggregate->setAllocator(&allocator);
    aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    std::vector<VectorPtr> args{decimalValues};
    if (singleGroup) {
      aggregate->addSingleGroupRawInput(
          group, SelectivityVector(2), args, false);
    } else {
      aggregate->addRawInput(
          groups.data(), SelectivityVector(2), args, false);
    }
    VectorPtr result = BaseVector::create(DECIMAL(28, 2), 1, pool());
    aggregate->extractValues(groups.data(), 1, &result);
    EXPECT_FALSE(result->isNullAt(0));
    EXPECT_EQ(result->as<FlatVector<int128_t>>()->valueAt(0), int128_t(3));
  }

  auto decimalPartial = makeRowVector(
      {makeFlatVector<int128_t>(
           std::vector<int128_t>{1, 2}, DECIMAL(38, 2)),
       makeFlatVector<bool>(std::vector<bool>{false, false})});
  for (const bool singleGroup : {false, true}) {
    auto plans = exec::createDecimalSumPlans(
        core::AggregationNode::Step::kIntermediate,
        false,
        38,
        2,
        2,
        strictQuery);
    ASSERT_TRUE(plans.soaMerge.active());
    HashStringAllocator allocator(pool());
    auto aggregate =
        std::make_unique<OmniSparkDecimalSumAggregate<int128_t, int128_t, 38>>(
            DECIMAL(38, 2), std::move(plans));
    aggregate->setAllocator(&allocator);
    aggregate->setOffsets(kLazyTestStateOffset, 0, 1, 1, 1, 0);
    auto stateStorage = AlignedBuffer::allocate<char>(
        kLazyTestStateOffset + aggregate->accumulatorFixedWidthSize(), pool());
    auto* group = stateStorage->asMutable<char>();
    std::vector<char*> groups(2, group);
    std::vector<vector_size_t> indices{0};
    aggregate->initializeNewGroups(groups.data(), indices);
    std::vector<VectorPtr> args{decimalPartial};
    if (singleGroup) {
      aggregate->addSingleGroupIntermediateResults(
          group, SelectivityVector(2), args, false);
    } else {
      aggregate->addIntermediateResults(
          groups.data(), SelectivityVector(2), args, false);
    }
    VectorPtr result = BaseVector::create(DECIMAL(38, 2), 1, pool());
    aggregate->extractValues(groups.data(), 1, &result);
    EXPECT_FALSE(result->isNullAt(0));
    EXPECT_EQ(result->as<FlatVector<int128_t>>()->valueAt(0), int128_t(3));
  }
}

TEST_F(AggregateV3IntegrationTest, nativeI128AndBitpackedLayoutContract) {
  const auto decimalType = DECIMAL(38, 2);
  std::vector<int128_t> nativeValues{
      int128_t(11), int128_t(-22), int128_t(33), int128_t(44)};
  auto nativeVector = makeFlatVector<int128_t>(nativeValues, decimalType);
  SelectivityVector rows(4);
  DecodedVector decoded(*nativeVector, rows, true);
  int128_t constantStorage = 0;
  OmniSubOpDecimalI128Column nativeColumn;
  ASSERT_TRUE(v3::fillDecimalI128Column(
      decoded, nativeVector, constantStorage, nativeColumn));
  EXPECT_EQ(nativeColumn.layout, OMNI_SUBOP_VALUE_FLAT_NATIVE_I128);
  EXPECT_EQ(nativeColumn.value_count, 4);
  EXPECT_EQ(nativeColumn.reserved, 0);
  EXPECT_EQ(
      reinterpret_cast<const int128_t*>(nativeColumn.values)[2],
      int128_t(33));

  auto nativeIndices = makeIndices(
      std::vector<vector_size_t>{2, 0, 3});
  auto nativeDictionary = BaseVector::wrapInDictionary(
      nullptr, nativeIndices, 3, nativeVector);
  SelectivityVector dictionaryRows(3);
  DecodedVector nativeDictionaryDecoded(
      *nativeDictionary, dictionaryRows, true);
  ASSERT_TRUE(v3::fillDecimalI128Column(
      nativeDictionaryDecoded,
      nativeDictionary,
      constantStorage,
      nativeColumn));
  EXPECT_EQ(
      nativeColumn.layout, OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I128);
  EXPECT_EQ(nativeColumn.dictionary_count, 3);
  EXPECT_EQ(nativeColumn.reserved, 0);
  EXPECT_EQ(
      reinterpret_cast<const int128_t*>(nativeColumn.values)[
          nativeColumn.dictionary[1]],
      int128_t(11));

  auto nativeConstant =
      makeConstant<int128_t>(int128_t(77), 5, decimalType);
  SelectivityVector constantRows(5);
  DecodedVector nativeConstantDecoded(
      *nativeConstant, constantRows, true);
  ASSERT_TRUE(v3::fillDecimalI128Column(
      nativeConstantDecoded,
      nativeConstant,
      constantStorage,
      nativeColumn));
  EXPECT_EQ(nativeColumn.layout, OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I128);
  EXPECT_EQ(
      reinterpret_cast<const int128_t*>(nativeColumn.values)[0],
      int128_t(77));

  const auto shortDecimalType = DECIMAL(8, 2);
  auto i64Vector = makeFlatVector<int64_t>(
      std::vector<int64_t>{11, -22, 33}, shortDecimalType);
  SelectivityVector i64Rows(3);
  DecodedVector i64Decoded(*i64Vector, i64Rows, true);
  int64_t i64ConstantStorage = 0;
  OmniSubOpDecimalI128Column i64Column;
  ASSERT_TRUE(v3::fillDecimalI64AsNativeSumColumn(
      i64Decoded, i64Vector, i64ConstantStorage, i64Column));
  EXPECT_EQ(i64Column.layout, OMNI_SUBOP_VALUE_FLAT_NATIVE_I64);
  EXPECT_EQ(i64Column.value_count, 3);
  EXPECT_EQ(i64Column.reserved, 0);
  EXPECT_EQ(
      reinterpret_cast<const int64_t*>(i64Column.values)[1], int64_t(-22));

  auto i64Indices = makeIndices(std::vector<vector_size_t>{2, 0});
  auto i64Dictionary = BaseVector::wrapInDictionary(
      nullptr, i64Indices, 2, i64Vector);
  SelectivityVector i64DictionaryRows(2);
  DecodedVector i64DictionaryDecoded(
      *i64Dictionary, i64DictionaryRows, true);
  ASSERT_TRUE(v3::fillDecimalI64AsNativeSumColumn(
      i64DictionaryDecoded,
      i64Dictionary,
      i64ConstantStorage,
      i64Column));
  EXPECT_EQ(
      i64Column.layout, OMNI_SUBOP_VALUE_DICTIONARY_NATIVE_I64);

  auto i64ConstantValue =
      makeConstant<int64_t>(int64_t(-9), 4, shortDecimalType);
  SelectivityVector i64ConstantRows(4);
  DecodedVector i64ConstantDecoded(
      *i64ConstantValue, i64ConstantRows, true);
  ASSERT_TRUE(v3::fillDecimalI64AsNativeSumColumn(
      i64ConstantDecoded,
      i64ConstantValue,
      i64ConstantStorage,
      i64Column));
  EXPECT_EQ(i64Column.layout, OMNI_SUBOP_VALUE_CONSTANT_NATIVE_I64);
  EXPECT_EQ(
      reinterpret_cast<const int64_t*>(i64Column.values)[0], int64_t(-9));
  auto boolVector = makeFlatVector<bool>(
      std::vector<bool>{true, false, true, true, false, false, true, false});
  auto* boolFlat = boolVector->asUnchecked<FlatVector<bool>>();
  SelectivityVector boolRows(8);
  DecodedVector boolDecoded(*boolVector, boolRows, true);
  uint8_t boolConstant = 0;
  OmniSubOpU8Column boolColumn;
  ASSERT_TRUE(v3::fillBitpackedU8Column(
      boolDecoded, boolVector, boolConstant, boolColumn));
  EXPECT_EQ(boolColumn.layout, OMNI_SUBOP_VALUE_FLAT_BITPACKED_U8);
  EXPECT_EQ(boolColumn.value_count, 8);
  EXPECT_EQ(boolColumn.reserved, 0);
  EXPECT_EQ(
      boolColumn.values,
      reinterpret_cast<const uint8_t*>(
          boolFlat->rawValues<uint64_t>()));
  EXPECT_TRUE(bits::isBitSet(boolColumn.values, 0));
  EXPECT_FALSE(bits::isBitSet(boolColumn.values, 1));
  EXPECT_TRUE(bits::isBitSet(boolColumn.values, 6));

  auto slicedBool = boolVector->slice(3, 4);
  SelectivityVector slicedRows(4);
  DecodedVector slicedDecoded(*slicedBool, slicedRows, true);
  ASSERT_TRUE(v3::fillBitpackedU8Column(
      slicedDecoded, slicedBool, boolConstant, boolColumn));
  EXPECT_EQ(boolColumn.layout, OMNI_SUBOP_VALUE_FLAT_BITPACKED_U8);
  EXPECT_EQ(boolColumn.reserved, 0);
  EXPECT_EQ(boolColumn.values[0] & 0x0f, 0x09);

  auto boolIndices = makeIndices(
      std::vector<vector_size_t>{2, 4, 6});
  auto boolDictionary = BaseVector::wrapInDictionary(
      nullptr, boolIndices, 3, boolVector);
  SelectivityVector boolDictionaryRows(3);
  DecodedVector boolDictionaryDecoded(
      *boolDictionary, boolDictionaryRows, true);
  ASSERT_TRUE(v3::fillBitpackedU8Column(
      boolDictionaryDecoded,
      boolDictionary,
      boolConstant,
      boolColumn));
  EXPECT_EQ(
      boolColumn.layout, OMNI_SUBOP_VALUE_DICTIONARY_BITPACKED_U8);
  EXPECT_EQ(boolColumn.reserved, 0);
  EXPECT_EQ(boolColumn.dictionary_count, 3);
  EXPECT_TRUE(bits::isBitSet(
      boolColumn.values, boolColumn.dictionary[0]));
  EXPECT_FALSE(bits::isBitSet(
      boolColumn.values, boolColumn.dictionary[1]));
  EXPECT_TRUE(bits::isBitSet(
      boolColumn.values, boolColumn.dictionary[2]));
}

TEST_F(AggregateV3IntegrationTest, nativeDecimal128PathsUseNoRowScratch) {
  for (const bool shortDecimal : {true, false}) {
    const auto inputType = shortDecimal ? DECIMAL(18, 2) : DECIMAL(38, 2);
    const auto outputType = shortDecimal ? DECIMAL(28, 2) : DECIMAL(38, 2);
    auto groups = makeFlatVector<int32_t>(
        std::vector<int32_t>{0, 0, 1, 1, 2, 2});
    VectorPtr values;
    if (shortDecimal) {
      values = makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{
              100, -50, std::nullopt, 25, 7, -7},
          inputType);
    } else {
      values = makeNullableFlatVector<int128_t>(
          std::vector<std::optional<int128_t>>{
              int128_t(100),
              int128_t(-50),
              std::nullopt,
              int128_t(25),
              int128_t(7),
              int128_t(-7)},
          inputType);
    }
    std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
    auto expectedGrouped = makeRowVector(
        {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
         makeNullableFlatVector<int128_t>(
             std::vector<std::optional<int128_t>>{
                 int128_t(50), int128_t(25), int128_t(0)},
             outputType)});
    auto expectedSingle = makeRowVector(
        {makeNullableFlatVector<int128_t>(
            std::vector<std::optional<int128_t>>{int128_t(75)}, outputType)});
    const auto config = AggregateV3IntegrationTest::config(true);
    v3::resetScratchBytesMaterialized();
    v3::resetUpdateCallCount();
    testAggregations(
        data, {"c0"}, {"spark_sum(c1)"}, {expectedGrouped}, config);
    testAggregations(data, {}, {"spark_sum(c1)"}, {expectedSingle}, config);
    EXPECT_EQ(v3::scratchBytesMaterialized(), 0)
        << "shortDecimal=" << shortDecimal;
    EXPECT_GT(v3::updateCallCount(), 0);
  }
}

TEST_F(AggregateV3IntegrationTest, nativeDecimal128ConstantAndDictionary) {
  const auto inputType = DECIMAL(38, 2);
  const auto outputType = DECIMAL(38, 2);
  auto groups = makeFlatVector<int32_t>(
      std::vector<int32_t>{0, 0, 1, 1, 2, 2});
  auto constantValues = makeConstant<int128_t>(int128_t(50), 6, inputType);
  std::vector<RowVectorPtr> constantData{
      makeRowVector({groups, constantValues})};
  auto constantExpected = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
       makeFlatVector<int128_t>(
           std::vector<int128_t>{100, 100, 100}, outputType)});
  const auto config = AggregateV3IntegrationTest::config(true);
  v3::resetScratchBytesMaterialized();
  v3::resetUpdateCallCount();
  testAggregations(
      constantData, {"c0"}, {"spark_sum(c1)"}, {constantExpected}, config);
  EXPECT_EQ(v3::scratchBytesMaterialized(), 0);
  EXPECT_GT(v3::updateCallCount(), 0);

  auto baseValues = makeNullableFlatVector<int128_t>(
      std::vector<std::optional<int128_t>>{
          int128_t(10), std::nullopt, int128_t(30), int128_t(40)},
      inputType);
  auto indices = makeIndices(
      std::vector<vector_size_t>{0, 1, 2, 3, 0, 2});
  auto dictionaryValues = BaseVector::wrapInDictionary(
      nullptr, indices, 6, baseValues);
  std::vector<RowVectorPtr> dictionaryData{
      makeRowVector({groups, dictionaryValues})};
  auto dictionaryExpected = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
       makeFlatVector<int128_t>(
           std::vector<int128_t>{10, 70, 40}, outputType)});
  v3::resetScratchBytesMaterialized();
  v3::resetUpdateCallCount();
  testAggregations(
      dictionaryData, {"c0"}, {"spark_sum(c1)"}, {dictionaryExpected}, config);
  EXPECT_EQ(v3::scratchBytesMaterialized(), 0);
  EXPECT_GT(v3::updateCallCount(), 0);
}
TEST_F(AggregateV3IntegrationTest, shortDecimalShortOutputSoAMergeUsesNoScratch) {
  // Reachable TSumType=int64 path: DECIMAL(8,2) input produces DECIMAL(18,2)
  // short-decimal intermediate sums consumed by the SoA merge kernel.
  const auto inputType = DECIMAL(8, 2);
  const auto outputType = DECIMAL(18, 2);
  auto groups = makeFlatVector<int32_t>(
      std::vector<int32_t>{0, 0, 1, 1, 2, 2});
  auto values = makeNullableFlatVector<int64_t>(
      std::vector<std::optional<int64_t>>{
          10, -5, std::nullopt, 7, 1, -1},
      inputType);
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  auto expectedGrouped = makeRowVector(
      {makeFlatVector<int32_t>(std::vector<int32_t>{0, 1, 2}),
       makeFlatVector<int64_t>(std::vector<int64_t>{5, 7, 0}, outputType)});
  auto expectedSingle = makeRowVector(
      {makeFlatVector<int64_t>(std::vector<int64_t>{12}, outputType)});
  const auto config = AggregateV3IntegrationTest::config(true);
  v3::resetScratchBytesMaterialized();
  v3::resetUpdateCallCount();
  testAggregations(
      data, {"c0"}, {"spark_sum(c1)"}, {expectedGrouped}, config);
  testAggregations(data, {}, {"spark_sum(c1)"}, {expectedSingle}, config);
  EXPECT_EQ(v3::scratchBytesMaterialized(), 0);
  EXPECT_GT(v3::updateCallCount(), 0);
}
} // namespace facebook::velox::functions::aggregate::sparksql::test

#endif // VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
