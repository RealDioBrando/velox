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

#include <atomic>

#include "kernel/sum_batch.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/type/DecimalUtil.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/Register.h"

using namespace facebook::velox::exec::test;
using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

constexpr const char* kKernelConfig = "omni_subop.sum_enabled";
constexpr const char* kSumBeforeAdapter =
    "facebook::velox::functions::aggregate::sparksql::SumAggregate::beforeAdapter";
constexpr const char* kSumAfterAdapter =
    "facebook::velox::functions::aggregate::sparksql::SumAggregate::afterAdapter";
constexpr const char* kDecimalBeforeAdapter =
    "facebook::velox::functions::aggregate::sparksql::OmniSparkDecimalSumAggregate::beforeAdapter";
constexpr const char* kDecimalAfterAdapter =
    "facebook::velox::functions::aggregate::sparksql::OmniSparkDecimalSumAggregate::afterAdapter";

class SumAggregateIntegrationTest : public AggregationTestBase {
 protected:
  void SetUp() override {
    common::testutil::TestValue::enable();
    AggregationTestBase::SetUp();
    registerAggregateFunctions("spark_", true);
  }

  void TearDown() override {
    common::testutil::TestValue::disable();
    AggregationTestBase::TearDown();
  }

  void testBothPaths(
      const std::vector<RowVectorPtr>& data,
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::string& duckDbSql) {
    for (const auto* enabled : {"false", "true"}) {
      SCOPED_TRACE(std::string(kKernelConfig) + "=" + enabled);
      testAggregations(
          data,
          groupingKeys,
          aggregates,
          duckDbSql,
          {{kKernelConfig, enabled}});
    }
  }
};

TEST_F(SumAggregateIntegrationTest, int64RawAndPartialMerge) {
  constexpr vector_size_t kRows = 32;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 4); });
  auto values = makeNullableFlatVector<int64_t>(
      {0,
       1,
       std::nullopt,
       3,
       4,
       std::nullopt,
       6,
       7,
       8,
       std::nullopt,
       10,
       11,
       12,
       13,
       std::nullopt,
       15,
       16,
       17,
       18,
       std::nullopt,
       20,
       21,
       22,
       23,
       std::nullopt,
       25,
       26,
       27,
       28,
       29,
       std::nullopt,
       31});
  auto dictionaryBase =
      makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4});
  auto dictionary = BaseVector::wrapInDictionary(
      nullptr,
      makeIndices(
          kRows, [](auto row) { return static_cast<vector_size_t>(row % 4); }),
      kRows,
      dictionaryBase);
  auto constant =
      BaseVector::createConstant(BIGINT(), int64_t(9), kRows, pool());
  auto nullConstant = BaseVector::createNullConstant(BIGINT(), kRows, pool());
  std::vector<RowVectorPtr> data{
      makeRowVector({groups, values, dictionary, constant, nullConstant})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_sum(c1)",
       "spark_sum(c2)",
       "spark_sum(c3)",
       "spark_sum(c4)"},
      "SELECT c0, sum(c1), sum(c2), sum(c3), sum(c4) "
      "FROM tmp GROUP BY c0");

  testBothPaths(
      data,
      {},
      {"spark_sum(c1)", "spark_sum(c2)", "spark_sum(c3)", "spark_sum(c4)"},
      "SELECT sum(c1), sum(c2), sum(c3), sum(c4) FROM tmp");
}

TEST_F(SumAggregateIntegrationTest, int64SparsePartialMerge) {
  constexpr vector_size_t kRows = 40;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 5); });
  std::vector<std::optional<int64_t>> valueRows;
  valueRows.reserve(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    valueRows.emplace_back(
        row % 7 == 0 ? std::nullopt
                     : std::optional<int64_t>(row * 3 - 20));
  }
  auto values = makeNullableFlatVector<int64_t>(valueRows);
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  auto makeSource = [&](PlanBuilder& builder) {
    builder.values(data).filter("c0 % 2 = 0");
  };
  for (const auto* enabled : {"false", "true"}) {
    testAggregations(
        makeSource,
        {"c0"},
        {"spark_sum(c1)"},
        "SELECT c0, sum(c1) FROM tmp WHERE c0 % 2 = 0 GROUP BY c0",
        {{kKernelConfig, enabled}});
  }
}

TEST_F(SumAggregateIntegrationTest, decimalRawAndPartialMerge) {
  constexpr vector_size_t kRows = 24;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 4); });
  auto shortValues = makeNullableFlatVector<int64_t>(
      {1000,
       250,
       std::nullopt,
       -300,
       4500,
       0,
       7000,
       -1250,
       200,
       std::nullopt,
       3300,
       -100,
       5000,
       150,
       2200,
       -400,
       9000,
       75,
       std::nullopt,
       6400,
       -800,
       1200,
       0,
       3100},
      DECIMAL(10, 2));
  auto longValues = makeNullableFlatVector<int128_t>(
      {static_cast<int128_t>(100000000),
       static_cast<int128_t>(250000),
       static_cast<int128_t>(-300000),
       std::nullopt,
       static_cast<int128_t>(4500000),
       static_cast<int128_t>(0),
       static_cast<int128_t>(700000000),
       static_cast<int128_t>(-1250000),
       static_cast<int128_t>(200000),
       static_cast<int128_t>(3300000),
       static_cast<int128_t>(-100000),
       static_cast<int128_t>(500000),
       static_cast<int128_t>(150000),
       static_cast<int128_t>(2200000),
       static_cast<int128_t>(-400000),
       static_cast<int128_t>(900000),
       static_cast<int128_t>(75000),
       static_cast<int128_t>(6400000),
       static_cast<int128_t>(-800000),
       static_cast<int128_t>(1200000),
       static_cast<int128_t>(0),
       static_cast<int128_t>(3100000),
       static_cast<int128_t>(1000),
       static_cast<int128_t>(-2000)},
      DECIMAL(23, 4));
  std::vector<RowVectorPtr> data{
      makeRowVector({groups, shortValues, longValues})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_sum(c1)", "spark_sum(c2)"},
      "SELECT c0, sum(c1), sum(c2) FROM tmp GROUP BY c0");
}

TEST_F(SumAggregateIntegrationTest, decimalSparsePartialMerge) {
  constexpr vector_size_t kRows = 40;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 5); });
  std::vector<std::optional<int64_t>> valueRows;
  valueRows.reserve(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    valueRows.emplace_back(
        row % 7 == 0
            ? std::nullopt
            : std::optional<int64_t>(static_cast<int64_t>(row * 10) - 100));
  }
  auto values =
      makeNullableFlatVector<int64_t>(valueRows, DECIMAL(10, 2));
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  auto makeSource = [&](PlanBuilder& builder) {
    builder.values(data).filter("c0 % 2 = 0");
  };
  for (const auto* enabled : {"false", "true"}) {
    testAggregations(
        makeSource,
        {"c0"},
        {"spark_sum(c1)"},
        "SELECT c0, sum(c1) FROM tmp WHERE c0 % 2 = 0 GROUP BY c0",
        {{kKernelConfig, enabled}});
  }
}

TEST_F(SumAggregateIntegrationTest, integerTypesAndMultipleBatches) {
  auto groups1 = makeFlatVector<int32_t>({0, 1, 2, 3});
  auto tiny1 = makeNullableFlatVector<int8_t>(
      {int8_t{1}, std::nullopt, int8_t{-3}, int8_t{4}});
  auto small1 = makeNullableFlatVector<int16_t>(
      {int16_t{100}, int16_t{200}, std::nullopt, int16_t{-400}});
  auto int1 = makeNullableFlatVector<int32_t>(
      {1000, std::nullopt, 3000, -4000});
  auto big1 = makeNullableFlatVector<int64_t>(
      {10000, -20000, 30000, std::nullopt});

  auto groups2 = makeFlatVector<int32_t>({2, 0, 1, 3});
  auto tiny2 = makeNullableFlatVector<int8_t>(
      {int8_t{5}, int8_t{-6}, int8_t{7}, std::nullopt});
  auto small2 = makeNullableFlatVector<int16_t>(
      {int16_t{500}, std::nullopt, int16_t{-700}, int16_t{800}});
  auto int2 = makeNullableFlatVector<int32_t>(
      {5000, 6000, std::nullopt, -8000});
  auto big2 = makeNullableFlatVector<int64_t>(
      {std::nullopt, 60000, -70000, 80000});

  std::vector<RowVectorPtr> data{
      makeRowVector({groups1, tiny1, small1, int1, big1}),
      makeRowVector({groups2, tiny2, small2, int2, big2})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_sum(c1)",
       "spark_sum(c2)",
       "spark_sum(c3)",
       "spark_sum(c4)"},
      "SELECT c0, sum(c1), sum(c2), sum(c3), sum(c4) "
      "FROM tmp GROUP BY c0");
}

TEST_F(SumAggregateIntegrationTest, decimalOverflowBothPaths) {
  const auto input = makeRowVector({makeNullableFlatVector<int128_t>(
      {DecimalUtil::kLongDecimalMax, DecimalUtil::kLongDecimalMax},
      DECIMAL(38, 0))});
  const auto expected = makeRowVector({makeNullableFlatVector<int128_t>(
      std::vector<std::optional<int128_t>>{std::nullopt}, DECIMAL(38, 0))});

  for (const auto* enabled : {"false", "true"}) {
    SCOPED_TRACE(std::string(kKernelConfig) + "=" + enabled);
    testAggregations(
        {input},
        {},
        {"spark_sum(c0)"},
        {expected},
        {{kKernelConfig, enabled}});
  }
}
#ifndef NDEBUG
TEST_F(SumAggregateIntegrationTest, int64InjectedFallbackIsAppliedOnce) {
  constexpr vector_size_t kRows = 12;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 3); });
  auto values = makeNullableFlatVector<int64_t>(
      {1, std::nullopt, 3, 4, std::nullopt, 6, 7, 8, std::nullopt, 10, 11, 12});
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  for (const auto injectedStatus :
       {omni::subop::SUM_UNSUPPORTED, omni::subop::SUM_INVALID_ARGUMENT}) {
    std::atomic<int32_t> injections{0};
    SCOPED_TESTVALUE_SET(
        kSumBeforeAdapter,
        std::function<void(int32_t*)>([&](int32_t* status) {
          ++injections;
          *status = injectedStatus;
        }));

    testAggregations(
        data,
        {"c0"},
        {"spark_sum(c1)"},
        "SELECT c0, sum(c1) FROM tmp GROUP BY c0",
        {{kKernelConfig, "true"}});
    testAggregations(
        data,
        {},
        {"spark_sum(c1)"},
        "SELECT sum(c1) FROM tmp",
        {{kKernelConfig, "true"}});
    EXPECT_GT(injections.load(), 0);
  }
}

TEST_F(SumAggregateIntegrationTest, int64InjectedPostAdapterFailureIsFatal) {
  constexpr vector_size_t kRows = 8;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 2); });
  auto values = makeFlatVector<int64_t>(
      kRows, [](auto row) { return static_cast<int64_t>(row + 1); });
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  std::atomic<int32_t> injections{0};
  SCOPED_TESTVALUE_SET(
      kSumAfterAdapter,
      std::function<void(int32_t*)>([&](int32_t* status) {
        ++injections;
        *status = omni::subop::SUM_OVERFLOW;
      }));

  testFailingAggregations(
      data,
      {"c0"},
      {"spark_sum(c1)"},
      "OmniSubOperator int64 sum kernel failed with status -4",
      {{kKernelConfig, "true"}});
  EXPECT_GT(injections.load(), 0);
}

TEST_F(SumAggregateIntegrationTest, decimalInjectedFallbackIsAppliedOnce) {
  constexpr vector_size_t kRows = 12;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 3); });
  auto values = makeNullableFlatVector<int64_t>(
      {100,
       std::nullopt,
       -300,
       400,
       std::nullopt,
       -600,
       700,
       800,
       std::nullopt,
       -1000,
       1100,
       1200},
      DECIMAL(10, 2));
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  for (const auto injectedStatus :
       {omni::subop::SUM_UNSUPPORTED, omni::subop::SUM_INVALID_ARGUMENT}) {
    std::atomic<int32_t> injections{0};
    SCOPED_TESTVALUE_SET(
        kDecimalBeforeAdapter,
        std::function<void(int32_t*)>([&](int32_t* status) {
          ++injections;
          *status = injectedStatus;
        }));

    testAggregations(
        data,
        {"c0"},
        {"spark_sum(c1)"},
        "SELECT c0, sum(c1) FROM tmp GROUP BY c0",
        {{kKernelConfig, "true"}});
    EXPECT_GT(injections.load(), 0);
  }
}

TEST_F(SumAggregateIntegrationTest, decimalInjectedPostAdapterFailureIsFatal) {
  constexpr vector_size_t kRows = 8;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 2); });
  std::vector<int64_t> valueRows;
  valueRows.reserve(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    valueRows.push_back(static_cast<int64_t>(row * 100 + 1));
  }
  auto values = makeFlatVector<int64_t>(valueRows, DECIMAL(10, 2));
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  std::atomic<int32_t> injections{0};
  SCOPED_TESTVALUE_SET(
      kDecimalAfterAdapter,
      std::function<void(int32_t*)>([&](int32_t* status) {
        ++injections;
        *status = omni::subop::SUM_INVALID_STATE;
      }));

  testFailingAggregations(
      data,
      {"c0"},
      {"spark_sum(c1)"},
      "OmniSubOperator decimal sum kernel failed with status -3",
      {{kKernelConfig, "true"}});
  EXPECT_GT(injections.load(), 0);
}
#endif
} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
