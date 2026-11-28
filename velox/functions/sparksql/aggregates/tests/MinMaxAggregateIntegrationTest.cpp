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
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/Register.h"

using namespace facebook::velox::exec::test;
using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

constexpr const char* kKernelConfig = "omni_subop.minmax_enabled";
constexpr const char* kMinMaxBeforeAdapter =
    "facebook::velox::functions::aggregate::sparksql::MinMaxAggregate::beforeAdapter";
constexpr const char* kMinMaxAfterAdapter =
    "facebook::velox::functions::aggregate::sparksql::MinMaxAggregate::afterAdapter";

class MinMaxAggregateIntegrationTest : public AggregationTestBase {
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
      testAggregations(
          data,
          groupingKeys,
          aggregates,
          duckDbSql,
          {{kKernelConfig, enabled}});
    }
  }
};

TEST_F(MinMaxAggregateIntegrationTest, int64RawAndPartialMerge) {
  constexpr vector_size_t kRows = 32;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 4); });
  std::vector<std::optional<int64_t>> valueRows;
  valueRows.reserve(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    valueRows.emplace_back(
        row % 7 == 0 ? std::nullopt
                     : std::optional<int64_t>(row - 16));
  }
  auto values = makeNullableFlatVector<int64_t>(valueRows);
  auto dictionaryBase = makeNullableFlatVector<int64_t>({9, -2, 4, 4});
  auto dictionary = BaseVector::wrapInDictionary(
      nullptr,
      makeIndices(
          kRows, [](auto row) { return static_cast<vector_size_t>(row % 4); }),
      kRows,
      dictionaryBase);
  auto constant =
      BaseVector::createConstant(BIGINT(), int64_t(13), kRows, pool());
  auto nullConstant = BaseVector::createNullConstant(BIGINT(), kRows, pool());
  std::vector<RowVectorPtr> data{
      makeRowVector({groups, values, dictionary, constant, nullConstant})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_min(c1)",
       "spark_max(c1)",
       "spark_min(c2)",
       "spark_max(c2)",
       "spark_min(c3)",
       "spark_max(c3)",
       "spark_min(c4)",
       "spark_max(c4)"},
      "SELECT c0, min(c1), max(c1), min(c2), max(c2), "
      "min(c3), max(c3), min(c4), max(c4) FROM tmp GROUP BY c0");

  testBothPaths(
      data,
      {},
      {"spark_min(c1)", "spark_max(c1)", "spark_min(c2)", "spark_max(c2)"},
      "SELECT min(c1), max(c1), min(c2), max(c2) FROM tmp");
}

TEST_F(MinMaxAggregateIntegrationTest, int64SparseSelection) {
  constexpr vector_size_t kRows = 40;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 5); });
  auto values = makeFlatVector<int64_t>(
      kRows, [](auto row) { return static_cast<int64_t>(row - 20); });
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  auto makeSource = [&](PlanBuilder& builder) {
    builder.values(data).filter("c0 % 2 = 0");
  };
  for (const auto* enabled : {"false", "true"}) {
    testAggregations(
        makeSource,
        {"c0"},
        {"spark_min(c1)", "spark_max(c1)"},
        "SELECT c0, min(c1), max(c1) FROM tmp WHERE c0 % 2 = 0 GROUP BY c0",
        {{kKernelConfig, enabled}});
  }
}

TEST_F(MinMaxAggregateIntegrationTest, allNullGroups) {
  constexpr vector_size_t kRows = 24;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 4); });
  auto values = BaseVector::createNullConstant(BIGINT(), kRows, pool());
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_min(c1)", "spark_max(c1)"},
      "SELECT c0, min(c1), max(c1) FROM tmp GROUP BY c0");
}

TEST_F(MinMaxAggregateIntegrationTest, inheritedTypesAndMultipleBatches) {
  auto groups1 = makeFlatVector<int32_t>({0, 1, 2, 3});
  auto tiny1 = makeNullableFlatVector<int8_t>(
      {int8_t{1}, std::nullopt, int8_t{-3}, int8_t{4}});
  auto int1 = makeNullableFlatVector<int32_t>(
      {1000, std::nullopt, 3000, -4000});
  auto big1 = makeNullableFlatVector<int64_t>(
      {10000, -20000, 30000, std::nullopt});
  auto double1 = makeNullableFlatVector<double>(
      {1.5, -2.5, std::nullopt, 4.5});
  auto string1 = makeNullableFlatVector<std::string>(
      {"a", std::nullopt, "c", "d"});

  auto groups2 = makeFlatVector<int32_t>({2, 0, 1, 3});
  auto tiny2 = makeNullableFlatVector<int8_t>(
      {int8_t{5}, int8_t{-6}, int8_t{7}, std::nullopt});
  auto int2 = makeNullableFlatVector<int32_t>(
      {5000, 6000, std::nullopt, -8000});
  auto big2 = makeNullableFlatVector<int64_t>(
      {std::nullopt, 60000, -70000, 80000});
  auto double2 = makeNullableFlatVector<double>(
      {5.5, -6.5, 7.5, std::nullopt});
  auto string2 = makeNullableFlatVector<std::string>(
      {"e", std::nullopt, "g", "h"});

  std::vector<RowVectorPtr> data{
      makeRowVector({groups1, tiny1, int1, big1, double1, string1}),
      makeRowVector({groups2, tiny2, int2, big2, double2, string2})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_min(c1)",
       "spark_max(c1)",
       "spark_min(c2)",
       "spark_max(c2)",
       "spark_min(c3)",
       "spark_max(c3)",
       "spark_min(c4)",
       "spark_max(c4)",
       "spark_min(c5)",
       "spark_max(c5)"},
      "SELECT c0, min(c1), max(c1), min(c2), max(c2), "
      "min(c3), max(c3), min(c4), max(c4), min(c5), max(c5) "
      "FROM tmp GROUP BY c0");
}
#ifndef NDEBUG
TEST_F(MinMaxAggregateIntegrationTest, injectedFallbackIsAppliedOnce) {
  constexpr vector_size_t kRows = 12;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 3); });
  auto values = makeFlatVector<int64_t>(
      kRows, [](auto row) { return static_cast<int64_t>(row - 6); });
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  for (const auto injectedStatus :
       {omni::subop::SUM_UNSUPPORTED, omni::subop::SUM_INVALID_ARGUMENT}) {
    std::atomic<int32_t> injections{0};
    SCOPED_TESTVALUE_SET(
        kMinMaxBeforeAdapter,
        std::function<void(int32_t*)>([&](int32_t* status) {
          ++injections;
          *status = injectedStatus;
        }));

    testAggregations(
        data,
        {"c0"},
        {"spark_min(c1)", "spark_max(c1)"},
        "SELECT c0, min(c1), max(c1) FROM tmp GROUP BY c0",
        {{kKernelConfig, "true"}});
    EXPECT_GT(injections.load(), 0);
  }
}

TEST_F(MinMaxAggregateIntegrationTest, injectedPostAdapterFailureIsFatal) {
  constexpr vector_size_t kRows = 8;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 2); });
  auto values = makeFlatVector<int64_t>(
      kRows, [](auto row) { return static_cast<int64_t>(row + 1); });
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  std::atomic<int32_t> injections{0};
  SCOPED_TESTVALUE_SET(
      kMinMaxAfterAdapter,
      std::function<void(int32_t*)>([&](int32_t* status) {
        ++injections;
        *status = omni::subop::SUM_OVERFLOW;
      }));

  testFailingAggregations(
      data,
      {"c0"},
      {"spark_max(c1)"},
      "OmniSubOperator max kernel failed with status -4",
      {{kKernelConfig, "true"}});
  EXPECT_GT(injections.load(), 0);
}
#endif
} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
