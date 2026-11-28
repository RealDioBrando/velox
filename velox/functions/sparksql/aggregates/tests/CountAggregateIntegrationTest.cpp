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

#include "kernel/count_batch.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/Register.h"

using namespace facebook::velox::exec::test;
using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

constexpr const char* kKernelConfig = "omni_subop.count_enabled";
constexpr const char* kCountBeforeAdapter =
    "facebook::velox::functions::aggregate::sparksql::CountAggregate::beforeAdapter";
constexpr const char* kCountAfterAdapter =
    "facebook::velox::functions::aggregate::sparksql::CountAggregate::afterAdapter";

class CountAggregateIntegrationTest : public AggregationTestBase {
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

TEST_F(CountAggregateIntegrationTest, rawAndPartialMerge) {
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
      {},
      {"spark_count()",
       "spark_count(c1)",
       "spark_count(c2)",
       "spark_count(c3)",
       "spark_count(c4)"},
      "SELECT count(1), count(c1), count(c2), count(c3), count(c4) "
      "FROM tmp");

  testBothPaths(
      data,
      {"c0"},
      {"spark_count()",
       "spark_count(c1)",
       "spark_count(c2)",
       "spark_count(c3)",
       "spark_count(c4)"},
      "SELECT c0, count(1), count(c1), count(c2), count(c3), count(c4) "
      "FROM tmp GROUP BY c0");
}

TEST_F(CountAggregateIntegrationTest, filteredCountStar) {
  constexpr vector_size_t kRows = 30;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 5); });
  std::vector<std::optional<int64_t>> valueRows;
  valueRows.reserve(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    valueRows.emplace_back(
        row % 4 == 0 ? std::nullopt
                     : std::optional<int64_t>(row - 10));
  }
  auto values = makeNullableFlatVector<int64_t>(valueRows);
  auto mask = makeFlatVector<bool>(
      kRows, [](auto row) { return row % 3 != 0; });
  std::vector<RowVectorPtr> data{makeRowVector({groups, values, mask})};
  createDuckDbTable(data);

  const std::vector<
      std::tuple<std::vector<std::string>, std::vector<std::string>, std::string>>
      cases{
          {{"spark_count()"},
           {"c2"},
           "SELECT count(1) FILTER (WHERE c2) FROM tmp"},
          {{"spark_count(c1)"},
           {"c2"},
           "SELECT count(c1) FILTER (WHERE c2) FROM tmp"},
          {{"spark_count()", "spark_count(c1)"},
           {"c2", "c2"},
           "SELECT count(1) FILTER (WHERE c2), "
           "count(c1) FILTER (WHERE c2) FROM tmp"},
      };

  for (const auto* enabled : {"false", "true"}) {
    for (const auto& [aggregates, masks, sql] : cases) {
      SCOPED_TRACE(std::string(kKernelConfig) + "=" + enabled);
      auto single = PlanBuilder()
                        .values(data)
                        .singleAggregation({}, aggregates, masks)
                        .planNode();
      AssertQueryBuilder(single, duckDbQueryRunner_)
          .config(kKernelConfig, enabled)
          .assertResults(sql);

      auto partialFinal = PlanBuilder()
                              .values(data)
                              .partialAggregation({}, aggregates, masks)
                              .finalAggregation()
                              .planNode();
      AssertQueryBuilder(partialFinal, duckDbQueryRunner_)
          .config(kKernelConfig, enabled)
          .assertResults(sql);
    }

    auto grouped = PlanBuilder()
                       .values(data)
                       .partialAggregation({"c0"}, {"spark_count()"}, {"c2"})
                       .finalAggregation()
                       .planNode();
    AssertQueryBuilder(grouped, duckDbQueryRunner_)
        .config(kKernelConfig, enabled)
        .assertResults(
            "SELECT c0, count(1) FILTER (WHERE c2) FROM tmp GROUP BY c0");
  }
}

TEST_F(CountAggregateIntegrationTest, expressionTypesAndMultipleBatches) {
  auto groups1 = makeFlatVector<int32_t>({0, 1, 2, 0});
  auto ints1 =
      makeNullableFlatVector<int32_t>({1, std::nullopt, 3, 4});
  auto strings1 = makeNullableFlatVector<std::string>(
      {"a", std::nullopt, "c", "d"});

  auto groups2 = makeFlatVector<int32_t>({1, 2, 0, 2});
  auto ints2 =
      makeNullableFlatVector<int32_t>({5, 6, std::nullopt, 8});
  auto strings2 = makeNullableFlatVector<std::string>(
      {std::nullopt, "f", "g", "h"});

  std::vector<RowVectorPtr> data{
      makeRowVector({groups1, ints1, strings1}),
      makeRowVector({groups2, ints2, strings2})};
  createDuckDbTable(data);

  testBothPaths(
      data,
      {"c0"},
      {"spark_count()", "spark_count(c1)", "spark_count(c2)"},
      "SELECT c0, count(1), count(c1), count(c2) "
      "FROM tmp GROUP BY c0");
}
#ifndef NDEBUG
TEST_F(CountAggregateIntegrationTest, injectedFallbackIsAppliedOnce) {
  constexpr vector_size_t kRows = 12;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 3); });
  auto values = makeNullableFlatVector<int64_t>(
      {1, std::nullopt, 3, 4, std::nullopt, 6, 7, 8, std::nullopt, 10, 11, 12});
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  for (const auto injectedStatus :
       {OMNI_SUBOP_COUNT_UNSUPPORTED_ENCODING,
        OMNI_SUBOP_COUNT_INVALID_ARGUMENT}) {
    std::atomic<int32_t> injections{0};
    SCOPED_TESTVALUE_SET(
        kCountBeforeAdapter,
        std::function<void(int32_t*)>([&](int32_t* status) {
          ++injections;
          *status = injectedStatus;
        }));

    testAggregations(
        data,
        {"c0"},
        {"spark_count()", "spark_count(c1)"},
        "SELECT c0, count(1), count(c1) FROM tmp GROUP BY c0",
        {{kKernelConfig, "true"}});
    testAggregations(
        data,
        {},
        {"spark_count()", "spark_count(c1)"},
        "SELECT count(1), count(c1) FROM tmp",
        {{kKernelConfig, "true"}});
    EXPECT_GT(injections.load(), 0);
  }
}

TEST_F(CountAggregateIntegrationTest, injectedPostAdapterFailureIsFatal) {
  constexpr vector_size_t kRows = 8;
  auto groups = makeFlatVector<int32_t>(
      kRows, [](auto row) { return static_cast<int32_t>(row % 2); });
  auto values = makeFlatVector<int64_t>(
      kRows, [](auto row) { return static_cast<int64_t>(row + 1); });
  std::vector<RowVectorPtr> data{makeRowVector({groups, values})};
  createDuckDbTable(data);

  std::atomic<int32_t> injections{0};
  SCOPED_TESTVALUE_SET(
      kCountAfterAdapter,
      std::function<void(int32_t*)>([&](int32_t* status) {
        ++injections;
        *status = OMNI_SUBOP_COUNT_OVERFLOW;
      }));

  testFailingAggregations(
      data,
      {"c0"},
      {"spark_count()"},
      "OmniSubOperator count kernel failed with status -4",
      {{kKernelConfig, "true"}});
  EXPECT_GT(injections.load(), 0);
}
#endif
} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
