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

// OmniSubOperator keyHasher seam regression (PR #92 review, P2 finding 2):
// the velox tree has no test that registers the seam hooks, so the ON
// path (hook handles the hashing) and the false-return fallback path
// had zero in-tree coverage. This file registers stub hooks via the
// extern "C" setters, drives an aggregation cycle through
// prepareForGroupProbe (column-form hook) and erase (row-form hook),
// and asserts the observable output (distinct-group counts and
// key-to-group stability) is identical to the native path. The table is
// forced into HashMode::kHash — the only mode the seam hooks. Keys are
// single DOUBLE keys (double keys cannot be array/normalized-key encoded,
// so the table lands in HashMode::kHash — the only mode the seam hooks).
// Hooks are reset to nullptr at the end of every test.

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "velox/exec/HashTable.h"
#include "velox/exec/VectorHasher.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <fmt/format.h>

using namespace facebook::velox;
using facebook::velox::exec::HashLookup;
using facebook::velox::exec::HashTable;
using facebook::velox::exec::RowContainer;
using facebook::velox::exec::VectorHasher;

namespace facebook::velox::exec::test {

// ---------------------------------------------------------------------------
// Seam hook typedefs and extern "C" setter declarations. The definitions
// live in HashTable.cpp; the signatures must match it exactly.
// ---------------------------------------------------------------------------
using HashKeysHook = bool (*)(
    const std::vector<std::unique_ptr<VectorHasher>>& hashers,
    const SelectivityVector& rows,
    uint64_t algoTag,
    uint64_t* hashes);
using RowKeysHook = bool (*)(
    char* const* rows,
    int64_t numRows,
    const RowContainer* container,
    int32_t numKeys,
    uint64_t algoTag,
    uint64_t* hashes);

extern "C" {
void omniSubOpSetHashKeysHook(HashKeysHook hook);
void omniSubOpSetRowKeysHook(RowKeysHook hook);
int32_t omniSubOpSetHashKeysHooks(
    HashKeysHook hashHook,
    RowKeysHook rowHook,
    HashKeysHook* prevHash,
    RowKeysHook* prevRow);
}

namespace {

// The stub hash: one implementation shared by the column-form and the
// row-form hooks, so build/probe/erase all see the same hash family.
// Any deterministic function works — the HashTable groups by (hash,
// key-compare), so a consistent-but-different hash must reproduce the
// native grouping exactly.
constexpr uint64_t kStubNullHash = 0x5eed000000000000ULL;

uint64_t stubHash64(const uint8_t* data, int32_t size) {
  // FNV-1a 64.
  uint64_t hash = 1469598103934665603ULL;
  for (int32_t i = 0; i < size; ++i) {
    hash ^= data[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

uint64_t stubHashKey(double key) {
  return stubHash64(reinterpret_cast<const uint8_t*>(&key), sizeof(key));
}

uint64_t stubHashKeyFromRowBits(int64_t bits) {
  double key;
  memcpy(&key, &bits, sizeof(key));
  return stubHash64(reinterpret_cast<const uint8_t*>(&key), sizeof(key));
}

// When true the hooks are consulted but decline the batch, forcing the
// native fallback branch in every call site.
bool gDecline = false;
int32_t gColumnCalls = 0;
int32_t gRowCalls = 0;

// Column-form stub (probe side): single DOUBLE key (this test's schema).
bool columnStubHook(
    const std::vector<std::unique_ptr<VectorHasher>>& hashers,
    const SelectivityVector& rows,
    uint64_t /*algoTag*/,
    uint64_t* hashes) {
  ++gColumnCalls;
  if (gDecline) {
    return false;
  }
  auto& decoded = hashers[0]->decodedVector();
  rows.applyToSelected([&](vector_size_t row) {
    if (decoded.isNullAt(row)) {
      hashes[row] = kStubNullHash;
      return;
    }
    hashes[row] = stubHashKey(decoded.valueAt<double>(row));
  });
  return true;
}

// Row-form stub (build/erase side): single DOUBLE key stored inline at
// columnAt(0).offset() — read the raw 8 bytes, no private API needed.
bool rowStubHook(
    char* const* rows,
    int64_t numRows,
    const RowContainer* container,
    int32_t numKeys,
    uint64_t /*algoTag*/,
    uint64_t* hashes) {
  ++gRowCalls;
  if (gDecline) {
    return false;
  }
  VELOX_CHECK_EQ(numKeys, 1);
  const auto column = container->columnAt(0);
  for (int64_t i = 0; i < numRows; ++i) {
    if (column.nullByte() >= 0 &&
        RowContainer::isNullAt(rows[i], column.nullByte(), column.nullMask())) {
      hashes[i] = kStubNullHash;
      continue;
    }
    const auto keyBits = *reinterpret_cast<const int64_t*>(
        static_cast<const char*>(rows[i]) + column.offset());
    hashes[i] = stubHashKeyFromRowBits(keyBits);
  }
  return true;
}

// Registers a hook pair and unregisters it at scope end (the review
// requires the tests to leave nullptr behind).
struct ScopedHooks {
  explicit ScopedHooks(bool decline = false) {
    gDecline = decline;
    gColumnCalls = 0;
    gRowCalls = 0;
    EXPECT_EQ(
        omniSubOpSetHashKeysHooks(
            &columnStubHook, &rowStubHook, nullptr, nullptr),
        0);
  }
  ~ScopedHooks() {
    gDecline = false;
    EXPECT_EQ(
        omniSubOpSetHashKeysHooks(nullptr, nullptr, nullptr, nullptr), 0);
  }
};

std::shared_ptr<memory::MemoryPool> rootPool() {
  // testingSetInstance is called ONCE in HashTableSeamTest::SetUpTestSuite;
  // a second call here would replace the instance and leave VectorTestBase's
  // member pools attached to the destroyed manager (use-after-free at
  // fixture teardown).
  return memory::MemoryManager::getInstance()->addLeafPool(
      "HashTableSeamTest");
}

} // namespace

class HashTableSeamTest : public ::testing::Test,
                          public ::facebook::velox::test::VectorTestBase {
 protected:
  // VectorTestBase's constructor touches MemoryManager::getInstance();
  // initialize the testing instance before any fixture is constructed.
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    pool_ = rootPool();
  }

  // Builds a fresh aggregation table with one DOUBLE key. Double keys
  // cannot be array- or normalized-key encoded, so the first insert
  // rehashes into kHash mode — the only mode the seam hooks fire in;
  // no friend access is needed to force the mode.
  std::unique_ptr<HashTable<false>> makeAggTable() {
    std::vector<std::unique_ptr<VectorHasher>> hashers;
    hashers.emplace_back(std::make_unique<VectorHasher>(DOUBLE(), 0));
    auto table = HashTable<false>::createForAggregation(
        std::move(hashers), std::vector<Accumulator>{}, pool_.get());
    return table;
  }

  RowVectorPtr makeDoubleBatch(int32_t size, int32_t sequence) {
    auto keys = BaseVector::create<FlatVector<double>>(DOUBLE(), size, pool_.get());
    for (int32_t row = 0; row < size; ++row) {
      keys->set(row, static_cast<double>(sequence + row) + 0.5);
    }
    return makeRowVector({std::move(keys)});
  }

  // The engine's aggregation flow: fill lookup.rows, hash through
  // prepareForGroupProbe (the seam's column-form call site), then
  // groupProbe. Returns the group row for each input key.
  std::vector<char*> insertKeys(
      const RowVectorPtr& batch,
      HashLookup& lookup,
      HashTable<false>& table) {
    SelectivityVector rows(batch->size());
    lookup.reset(batch->size());
    lookup.rows.clear();
    rows.applyToSelected(
        [&](vector_size_t row) { lookup.rows.push_back(row); });
    table.prepareForGroupProbe(
        lookup, batch, rows, BaseHashTable::kNoSpillInputStartPartitionBit);
    table.groupProbe(lookup, BaseHashTable::kNoSpillInputStartPartitionBit);
    return lookup.hits;
  }

  void eraseKeys(
      const std::vector<char*>& groups,
      int32_t stride,
      HashTable<false>& table) {
    std::vector<char*> toErase;
    for (int32_t i = 0; i < static_cast<int32_t>(groups.size()); ++i) {
      if (i % stride == 0) {
        toErase.push_back(groups[i]);
      }
    }
    table.erase(folly::Range<char**>(toErase.data(), toErase.size()));
  }

  // Drives the full cycle on a fresh table; returns the observable
  // output signature so stubbed and native runs compare.
  struct CycleSignature {
    uint64_t distinctAfterInsert;
    uint64_t distinctAfterErase;
    bool reinsertStable;
  };

  CycleSignature runCycle() {
    auto table = makeAggTable();
    HashLookup lookup(table->hashers());
    const auto keys = makeDoubleBatch(kTableSize, 0);

    auto firstGroups = insertKeys(keys, lookup, *table);
    EXPECT_EQ(table->numDistinct(), static_cast<uint64_t>(kTableSize));

    auto reinsertGroups = insertKeys(keys, lookup, *table);
    bool stable = true;
    for (int32_t i = 0; i < kTableSize; ++i) {
      if (firstGroups[i] != reinsertGroups[i]) {
        stable = false;
        break;
      }
    }
    EXPECT_TRUE(stable);

    const auto distinctAfterInsert = table->numDistinct();
    eraseKeys(firstGroups, 2, *table);
    const auto distinctAfterErase = table->numDistinct();

    table->checkConsistency();
    return {distinctAfterInsert, distinctAfterErase, stable};
  }

  static constexpr int32_t kTableSize = 100;

  std::shared_ptr<memory::MemoryPool> pool_;
};

TEST_F(HashTableSeamTest, stubHooksReproduceNativeOutput) {
  // Native baseline: no hooks registered.
  const auto native = runCycle();
  ASSERT_EQ(native.distinctAfterInsert, static_cast<uint64_t>(kTableSize));
  ASSERT_EQ(native.distinctAfterErase, static_cast<uint64_t>(kTableSize / 2));
  ASSERT_TRUE(native.reinsertStable);

  {
    ScopedHooks hooks;
    const auto stubbed = runCycle();
    EXPECT_EQ(stubbed.distinctAfterInsert, native.distinctAfterInsert);
    EXPECT_EQ(stubbed.distinctAfterErase, native.distinctAfterErase);
    EXPECT_EQ(stubbed.reinsertStable, native.reinsertStable);
    // The hooks must actually have been consulted on both call sites.
    EXPECT_GT(gColumnCalls, 0);
    EXPECT_GT(gRowCalls, 0);
  }
}

TEST_F(HashTableSeamTest, decliningHooksFallBackToNative) {
  {
    ScopedHooks hooks(/*decline=*/true);
    const auto fallback = runCycle();
    // Fallback runs native velox hashing end to end; output identical.
    EXPECT_EQ(fallback.distinctAfterInsert, static_cast<uint64_t>(kTableSize));
    EXPECT_EQ(fallback.distinctAfterErase, static_cast<uint64_t>(kTableSize / 2));
    EXPECT_TRUE(fallback.reinsertStable);
    // Consulted but declined on both call sites.
    EXPECT_GT(gColumnCalls, 0);
    EXPECT_GT(gRowCalls, 0);
  }
  // After unregistering, the native path keeps working untouched.
  const auto native = runCycle();
  EXPECT_EQ(native.distinctAfterInsert, static_cast<uint64_t>(kTableSize));
  EXPECT_EQ(native.distinctAfterErase, static_cast<uint64_t>(kTableSize / 2));
}

TEST_F(HashTableSeamTest, pairedRegistrationRejectsMismatchedPair) {
  const auto rc = omniSubOpSetHashKeysHooks(
      &columnStubHook, nullptr, nullptr, nullptr);
  EXPECT_EQ(rc, -1);
  // State must be unchanged (both hooks null).
  {
    ScopedHooks hooks;  // Registers a valid pair and unregisters it.
  }
}

} // namespace facebook::velox::exec::test
