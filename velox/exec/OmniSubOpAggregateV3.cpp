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

#include "velox/exec/OmniSubOpAggregateV3.h"

#ifdef VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3

#include <glog/logging.h>

#include <cstddef>
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "velox/common/base/Exceptions.h"
#include "velox/exec/Aggregate.h"

#include <dlfcn.h>

namespace facebook::velox::exec {
namespace {

constexpr size_t kTestCreatorSumUpdate = 0;
constexpr size_t kTestCreatorSumMerge = 1;
constexpr size_t kTestCreatorSumExtract = 2;
constexpr size_t kTestCreatorDecimalUpdateI64 = 3;
constexpr size_t kTestCreatorDecimalUpdateI128 = 4;
constexpr size_t kTestCreatorDecimalSoAMerge = 5;
constexpr size_t kTestCreatorDecimalPartialExtract = 6;
constexpr size_t kTestCreatorDecimalExtract = 7;
constexpr size_t kTestCreatorCount = 8;

constexpr size_t kTestEntrySumUpdate = 0;
constexpr size_t kTestEntrySumMerge = 1;
constexpr size_t kTestEntrySumExtract = 2;
constexpr size_t kTestEntryDecimalUpdateI64 = 3;
constexpr size_t kTestEntryDecimalUpdateI128 = 4;
constexpr size_t kTestEntryDecimalSoAMerge = 5;
constexpr size_t kTestEntryDecimalPartialExtract = 6;
constexpr size_t kTestEntryDecimalExtract = 7;
constexpr size_t kTestEntryCount = 8;

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
std::array<std::atomic<bool>, kTestCreatorCount>& testMissingCreators() {
  static std::array<std::atomic<bool>, kTestCreatorCount> values{};
  return values;
}

std::array<std::atomic<uint8_t>, kTestCreatorCount>& testCreatorResults() {
  static std::array<std::atomic<uint8_t>, kTestCreatorCount> values{};
  return values;
}

std::array<std::atomic<bool>, kTestEntryCount>& testEntryStatusEnabled() {
  static std::array<std::atomic<bool>, kTestEntryCount> values{};
  return values;
}

std::array<std::atomic<int32_t>, kTestEntryCount>& testEntryStatusValues() {
  static std::array<std::atomic<int32_t>, kTestEntryCount> values{};
  return values;
}

bool testEntryOverride(size_t slot, int32_t* status) {
  if (slot >= kTestEntryCount ||
      !testEntryStatusEnabled()[slot].load(std::memory_order_relaxed)) {
    return false;
  }
  *status = testEntryStatusValues()[slot].load(std::memory_order_relaxed);
  return true;
}

int32_t testEntryStatus(size_t slot) {
  int32_t status = OMNI_SUBOP_AGG_OK;
  return testEntryOverride(slot, &status) ? status : OMNI_SUBOP_AGG_OK;
}

aggregateV3TestHooks::AggregateV3TestCreatorResult testCreatorResult(size_t slot) {
  if (slot >= kTestCreatorCount) {
    return aggregateV3TestHooks::AggregateV3TestCreatorResult::Valid;
  }
  return static_cast<aggregateV3TestHooks::AggregateV3TestCreatorResult>(
      testCreatorResults()[slot].load(std::memory_order_relaxed));
}
#endif

bool creatorAvailable(bool available, size_t slot) {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return available && slot < kTestCreatorCount &&
      !testMissingCreators()[slot].load(std::memory_order_relaxed);
#else
  (void)slot;
  return available;
#endif
}

template <typename Plan, typename Entry>
void applyTestEntryStatus(
    AggregateV3TypedPlan<Plan, Entry>& target,
    size_t slot,
    Entry fakeEntry) {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  int32_t ignored = OMNI_SUBOP_AGG_OK;
  if (testEntryOverride(slot, &ignored)) {
    target.entry = fakeEntry;
  }
#else
  (void)target;
  (void)slot;
  (void)fakeEntry;
#endif
}

int32_t testSumI64Update(
    const OmniSubOpSumI64Plan*,
    const OmniSubOpSumI64Batch*,
    OmniSubOpAggregateMetrics*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntrySumUpdate);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testSumI64Merge(
    const OmniSubOpSumI64Plan*,
    const OmniSubOpSumI64MergeBatch*,
    OmniSubOpAggregateMetrics*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntrySumMerge);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testSumI64Extract(
    const OmniSubOpSumI64Plan*,
    const OmniSubOpI64ExtractBatch*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntrySumExtract);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testDecimalI64Update(
    const OmniSubOpDecimalSumPlan*,
    const OmniSubOpDecimalSumI64Batch*,
    OmniSubOpAggregateMetrics*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntryDecimalUpdateI64);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testDecimalI128Update(
    const OmniSubOpDecimalSumPlan*,
    const OmniSubOpDecimalSumI128Batch*,
    OmniSubOpAggregateMetrics*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntryDecimalUpdateI128);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testDecimalSoAMerge(
    const OmniSubOpDecimalSumPlan*,
    const OmniSubOpDecimalSumSoAMergeBatch*,
    OmniSubOpAggregateMetrics*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntryDecimalSoAMerge);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testDecimalPartialExtract(
    const OmniSubOpDecimalSumPlan*,
    const OmniSubOpDecimalSumPartialExtractBatch*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntryDecimalPartialExtract);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

int32_t testDecimalExtract(
    const OmniSubOpDecimalSumPlan*,
    const OmniSubOpDecimalSumExtractBatch*) noexcept {
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  return testEntryStatus(kTestEntryDecimalExtract);
#else
  return OMNI_SUBOP_AGG_OK;
#endif
}

using CreateSumI64Update = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpSumOverflowPolicy,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpSumI64Plan**,
    OmniSubOpSumI64UpdateV3*);

using CreateSumI64Merge = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpSumOverflowPolicy,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpSumI64Plan**,
    OmniSubOpSumI64MergeV3*);

using CreateSumI64Extract = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpSumOverflowPolicy,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpSumI64Plan**,
    OmniSubOpSumI64ExtractV3*);

using CreateCountUpdate = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpCountMode,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpCountPlan**,
    OmniSubOpCountUpdateV3*);

using CreateCountMerge = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpCountMode,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpCountPlan**,
    OmniSubOpCountMergeV3*);

using CreateCountExtract = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpCountMode,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpCountPlan**,
    OmniSubOpCountExtractV3*);

using CreateMinMaxI64Update = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpMinMaxKind,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpMinMaxI64Plan**,
    OmniSubOpMinMaxI64UpdateV3*);

using CreateMinMaxI64Merge = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpMinMaxKind,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpMinMaxI64Plan**,
    OmniSubOpMinMaxI64MergeV3*);

using CreateMinMaxI64Extract = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpMinMaxKind,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpMinMaxI64Plan**,
    OmniSubOpMinMaxI64ExtractV3*);

using CreateDecimalI64Update = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpDecimalOverflowPolicy,
    uint8_t,
    uint8_t,
    uint8_t,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpDecimalSumPlan**,
    OmniSubOpDecimalSumI64UpdateV3*);

using CreateDecimalI128Update = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpDecimalOverflowPolicy,
    uint8_t,
    uint8_t,
    uint8_t,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpDecimalSumPlan**,
    OmniSubOpDecimalSumI128UpdateV3*);

using CreateDecimalSoAMerge = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpDecimalSumKind,
    OmniSubOpDecimalOverflowPolicy,
    uint8_t,
    uint8_t,
    uint8_t,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpDecimalSumPlan**,
    OmniSubOpDecimalSumSoAMergeV3*);

using CreateDecimalPartialExtract = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpDecimalSumKind,
    OmniSubOpDecimalOverflowPolicy,
    uint8_t,
    uint8_t,
    uint8_t,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpDecimalSumPlan**,
    OmniSubOpDecimalSumPartialExtractV3*);

using CreateDecimalExtract = int32_t (*)(
    OmniSubOpAggregateProvider*,
    OmniSubOpDecimalSumKind,
    OmniSubOpDecimalOverflowPolicy,
    uint8_t,
    uint8_t,
    uint8_t,
    OmniSubOpBackendPolicy,
    uint32_t,
    const OmniSubOpDecimalSumPlan**,
    OmniSubOpDecimalSumExtractV3*);

using AggregateAbiVersion = int32_t (*)();
using ProviderAbiVersion = int32_t (*)(const OmniSubOpAggregateProvider*);
using ProviderOpen = int32_t (*)(OmniSubOpAggregateProvider**);
using ProviderClose = int32_t (*)(OmniSubOpAggregateProvider*);
using PlanRelease = int32_t (*)(
    const OmniSubOpAggregatePlanHeader*) noexcept;

struct ProviderApi {
  AggregateAbiVersion abiVersion{nullptr};
  ProviderAbiVersion providerAbiVersion{nullptr};
  ProviderOpen open{nullptr};
  ProviderClose close{nullptr};
  PlanRelease releasePlan{nullptr};

  CreateSumI64Update createSumI64Update{nullptr};
  CreateSumI64Merge createSumI64Merge{nullptr};
  CreateSumI64Extract createSumI64Extract{nullptr};
  CreateCountUpdate createCountUpdate{nullptr};
  CreateCountMerge createCountMerge{nullptr};
  CreateCountExtract createCountExtract{nullptr};
  CreateMinMaxI64Update createMinMaxI64Update{nullptr};
  CreateMinMaxI64Merge createMinMaxI64Merge{nullptr};
  CreateMinMaxI64Extract createMinMaxI64Extract{nullptr};
  CreateDecimalI64Update createDecimalI64Update{nullptr};
  CreateDecimalI128Update createDecimalI128Update{nullptr};
  CreateDecimalSoAMerge createDecimalSoAMerge{nullptr};
  CreateDecimalPartialExtract createDecimalPartialExtract{nullptr};
  CreateDecimalExtract createDecimalExtract{nullptr};
};

struct ProviderState {
  OmniSubOpAggregateProvider* provider{nullptr};
  ProviderApi api;
  OmniSubOpAggregateProviderDestroyerV3 destroy{nullptr};
  void* library{nullptr};

  ~ProviderState() {
    if (provider != nullptr) {
      if (destroy != nullptr) {
        destroy(provider);
      } else if (api.close != nullptr) {
        api.close(provider);
      }
    }
    if (library != nullptr) {
      dlclose(library);
    }
  }
};

std::mutex& providerMutex() {
  static std::mutex mutex;
  return mutex;
}

std::shared_ptr<ProviderState>& providerState() {
  static std::shared_ptr<ProviderState> provider;
  return provider;
}

const OmniSubOpAggregatePluginDesc*& registeredDescriptor() {
  static const OmniSubOpAggregatePluginDesc* descriptor{nullptr};
  return descriptor;
}

void* openOmniSubOpLibrary() {
  const char* explicitPath = std::getenv("OMNI_SUBOP_LIBRARY");
  if (explicitPath != nullptr && explicitPath[0] != '\0') {
    return dlopen(explicitPath, RTLD_NOW | RTLD_LOCAL);
  }
  return dlopen("libomni_subop.so", RTLD_NOW | RTLD_LOCAL);
}

template <typename T>
T resolveSymbol(void* library, const char* name) {
  void* symbol = nullptr;
  if (library != nullptr) {
    symbol = dlsym(library, name);
  }
  if (symbol == nullptr) {
    symbol = dlsym(RTLD_DEFAULT, name);
  }
  return reinterpret_cast<T>(symbol);
}

ProviderApi loadProviderApi(void* library) {
  ProviderApi api;
  api.abiVersion = resolveSymbol<AggregateAbiVersion>(
      library, "omni_subop_aggregate_abi_version_v3");
  api.providerAbiVersion = resolveSymbol<ProviderAbiVersion>(
      library, "omni_subop_aggregate_provider_abi_version_v3");
  api.open = resolveSymbol<ProviderOpen>(
      library, "omni_subop_aggregate_provider_open_v3");
  api.close = resolveSymbol<ProviderClose>(
      library, "omni_subop_aggregate_provider_close_v3");
  api.releasePlan = resolveSymbol<PlanRelease>(
      library, "omni_subop_aggregate_plan_release_v3");
  api.createSumI64Update = resolveSymbol<CreateSumI64Update>(
      library, "omni_subop_provider_create_sum_i64_update_plan_v3");
  api.createSumI64Merge = resolveSymbol<CreateSumI64Merge>(
      library, "omni_subop_provider_create_sum_i64_merge_plan_v3");
  api.createSumI64Extract = resolveSymbol<CreateSumI64Extract>(
      library, "omni_subop_provider_create_sum_i64_extract_plan_v3");
  api.createCountUpdate = resolveSymbol<CreateCountUpdate>(
      library, "omni_subop_provider_create_count_update_plan_v3");
  api.createCountMerge = resolveSymbol<CreateCountMerge>(
      library, "omni_subop_provider_create_count_merge_plan_v3");
  api.createCountExtract = resolveSymbol<CreateCountExtract>(
      library, "omni_subop_provider_create_count_extract_plan_v3");
  api.createMinMaxI64Update = resolveSymbol<CreateMinMaxI64Update>(
      library, "omni_subop_provider_create_min_max_i64_update_plan_v3");
  api.createMinMaxI64Merge = resolveSymbol<CreateMinMaxI64Merge>(
      library, "omni_subop_provider_create_min_max_i64_merge_plan_v3");
  api.createMinMaxI64Extract = resolveSymbol<CreateMinMaxI64Extract>(
      library, "omni_subop_provider_create_min_max_i64_extract_plan_v3");
  api.createDecimalI64Update = resolveSymbol<CreateDecimalI64Update>(
      library, "omni_subop_provider_create_decimal_sum_i64_update_plan_v3");
  api.createDecimalI128Update = resolveSymbol<CreateDecimalI128Update>(
      library, "omni_subop_provider_create_decimal_sum_i128_update_plan_v3");
  api.createDecimalSoAMerge = resolveSymbol<CreateDecimalSoAMerge>(
      library,
      "omni_subop_provider_create_decimal_sum_soa_merge_plan_v3");
  api.createDecimalPartialExtract =
      resolveSymbol<CreateDecimalPartialExtract>(
          library,
          "omni_subop_provider_create_decimal_sum_partial_extract_plan_v3");
  api.createDecimalExtract = resolveSymbol<CreateDecimalExtract>(
      library, "omni_subop_provider_create_decimal_sum_extract_plan_v3");
  return api;
}

bool validateLibraryAbi(const ProviderApi& api, const char* source) {
  if (api.abiVersion == nullptr) {
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator ABI check failed for " << source
        << ": omni_subop_aggregate_abi_version_v3 is missing; "
           "using native aggregate paths";
    return false;
  }
  const auto version = api.abiVersion();
  if (version != static_cast<int32_t>(OMNI_SUBOP_AGGREGATE_ABI_VERSION)) {
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator ABI mismatch for " << source << ": library reports "
        << version << ", headers require " << OMNI_SUBOP_AGGREGATE_ABI_VERSION
        << "; using native aggregate paths";
    return false;
  }
  return true;
}

bool validateProviderAbi(
    const ProviderApi& api,
    const OmniSubOpAggregateProvider* provider) {
  if (api.providerAbiVersion == nullptr) {
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator provider ABI check failed: "
           "omni_subop_aggregate_provider_abi_version_v3 is missing";
    return false;
  }
  const auto version = api.providerAbiVersion(provider);
  if (version != static_cast<int32_t>(OMNI_SUBOP_AGGREGATE_ABI_VERSION)) {
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator provider ABI mismatch: provider reports " << version
        << ", headers require " << OMNI_SUBOP_AGGREGATE_ABI_VERSION;
    return false;
  }
  return true;
}
std::shared_ptr<ProviderState> loadNativeProviderLocked() {
  auto& provider = providerState();
  if (provider != nullptr) {
    return provider;
  }

  void* library = openOmniSubOpLibrary();
  auto api = loadProviderApi(library);
  if (!validateLibraryAbi(api, "libomni_subop.so") ||
      api.open == nullptr || api.close == nullptr ||
      api.releasePlan == nullptr || api.providerAbiVersion == nullptr) {
    if (library != nullptr) {
      dlclose(library);
    }
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator aggregate v3 enabled, but libomni_subop.so "
           "does not expose the provider lifecycle API; using native aggregate paths";
    return nullptr;
  }

  auto state = std::make_shared<ProviderState>();
  state->api = api;
  state->library = library;
  const auto status = api.open(&state->provider);
  if (status != OMNI_SUBOP_AGG_OK || state->provider == nullptr ||
      !validateProviderAbi(api, state->provider)) {
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator aggregate v3 provider open failed with status "
        << status << "; using native aggregate paths";
    return nullptr;
  }
  provider = std::move(state);
  return provider;
}

std::shared_ptr<ProviderState> getProvider() {
  std::lock_guard<std::mutex> lock(providerMutex());
  if (registeredDescriptor() != nullptr && providerState() != nullptr) {
    return providerState();
  }
  return loadNativeProviderLocked();
}

void requirePlanCreator(bool available, const char* operatorName) {
  if (!available) {
    LOG_FIRST_N(WARNING, 1)
        << "OmniSubOperator aggregate v3 has no " << operatorName
        << " provider entry yet; this operator remains on its native path";
  }
}

template <typename Creator, typename Plan, typename Entry, typename... Args>
int32_t invokePlanCreator(
    Creator creator,
    size_t testSlot,
    const std::shared_ptr<ProviderState>& provider,
    Plan** plan,
    Entry* entry,
    Args&&... args) {
  const auto status = creator(std::forward<Args>(args)..., plan, entry);
#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
  switch (testCreatorResult(testSlot)) {
    case aggregateV3TestHooks::AggregateV3TestCreatorResult::ReturnOkWithNullPlan:
      if (*plan != nullptr && provider != nullptr &&
          provider->api.releasePlan != nullptr) {
        provider->api.releasePlan(&(*plan)->header);
      }
      *plan = nullptr;
      break;
    case aggregateV3TestHooks::AggregateV3TestCreatorResult::ReturnOkWithNullEntry:
      *entry = nullptr;
      break;
    case aggregateV3TestHooks::AggregateV3TestCreatorResult::Valid:
      break;
  }
#else
  (void)testSlot;
  (void)provider;
#endif
  return status;
}

bool planCreationStatus(int32_t status, const char* operatorName) {
  switch (classifyAggregateV3PlanCreationStatus(status)) {
    case AggregateV3PlanCreationAction::Created:
      return true;
    case AggregateV3PlanCreationAction::NativeFallback:
      LOG_FIRST_N(WARNING, 1)
          << "OmniSubOperator aggregate v3 " << operatorName
          << " plan is unsupported; this operator remains on its native path";
      return false;
    case AggregateV3PlanCreationAction::Reject:
      break;
  }
  VELOX_FAIL(
      "OmniSubOperator aggregate v3 {} plan creation failed with status {}",
      operatorName,
      status);
}

template <typename Plan, typename Entry>
bool planCreationStatus(
    int32_t status,
    const char* operatorName,
    const std::shared_ptr<ProviderState>& provider,
    const Plan* plan,
    Entry entry) {
  if (status == OMNI_SUBOP_AGG_OK && (plan == nullptr || entry == nullptr)) {
    if (plan != nullptr && provider != nullptr &&
        provider->api.releasePlan != nullptr) {
      provider->api.releasePlan(&plan->header);
    }
    VELOX_FAIL(
        "OmniSubOperator aggregate v3 {} plan creation returned success with "
        "a null {}; refusing to use the provider",
        operatorName,
        plan == nullptr ? "plan" : "entry");
  }
  return planCreationStatus(status, operatorName);
}

AggregateV3PlanHandle makeHandle(
    const std::shared_ptr<ProviderState>& provider,
    const OmniSubOpAggregatePlanHeader* plan) {
  if (plan == nullptr || provider == nullptr ||
      provider->api.releasePlan == nullptr) {
    return {};
  }
  return AggregateV3PlanHandle(
      std::static_pointer_cast<void>(provider),
      plan,
      provider->api.releasePlan);
}

template <typename Plan, typename Entry>
void assignPlan(
    AggregateV3TypedPlan<Plan, Entry>& target,
    const std::shared_ptr<ProviderState>& provider,
    const OmniSubOpAggregatePlanHeader* plan,
    Entry entry) {
  // Every public typed plan starts with OmniSubOpAggregatePlanHeader. The
  // provider returns a pointer to the typed plan; makeHandle stores its common
  // header for release, and this cast restores the typed view.
  static_assert(std::is_standard_layout_v<Plan>);
  static_assert(offsetof(Plan, header) == 0);
  target.ownedPlan.reset();
  target.handle = makeHandle(provider, plan);
  target.plan = target.handle ? reinterpret_cast<const Plan*>(plan) : nullptr;
  target.entry = target.handle ? entry : nullptr;
}

template <typename Plan, typename Entry>
void assignOwnedPlan(
    AggregateV3TypedPlan<Plan, Entry>& target,
    const std::shared_ptr<ProviderState>& provider,
    Plan planValue,
    const OmniSubOpAggregatePlanHeader* providerPlan,
    Entry entry) {
  static_assert(std::is_standard_layout_v<Plan>);
  static_assert(std::is_trivially_copyable_v<Plan>);
  static_assert(offsetof(Plan, header) == 0);
  auto handle = makeHandle(provider, providerPlan);
  if (!handle || entry == nullptr) {
    return;
  }
  target.ownedPlan = std::make_unique<Plan>(std::move(planValue));
  target.plan = target.ownedPlan.get();
  target.entry = entry;
  target.handle = std::move(handle);
}

} // namespace

#ifdef VELOX_OMNI_SUBOP_AGGREGATE_V3_TESTING
namespace aggregateV3TestHooks {
void setMissingAggregateV3Creator(
    AggregateV3TestCreator creator,
    bool missing) {
  const auto slot = static_cast<size_t>(creator);
  VELOX_CHECK_LT(slot, kTestCreatorCount);
  testMissingCreators()[slot].store(missing, std::memory_order_relaxed);
}

void setAggregateV3CreatorResult(
    AggregateV3TestCreator creator,
    AggregateV3TestCreatorResult result) {
  const auto slot = static_cast<size_t>(creator);
  VELOX_CHECK_LT(slot, kTestCreatorCount);
  testCreatorResults()[slot].store(
      static_cast<uint8_t>(result), std::memory_order_relaxed);
}

void setAggregateV3EntryStatus(
    AggregateV3TestEntry entry,
    bool enabled,
    int32_t status) {
  const auto slot = static_cast<size_t>(entry);
  VELOX_CHECK_LT(slot, kTestEntryCount);
  testEntryStatusValues()[slot].store(status, std::memory_order_relaxed);
  testEntryStatusEnabled()[slot].store(enabled, std::memory_order_relaxed);
}

void resetAggregateV3TestHooks() {
  for (auto& value : testMissingCreators()) {
    value.store(false, std::memory_order_relaxed);
  }
  for (auto& value : testCreatorResults()) {
    value.store(
        static_cast<uint8_t>(AggregateV3TestCreatorResult::Valid),
        std::memory_order_relaxed);
  }
  for (auto& value : testEntryStatusEnabled()) {
    value.store(false, std::memory_order_relaxed);
  }
  for (auto& value : testEntryStatusValues()) {
    value.store(0, std::memory_order_relaxed);
  }
}
} // namespace aggregateV3TestHooks
#endif

AggregateV3PlanHandle::~AggregateV3PlanHandle() {
  reset();
}

AggregateV3PlanHandle::AggregateV3PlanHandle(
    std::shared_ptr<void> provider,
    const OmniSubOpAggregatePlanHeader* plan,
    ReleasePlanFn releasePlan)
    : provider_(std::move(provider)),
      plan_(plan),
      releasePlan_(releasePlan) {}

AggregateV3PlanHandle::AggregateV3PlanHandle(
    AggregateV3PlanHandle&& other) noexcept
    : provider_(std::move(other.provider_)),
      plan_(std::exchange(other.plan_, nullptr)),
      releasePlan_(std::exchange(other.releasePlan_, nullptr)) {}

AggregateV3PlanHandle& AggregateV3PlanHandle::operator=(
    AggregateV3PlanHandle&& other) noexcept {
  if (this != &other) {
    reset();
    provider_ = std::move(other.provider_);
    plan_ = std::exchange(other.plan_, nullptr);
    releasePlan_ = std::exchange(other.releasePlan_, nullptr);
  }
  return *this;
}

void AggregateV3PlanHandle::reset() {
  if (plan_ != nullptr && releasePlan_ != nullptr) {
    releasePlan_(plan_);
  }
  plan_ = nullptr;
  releasePlan_ = nullptr;
  provider_.reset();
}

bool aggregateV3Enabled(
    const core::QueryConfig& config,
    const std::string& configKey,
    const std::string& implementationConfigKey,
    const std::string& legacyConfigKey) {
  // QueryConfig has no public valueExists(); query each key independently so an
  // unused alias is never parsed eagerly. Canonical global/backend/metrics keys
  // fall back to their implementation aliases only when absent.
  const auto raw = config.rawConfigsCopy();
  auto readBool = [&](const std::string& key) -> std::optional<bool> {
    if (raw.find(key) == raw.end()) {
      return std::nullopt;
    }
    return config.get<bool>(key, false);
  };

  auto global = readBool("omni_subop.aggregate.enabled");
  const char* globalSource = "canonical";
  if (!global.has_value()) {
    global = readBool("omni_subop.aggregate_v3.enabled");
    globalSource = "implementation";
  }
  if (!global.has_value()) {
    globalSource = "absent";
  }

  const bool globalEnabled = global.value_or(false);
  if (!globalEnabled) {
    LOG(INFO) << "OmniSubOperator v3 gate resolved: family=" << configKey
              << " global_source=" << globalSource
              << " global=false"
              << " family_source=not_evaluated"
              << " family=false"
              << " legacy_or=false"
              << " effective=false";
    return false;
  }

  auto family = readBool(configKey);
  const char* familySource = "canonical";
  if (!family.has_value() && !implementationConfigKey.empty()) {
    family = readBool(implementationConfigKey);
    familySource = "implementation";
  }
  if (!family.has_value()) {
    familySource = "absent";
  }

  bool enabled = family.value_or(false);
  bool legacyEnabled = false;
  // Legacy family aliases are OR-switches. Avoid parsing a legacy alias when
  // a higher-precedence family key already selected v3.
  if (!enabled && !legacyConfigKey.empty()) {
    legacyEnabled = readBool(legacyConfigKey).value_or(false);
    enabled = legacyEnabled;
  }
  LOG(INFO) << "OmniSubOperator v3 gate resolved: family=" << configKey
            << " global_source=" << globalSource << " global=true"
            << " family_source=" << familySource
            << " family=" << (family.value_or(false) ? "true" : "false")
            << " legacy_or=" << (legacyEnabled ? "true" : "false")
            << " effective=" << (enabled ? "true" : "false");
  return enabled;
}

AggregateV3PlanCreationAction classifyAggregateV3PlanCreationStatus(
    int32_t status) {
  if (status == OMNI_SUBOP_AGG_OK) {
    return AggregateV3PlanCreationAction::Created;
  }
  if (status == OMNI_SUBOP_AGG_UNSUPPORTED_BEFORE_WRITE) {
    return AggregateV3PlanCreationAction::NativeFallback;
  }
  return AggregateV3PlanCreationAction::Reject;
}
OmniSubOpBackendPolicy aggregateV3Backend(
    const core::QueryConfig& config) {
  const auto raw = config.rawConfigsCopy();
  auto backend = std::string{"auto"};
  if (raw.find("omni_subop.backend") != raw.end()) {
    backend = config.get<std::string>("omni_subop.backend", "auto");
  } else if (raw.find("omni_subop.aggregate_v3.backend") != raw.end()) {
    backend = config.get<std::string>("omni_subop.aggregate_v3.backend", "auto");
  }
  if (backend == "auto") {
    return OMNI_SUBOP_BACKEND_AUTO;
  }
  if (backend == "scalar") {
    return OMNI_SUBOP_BACKEND_SCALAR;
  }
  VELOX_USER_FAIL(
      "Unsupported OmniSubOperator aggregate backend '{}'; "
      "expected auto or scalar",
      backend);
}

uint32_t aggregateV3PlanFlags(const core::QueryConfig& config) {
  const auto raw = config.rawConfigsCopy();
  bool metrics = false;
  if (raw.find("omni_subop.metrics.enabled") != raw.end()) {
    metrics = config.get<bool>("omni_subop.metrics.enabled", false);
  } else if (raw.find("omni_subop.aggregate_v3.metrics") != raw.end()) {
    metrics = config.get<bool>("omni_subop.aggregate_v3.metrics", false);
  }
  return metrics ? static_cast<uint32_t>(OMNI_SUBOP_PLAN_METRICS) : 0u;
}

OmniSubOpSumOverflowPolicy aggregateV3SumPolicy(
    const core::QueryConfig& config) {
  const auto policy =
      config.get<std::string>("omni_subop.sum_i64.overflow_policy", "wrap");
  if (policy == "wrap") {
    return OMNI_SUBOP_SUM_WRAP;
  }
  if (policy == "checked") {
    return OMNI_SUBOP_SUM_CHECKED;
  }
  VELOX_USER_FAIL(
      "Unsupported omni_subop.sum_i64.overflow_policy '{}'; "
      "expected wrap or checked",
      policy);
}

OmniSubOpDecimalOverflowPolicy aggregateV3DecimalPolicy(
    const core::QueryConfig& config) {
  const auto policy = config.get<std::string>(
      "omni_subop.decimal_sum.overflow_policy", "wrap_track");
  if (policy == "wrap_track") {
    return OMNI_SUBOP_DECIMAL_WRAP_TRACK;
  }
  if (policy == "strict_null") {
    return OMNI_SUBOP_DECIMAL_STRICT_NULL;
  }
  VELOX_USER_FAIL(
      "Unsupported omni_subop.decimal_sum.overflow_policy '{}'; "
      "expected wrap_track or strict_null",
      policy);
}

template <typename Plan, typename Entry>
bool planCreationStatusForSumPolicy(
    int32_t status,
    const char* operatorName,
    OmniSubOpSumOverflowPolicy policy,
    const std::shared_ptr<ProviderState>& provider,
    const Plan* plan,
    Entry entry) {
  if (planCreationStatus(status, operatorName, provider, plan, entry)) {
    return true;
  }
  if (policy == OMNI_SUBOP_SUM_CHECKED) {
    VELOX_USER_FAIL(
        "Checked int64 SUM was requested, but the OmniSubOperator v3 {} "
        "plan is unavailable; refusing to fall back to wrapping native SUM",
        operatorName);
  }
  return false;
}
AggregateV3SumI64Plans createSumI64Plans(
    core::AggregationNode::Step step,
    const core::QueryConfig& config) {
  AggregateV3SumI64Plans plans;
  if (!aggregateV3Enabled(
          config,
          "omni_subop.sum_i64.enabled",
          "omni_subop.sum_i64_v3.enabled",
          "omni_subop.sum_enabled")) {
    return plans;
  }

  const auto policy = aggregateV3SumPolicy(config);
  plans.policy = policy;
  auto provider = getProvider();
  if (provider == nullptr) {
    if (policy == OMNI_SUBOP_SUM_CHECKED) {
      VELOX_USER_FAIL(
          "Checked int64 SUM was requested, but the OmniSubOperator v3 "
          "provider is unavailable; refusing to fall back to wrapping native SUM");
    }
    return plans;
  }
  // AggregateInfo maps both partial and intermediate phases to kPartial.
  // Bind raw and merge entries together so an intermediate aggregate can
  // consume the row-shaped merge input as well as a single/raw input.
  const bool needUpdate = true;
  const bool needMerge = true;
  (void)step;
  const bool updateCreatorAvailable = !needUpdate ||
      creatorAvailable(
          provider->api.createSumI64Update != nullptr,
          kTestCreatorSumUpdate);
  const bool mergeCreatorAvailable = !needMerge ||
      creatorAvailable(
          provider->api.createSumI64Merge != nullptr,
          kTestCreatorSumMerge);
  const bool extractCreatorAvailable = creatorAvailable(
      provider->api.createSumI64Extract != nullptr,
      kTestCreatorSumExtract);
  if (needUpdate) {
    requirePlanCreator(updateCreatorAvailable, "SUM i64 update");
  }
  if (needMerge) {
    requirePlanCreator(mergeCreatorAvailable, "SUM i64 merge");
  }
  requirePlanCreator(extractCreatorAvailable, "SUM i64 extract");
  if (!updateCreatorAvailable || !mergeCreatorAvailable ||
      !extractCreatorAvailable) {
    if (policy == OMNI_SUBOP_SUM_CHECKED) {
      VELOX_USER_FAIL(
          "Checked int64 SUM was requested, but a required v3 plan creator "
          "is unavailable; refusing to fall back to wrapping native SUM");
    }
    return plans;
  }

  plans.options.flags = aggregateV3PlanFlags(config);
  const auto backend = aggregateV3Backend(config);

  if (needUpdate) {
    const OmniSubOpSumI64Plan* updatePlan = nullptr;
    OmniSubOpSumI64UpdateV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createSumI64Update,
        kTestCreatorSumUpdate,
        provider,
        &updatePlan,
        &entry,
        provider->provider,
        policy,
        backend,
        plans.options.flags);
    if (!planCreationStatusForSumPolicy(
            status, "SUM i64 update", policy, provider, updatePlan, entry)) {
      return {};
    }
    assignPlan(plans.update, provider, &updatePlan->header, entry);
    applyTestEntryStatus(
        plans.update, kTestEntrySumUpdate, &testSumI64Update);
  }
  if (needMerge) {
    const OmniSubOpSumI64Plan* mergePlan = nullptr;
    OmniSubOpSumI64MergeV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createSumI64Merge,
        kTestCreatorSumMerge,
        provider,
        &mergePlan,
        &entry,
        provider->provider,
        policy,
        backend,
        plans.options.flags);
    if (!planCreationStatusForSumPolicy(
            status, "SUM i64 merge", policy, provider, mergePlan, entry)) {
      return {};
    }
    assignPlan(plans.merge, provider, &mergePlan->header, entry);
    applyTestEntryStatus(
        plans.merge, kTestEntrySumMerge, &testSumI64Merge);
  }

  const OmniSubOpSumI64Plan* extractPlan = nullptr;
  OmniSubOpSumI64ExtractV3 extractEntry = nullptr;
  const auto extractStatus = invokePlanCreator(
      provider->api.createSumI64Extract,
      kTestCreatorSumExtract,
      provider,
      &extractPlan,
      &extractEntry,
      provider->provider,
      policy,
      backend,
      plans.options.flags);
  if (!planCreationStatusForSumPolicy(
          extractStatus,
          "SUM i64 extract",
          policy,
          provider,
          extractPlan,
          extractEntry)) {
    return {};
  }
  assignPlan(plans.extract, provider, &extractPlan->header, extractEntry);
  applyTestEntryStatus(
      plans.extract, kTestEntrySumExtract, &testSumI64Extract);
  LOG(INFO) << "OmniSubOperator v3 plan created: family=sum_i64 step="
            << static_cast<int>(step) << " backend="
            << static_cast<int>(backend) << " flags="
            << plans.options.flags;
  return plans;
}

AggregateV3CountPlans createCountPlans(
    core::AggregationNode::Step step,
    bool countAll,
    const core::QueryConfig& config) {
  AggregateV3CountPlans plans;
  if (!aggregateV3Enabled(
          config,
          "omni_subop.count.enabled",
          "omni_subop.count_v3.enabled")) {
    return plans;
  }

  auto provider = getProvider();
  if (provider == nullptr) {
    return plans;
  }
  if (isRawInput(step)) {
    requirePlanCreator(
        provider->api.createCountUpdate != nullptr, "COUNT update");
  } else {
    requirePlanCreator(
        provider->api.createCountMerge != nullptr, "COUNT merge");
  }
  requirePlanCreator(
      provider->api.createCountExtract != nullptr, "COUNT extract");
  if ((isRawInput(step) && provider->api.createCountUpdate == nullptr) ||
      (!isRawInput(step) && provider->api.createCountMerge == nullptr) ||
      provider->api.createCountExtract == nullptr) {
    return plans;
  }

  plans.options.flags = aggregateV3PlanFlags(config);
  const auto backend = aggregateV3Backend(config);
  const auto mode = countAll ? OMNI_SUBOP_COUNT_ALL : OMNI_SUBOP_COUNT_EXPR;

  const OmniSubOpCountPlan* updatePlan = nullptr;
  if (isRawInput(step)) {
    OmniSubOpCountUpdateV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createCountUpdate,
        kTestCreatorCount,
        provider,
        &updatePlan,
        &entry,
        provider->provider,
        mode,
        backend,
        plans.options.flags);
    if (!planCreationStatus(
            status, "COUNT update", provider, updatePlan, entry)) {
      return {};
    }
    assignPlan(plans.update, provider, &updatePlan->header, entry);
  } else {
    OmniSubOpCountMergeV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createCountMerge,
        kTestCreatorCount,
        provider,
        &updatePlan,
        &entry,
        provider->provider,
        mode,
        backend,
        plans.options.flags);
    if (!planCreationStatus(
            status, "COUNT merge", provider, updatePlan, entry)) {
      return {};
    }
    assignPlan(plans.merge, provider, &updatePlan->header, entry);
  }

  const OmniSubOpCountPlan* extractPlan = nullptr;
  OmniSubOpCountExtractV3 extractEntry = nullptr;
  const auto extractStatus = invokePlanCreator(
      provider->api.createCountExtract,
      kTestCreatorCount,
      provider,
      &extractPlan,
      &extractEntry,
      provider->provider,
      mode,
      backend,
      plans.options.flags);
  if (!planCreationStatus(
          extractStatus, "COUNT extract", provider, extractPlan, extractEntry)) {
    return {};
  }
  assignPlan(plans.extract, provider, &extractPlan->header, extractEntry);
  LOG(INFO) << "OmniSubOperator v3 plan created: family=count step="
            << static_cast<int>(step) << " backend="
            << static_cast<int>(backend) << " flags="
            << plans.options.flags << " count_all=" << countAll;
  return plans;
}

AggregateV3MinMaxI64Plans createMinMaxI64Plans(
    core::AggregationNode::Step step,
    OmniSubOpMinMaxKind kind,
    const core::QueryConfig& config) {
  AggregateV3MinMaxI64Plans plans;
  if (!aggregateV3Enabled(
          config,
          "omni_subop.min_max_i64.enabled",
          "omni_subop.minmax_i64_v3.enabled",
          "omni_subop.minmax_enabled")) {
    return plans;
  }

  auto provider = getProvider();
  if (provider == nullptr) {
    return plans;
  }
  if (isRawInput(step)) {
    requirePlanCreator(
        provider->api.createMinMaxI64Update != nullptr,
        "MIN/MAX i64 update");
  } else {
    requirePlanCreator(
        provider->api.createMinMaxI64Merge != nullptr,
        "MIN/MAX i64 merge");
  }
  requirePlanCreator(
      provider->api.createMinMaxI64Extract != nullptr,
      "MIN/MAX i64 extract");
  if ((isRawInput(step) && provider->api.createMinMaxI64Update == nullptr) ||
      (!isRawInput(step) && provider->api.createMinMaxI64Merge == nullptr) ||
      provider->api.createMinMaxI64Extract == nullptr) {
    return plans;
  }

  plans.options.flags = aggregateV3PlanFlags(config);
  const auto backend = aggregateV3Backend(config);

  const OmniSubOpMinMaxI64Plan* updatePlan = nullptr;
  if (isRawInput(step)) {
    OmniSubOpMinMaxI64UpdateV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createMinMaxI64Update,
        kTestCreatorCount,
        provider,
        &updatePlan,
        &entry,
        provider->provider,
        kind,
        backend,
        plans.options.flags);
    if (!planCreationStatus(
            status, "MIN/MAX i64 update", provider, updatePlan, entry)) {
      return {};
    }
    assignPlan(plans.update, provider, &updatePlan->header, entry);
  } else {
    OmniSubOpMinMaxI64MergeV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createMinMaxI64Merge,
        kTestCreatorCount,
        provider,
        &updatePlan,
        &entry,
        provider->provider,
        kind,
        backend,
        plans.options.flags);
    if (!planCreationStatus(
            status, "MIN/MAX i64 merge", provider, updatePlan, entry)) {
      return {};
    }
    assignPlan(plans.merge, provider, &updatePlan->header, entry);
  }

  const OmniSubOpMinMaxI64Plan* extractPlan = nullptr;
  OmniSubOpMinMaxI64ExtractV3 extractEntry = nullptr;
  const auto extractStatus = invokePlanCreator(
      provider->api.createMinMaxI64Extract,
      kTestCreatorCount,
      provider,
      &extractPlan,
      &extractEntry,
      provider->provider,
      kind,
      backend,
      plans.options.flags);
  if (!planCreationStatus(
          extractStatus,
          "MIN/MAX i64 extract",
          provider,
          extractPlan,
          extractEntry)) {
    return {};
  }
  assignPlan(plans.extract, provider, &extractPlan->header, extractEntry);
  LOG(INFO) << "OmniSubOperator v3 plan created: family=min_max_i64 step="
            << static_cast<int>(step) << " backend="
            << static_cast<int>(backend) << " flags="
            << plans.options.flags << " kind="
            << static_cast<int>(kind);
  return plans;
}

template <typename Plan, typename Entry>
bool planCreationStatusForDecimalPolicy(
    int32_t status,
    const char* operatorName,
    OmniSubOpDecimalOverflowPolicy policy,
    const std::shared_ptr<ProviderState>& provider,
    const Plan* plan,
    Entry entry) {
  if (planCreationStatus(status, operatorName, provider, plan, entry)) {
    return true;
  }
  if (policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
    VELOX_USER_FAIL(
        "Strict-null decimal SUM was requested, but the OmniSubOperator v3 {} "
        "plan is unavailable; refusing to fall back to a different overflow "
        "policy",
        operatorName);
  }
  return false;
}
AggregateV3DecimalSumPlans createDecimalSumPlans(
    core::AggregationNode::Step step,
    bool shortDecimal,
    uint8_t resultPrecision,
    uint8_t inputScale,
    uint8_t accumulatorScale,
    const core::QueryConfig& config) {
  AggregateV3DecimalSumPlans plans;
  if (!aggregateV3Enabled(
          config,
          "omni_subop.decimal_sum.enabled",
          "omni_subop.decimal_sum_v3.enabled")) {
    return plans;
  }

  const auto policy = aggregateV3DecimalPolicy(config);
  plans.policy = policy;
  auto provider = getProvider();
  if (provider == nullptr) {
    if (policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
      VELOX_USER_FAIL(
          "Strict-null decimal SUM was requested, but the OmniSubOperator v3 "
          "provider is unavailable; refusing to fall back to a different overflow policy");
    }
    return plans;
  }

  // AggregateInfo maps both partial and intermediate phases to kPartial.
  // Bind all phase entries so one aggregate object can service raw, merge,
  // partial extraction, and final extraction paths.
  const bool needUpdate = true;
  const bool needMerge = true;
  (void)step;
  const bool needPartialExtract = true;
  const bool needExtract = true;
  plans.scaleDelta = static_cast<int16_t>(accumulatorScale) -
      static_cast<int16_t>(inputScale);
  const bool useI64Update = shortDecimal && plans.scaleDelta == 0;

  const bool updateCreatorAvailable = creatorAvailable(
      useI64Update
          ? provider->api.createDecimalI64Update != nullptr
          : provider->api.createDecimalI128Update != nullptr,
      useI64Update ? kTestCreatorDecimalUpdateI64
                   : kTestCreatorDecimalUpdateI128);
  const bool mergeCreatorAvailable = creatorAvailable(
      provider->api.createDecimalSoAMerge != nullptr,
      kTestCreatorDecimalSoAMerge);
  const bool partialExtractCreatorAvailable = creatorAvailable(
      provider->api.createDecimalPartialExtract != nullptr,
      kTestCreatorDecimalPartialExtract);
  const bool extractCreatorAvailable = creatorAvailable(
      provider->api.createDecimalExtract != nullptr,
      kTestCreatorDecimalExtract);
  requirePlanCreator(
      updateCreatorAvailable,
      useI64Update ? "decimal SUM i64 update"
                   : "decimal SUM i128 update");
  requirePlanCreator(mergeCreatorAvailable, "decimal SUM SoA merge");
  requirePlanCreator(
      partialExtractCreatorAvailable, "decimal SUM partial extract");
  requirePlanCreator(extractCreatorAvailable, "decimal SUM extract");
  if (!updateCreatorAvailable || !mergeCreatorAvailable ||
      !partialExtractCreatorAvailable || !extractCreatorAvailable) {
    if (policy == OMNI_SUBOP_DECIMAL_STRICT_NULL) {
      VELOX_USER_FAIL(
          "Strict-null decimal SUM was requested, but a required v3 plan "
          "creator is unavailable; refusing to fall back to a different overflow policy");
    }
    return plans;
  }

  plans.options.flags = aggregateV3PlanFlags(config);
  const auto backend = aggregateV3Backend(config);

  const OmniSubOpDecimalSumPlan* updatePlan = nullptr;
  if (needUpdate) {
    if (useI64Update) {
      OmniSubOpDecimalSumI64UpdateV3 entry = nullptr;
      const auto status = invokePlanCreator(
          provider->api.createDecimalI64Update,
          kTestCreatorDecimalUpdateI64,
          provider,
          &updatePlan,
          &entry,
          provider->provider,
          policy,
          resultPrecision,
          accumulatorScale,
          accumulatorScale,
          backend,
          plans.options.flags);
      if (!planCreationStatusForDecimalPolicy(
              status,
              "decimal SUM i64 update",
              policy,
              provider,
              updatePlan,
              entry)) {
        return {};
      }
      // The I64 entry consumes a Decimal64 input column, while the Velox
      // accumulator state remains a 128-bit AccumulatorType. Overlay only the
      // semantic state kind; the provider still owns the original plan.
      auto adaptedPlan =
          *reinterpret_cast<const OmniSubOpDecimalSumPlan*>(updatePlan);
      adaptedPlan.accumulator_kind = OMNI_SUBOP_DECIMAL_SUM_I128;
      assignOwnedPlan(
          plans.updateI64,
          provider,
          std::move(adaptedPlan),
          &updatePlan->header,
          entry);
      applyTestEntryStatus(
          plans.updateI64,
          kTestEntryDecimalUpdateI64,
          &testDecimalI64Update);
    } else {
      OmniSubOpDecimalSumI128UpdateV3 entry = nullptr;
      const auto status = invokePlanCreator(
          provider->api.createDecimalI128Update,
          kTestCreatorDecimalUpdateI128,
          provider,
          &updatePlan,
          &entry,
          provider->provider,
          policy,
          resultPrecision,
          accumulatorScale,
          accumulatorScale,
          backend,
          plans.options.flags);
      if (!planCreationStatusForDecimalPolicy(
              status,
              "decimal SUM i128 update",
              policy,
              provider,
              updatePlan,
              entry)) {
        return {};
      }
      assignPlan(plans.updateI128, provider, &updatePlan->header, entry);
      applyTestEntryStatus(
          plans.updateI128,
          kTestEntryDecimalUpdateI128,
          &testDecimalI128Update);
    }
  }
  if (needMerge) {
    OmniSubOpDecimalSumSoAMergeV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createDecimalSoAMerge,
        kTestCreatorDecimalSoAMerge,
        provider,
        &updatePlan,
        &entry,
        provider->provider,
        OMNI_SUBOP_DECIMAL_SUM_I128,
        policy,
        resultPrecision,
        accumulatorScale,
        accumulatorScale,
        backend,
        plans.options.flags);
    if (!planCreationStatusForDecimalPolicy(
            status,
            "decimal SUM SoA merge",
            policy,
            provider,
            updatePlan,
            entry)) {
      return {};
    }
    assignPlan(plans.soaMerge, provider, &updatePlan->header, entry);
    applyTestEntryStatus(
        plans.soaMerge,
        kTestEntryDecimalSoAMerge,
        &testDecimalSoAMerge);
  }

  if (needPartialExtract) {
    const OmniSubOpDecimalSumPlan* partialPlan = nullptr;
    OmniSubOpDecimalSumPartialExtractV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createDecimalPartialExtract,
        kTestCreatorDecimalPartialExtract,
        provider,
        &partialPlan,
        &entry,
        provider->provider,
        OMNI_SUBOP_DECIMAL_SUM_I128,
        policy,
        resultPrecision,
        accumulatorScale,
        accumulatorScale,
        backend,
        plans.options.flags);
    if (!planCreationStatusForDecimalPolicy(
            status,
            "decimal SUM partial extract",
            policy,
            provider,
            partialPlan,
            entry)) {
      return {};
    }
    assignPlan(plans.partialExtract, provider, &partialPlan->header, entry);
    applyTestEntryStatus(
        plans.partialExtract,
        kTestEntryDecimalPartialExtract,
        &testDecimalPartialExtract);
  }
  if (needExtract) {
    const OmniSubOpDecimalSumPlan* extractPlan = nullptr;
    OmniSubOpDecimalSumExtractV3 entry = nullptr;
    const auto status = invokePlanCreator(
        provider->api.createDecimalExtract,
        kTestCreatorDecimalExtract,
        provider,
        &extractPlan,
        &entry,
        provider->provider,
        OMNI_SUBOP_DECIMAL_SUM_I128,
        policy,
        resultPrecision,
        accumulatorScale,
        accumulatorScale,
        backend,
        plans.options.flags);
    if (!planCreationStatusForDecimalPolicy(
            status,
            "decimal SUM extract",
            policy,
            provider,
            extractPlan,
            entry)) {
      return {};
    }
    assignPlan(plans.extract, provider, &extractPlan->header, entry);
    applyTestEntryStatus(
        plans.extract,
        kTestEntryDecimalExtract,
        &testDecimalExtract);
  }
  LOG(INFO) << "OmniSubOperator v3 plan created: family=decimal_sum step="
            << static_cast<int>(step) << " backend="
            << static_cast<int>(backend) << " flags="
            << plans.options.flags << " input_i64=" << shortDecimal
            << " scale_delta=" << plans.scaleDelta;
  return plans;
}

} // namespace facebook::velox::exec

extern "C" OMNI_SUBOP_AGGREGATE_API int32_t
omniSubOpSetAggregateProviderPluginV3(
    const OmniSubOpAggregatePluginDesc* descriptor) noexcept {
  using namespace facebook::velox::exec;
  if (descriptor == nullptr || descriptor->create_provider == nullptr ||
      descriptor->destroy_provider == nullptr ||
      descriptor->plugin_abi_version != OMNI_SUBOP_AGGREGATE_ABI_VERSION ||
      descriptor->provider_abi_version != OMNI_SUBOP_AGGREGATE_ABI_VERSION) {
    return OMNI_SUBOP_AGG_INVALID_PLAN;
  }

  std::lock_guard<std::mutex> lock(providerMutex());
  if (providerState() != nullptr) {
    if (registeredDescriptor() == descriptor) {
      return OMNI_SUBOP_AGG_OK;
    }
    if (providerState().use_count() > 1) {
      return OMNI_SUBOP_AGG_INVALID_PLAN;
    }
    providerState().reset();
  }

  void* library = openOmniSubOpLibrary();
  auto state = std::make_shared<ProviderState>();
  state->api = loadProviderApi(library);
  state->library = library;
  if (!validateLibraryAbi(state->api, "aggregate v3 plugin library") ||
      state->api.releasePlan == nullptr ||
      state->api.providerAbiVersion == nullptr) {
    return OMNI_SUBOP_AGG_INVALID_PLAN;
  }
  state->destroy = descriptor->destroy_provider;
  const auto status = descriptor->create_provider(&state->provider);
  if (status != OMNI_SUBOP_AGG_OK || state->provider == nullptr) {
    return status == OMNI_SUBOP_AGG_OK ? OMNI_SUBOP_AGG_INTERNAL_ERROR : status;
  }
  if (!validateProviderAbi(state->api, state->provider)) {
    return OMNI_SUBOP_AGG_INVALID_PLAN;
  }
  registeredDescriptor() = descriptor;
  providerState() = std::move(state);
  return OMNI_SUBOP_AGG_OK;
}

extern "C" OMNI_SUBOP_AGGREGATE_API int32_t
omniSubOpClearAggregateProviderPluginV3(
    const OmniSubOpAggregatePluginDesc* descriptor) noexcept {
  using namespace facebook::velox::exec;
  std::lock_guard<std::mutex> lock(providerMutex());
  if (providerState() == nullptr) {
    return OMNI_SUBOP_AGG_OK;
  }
  if (descriptor != nullptr && registeredDescriptor() != descriptor) {
    return OMNI_SUBOP_AGG_INVALID_PLAN;
  }
  if (providerState().use_count() > 1) {
    return OMNI_SUBOP_AGG_STATE_ERROR_AFTER_WRITE;
  }
  providerState().reset();
  registeredDescriptor() = nullptr;
  return OMNI_SUBOP_AGG_OK;
}

#endif // VELOX_ENABLE_OMNI_SUBOP_AGGREGATE_V3
