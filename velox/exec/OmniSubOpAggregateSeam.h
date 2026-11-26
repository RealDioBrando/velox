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

#include <cstdint>
#include <vector>

#include "velox/vector/BaseVector.h"
#include "velox/vector/SelectivityVector.h"

namespace facebook::velox::exec {

// Additive, opt-in seam for the int64 SUM micro-operator. This header is
// deliberately separate from Aggregate.h so that the existing aggregate API
// and ABI remain untouched.
#if defined(__GNUC__)
#define OMNI_SUBOP_AGGREGATE_HOOK_EXPORT \
  __attribute__((visibility("default")))
#else
#define OMNI_SUBOP_AGGREGATE_HOOK_EXPORT
#endif

enum class OmniSubOpAggregateKind : int32_t {
  kSumRawGrouped = 0,
  kSumRawSingle = 1,
};

struct OmniSubOpAggregateStateCallbacks {
  void* context{nullptr};
  bool (*is_initialized)(void*, char*){nullptr};
  void (*mark_initialized)(void*, char*){nullptr};
};

struct OmniSubOpAggregateCall {
  OmniSubOpAggregateKind kind{OmniSubOpAggregateKind::kSumRawGrouped};
  char* single_group{nullptr};
  char** groups{nullptr};
  const SelectivityVector* rows{nullptr};
  const std::vector<VectorPtr>* args{nullptr};
  int32_t state_offset{0};
  OmniSubOpAggregateStateCallbacks callbacks{};
};

enum class OmniSubOpAggregateHookResult : int32_t {
  kNotHandled = 0,
  kHandled = 1,
  kFatal = 2,
};

using OmniSubOpAggregateHook = OmniSubOpAggregateHookResult (*)(
    const OmniSubOpAggregateCall& call,
    int32_t* kernel_status);

OmniSubOpAggregateHook aggregateSubOpHook();

inline OmniSubOpAggregateHookResult invokeAggregateSubOpHook(
    const OmniSubOpAggregateCall& call,
    int32_t* kernel_status) {
  auto hook = aggregateSubOpHook();
  if (hook == nullptr) {
    *kernel_status = 0;
    return OmniSubOpAggregateHookResult::kNotHandled;
  }
  return hook(call, kernel_status);
}

extern "C" OMNI_SUBOP_AGGREGATE_HOOK_EXPORT void omniSubOpSetAggregateHook(
    OmniSubOpAggregateHook hook);

} // namespace facebook::velox::exec
