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

#include "velox/exec/Aggregate.h"

#include <atomic>

namespace facebook::velox::exec {

namespace {
std::atomic<OmniSubOpAggregateHook> hookSlot{nullptr};

OmniSubOpAggregateHook getAggregateSubOpHook() {
  return hookSlot.load(std::memory_order_acquire);
}
} // namespace

static void setAggregateSubOpHook(OmniSubOpAggregateHook hook) {
  hookSlot.store(hook, std::memory_order_release);
}

OmniSubOpAggregateHook aggregateSubOpHook() {
  return getAggregateSubOpHook();
}

} // namespace facebook::velox::exec

extern "C" OMNI_SUBOP_AGGREGATE_HOOK_EXPORT void omniSubOpSetAggregateHook(
    facebook::velox::exec::OmniSubOpAggregateHook hook) {
  facebook::velox::exec::setAggregateSubOpHook(hook);
}
