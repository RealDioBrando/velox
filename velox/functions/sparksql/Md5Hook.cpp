#include "velox/functions/sparksql/Md5Hook.h"

#include <atomic>

namespace facebook::velox::functions::sparksql {
namespace {

std::atomic<SubOpMd5Hook> md5HookSlot{nullptr};
std::atomic<SubOpMd5Hook> md5ConcatWsHookSlot{nullptr};

} // namespace

SubOpMd5Hook md5Hook() {
  return md5HookSlot.load(std::memory_order_acquire);
}

SubOpMd5Hook setMd5Hook(SubOpMd5Hook hook) {
  return md5HookSlot.exchange(hook, std::memory_order_acq_rel);
}

SubOpMd5Hook md5ConcatWsHook() {
  return md5ConcatWsHookSlot.load(std::memory_order_acquire);
}

SubOpMd5Hook setMd5ConcatWsHook(SubOpMd5Hook hook) {
  return md5ConcatWsHookSlot.exchange(hook, std::memory_order_acq_rel);
}

} // namespace facebook::velox::functions::sparksql
