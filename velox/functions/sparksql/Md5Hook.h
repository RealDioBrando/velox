/*
 * Runtime seams for the OmniSubOperator MD5 micro-operator family.
 */

#pragma once

#include <folly/CPortability.h>

#include "velox/expression/VectorFunction.h"

namespace facebook::velox::functions::sparksql {

using SubOpMd5Hook = bool (*)(
    const SelectivityVector& rows,
    std::vector<VectorPtr>& args,
    const TypePtr& outputType,
    exec::EvalCtx& context,
    VectorPtr& result);

FOLLY_EXPORT SubOpMd5Hook md5Hook();
FOLLY_EXPORT SubOpMd5Hook setMd5Hook(SubOpMd5Hook hook);

FOLLY_EXPORT SubOpMd5Hook md5ConcatWsHook();
FOLLY_EXPORT SubOpMd5Hook setMd5ConcatWsHook(SubOpMd5Hook hook);

} // namespace facebook::velox::functions::sparksql
