#pragma once

#include "velox/core/Expressions.h"
#include "velox/expression/VectorFunction.h"

namespace facebook::velox::functions::sparksql {

std::vector<std::shared_ptr<exec::FunctionSignature>>
fusedMd5ConcatWsSignatures();

std::shared_ptr<exec::VectorFunction> makeFusedMd5ConcatWs(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

exec::VectorFunctionMetadata fusedMd5ConcatWsMetadata();

core::TypedExprPtr rewriteMd5ConcatWs(
    const std::string& prefix,
    const core::TypedExprPtr& expr);

} // namespace facebook::velox::functions::sparksql
