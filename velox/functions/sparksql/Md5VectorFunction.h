#pragma once

#include "velox/expression/VectorFunction.h"

namespace facebook::velox::functions::sparksql {

class Md5VectorFunction final : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override;
};

} // namespace facebook::velox::functions::sparksql
