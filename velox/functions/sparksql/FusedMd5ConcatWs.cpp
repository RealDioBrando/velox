#include "velox/functions/sparksql/FusedMd5ConcatWs.h"

#include "velox/external/md5/md5.h"
#include "velox/functions/sparksql/Md5Hook.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

#include <string>

namespace facebook::velox::functions::sparksql {
namespace {

class FusedMd5ConcatWs final : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    if (rows.countSelected() == 0) {
      return;
    }
    if (auto* hook = md5ConcatWsHook(); hook != nullptr) {
      VectorPtr candidate;
      bool done = false;
      bool calledSubOp = false;
      try {
        auto* pool = context.resultShouldBePreserved(result, rows)
            ? result->pool()
            : context.pool();
        candidate = BaseVector::create(outputType, rows.end(), pool);
        calledSubOp = true;
        done = hook(rows, args, outputType, context, candidate);
      } catch (...) {
        // A failed hook is a call-level fallback. The hook remains installed.
        done = false;
      }
      if (done) {
        context.moveOrCopyResult(candidate, rows, result);
        return;
      }
      candidate.reset();
      if (calledSubOp) {
        LOG(WARNING) << "OmniSubOperator md5_concat_ws_batch failed; falling back to unfused MD5";
      }
    }
    unfusedFallback(rows, args, context, result);
  }

 private:
  static void unfusedFallback(
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      exec::EvalCtx& context,
      VectorPtr& result) {
    std::vector<exec::LocalDecodedVector> decoded;
    decoded.reserve(args.size());
    for (const auto& arg : args) {
      decoded.emplace_back(context, *arg, rows);
    }

    context.ensureWritable(rows, VARCHAR(), result);
    auto* flatResult = result->asFlatVector<StringView>();
    char* write = flatResult->getRawStringBufferWithSpace(
        static_cast<size_t>(rows.countSelected()) * 32U, true);

    rows.applyToSelected([&](vector_size_t row) {
      const auto& separatorVector = decoded[0];
      if (separatorVector->isNullAt(row)) {
        flatResult->setNull(row, true);
        return;
      }

      const StringView separator =
          separatorVector->valueAt<StringView>(row);
      std::string materialized;
      bool hasValue = false;
      for (size_t arg = 1; arg < decoded.size(); ++arg) {
        if (decoded[arg]->isNullAt(row)) {
          continue;
        }
        if (hasValue) {
          materialized.append(separator.data(), separator.size());
        }
        const StringView value = decoded[arg]->valueAt<StringView>(row);
        materialized.append(value.data(), value.size());
        hasValue = true;
      }

      crypto::MD5Context md5;
      md5.Add(
          reinterpret_cast<const unsigned char*>(materialized.data()),
          materialized.size());
      md5.FinishHex(write);
      flatResult->setNoCopy(row, StringView(write, 32));
      write += 32;
    });
  }
};

} // namespace

std::vector<std::shared_ptr<exec::FunctionSignature>>
fusedMd5ConcatWsSignatures() {
  return {
      exec::FunctionSignatureBuilder()
          .returnType("varchar")
          .argumentType("varchar")
          .build(),
      exec::FunctionSignatureBuilder()
          .returnType("varchar")
          .argumentType("varchar")
          .argumentType("varchar")
          .variableArity("varchar")
          .build(),
  };
}

std::shared_ptr<exec::VectorFunction> makeFusedMd5ConcatWs(
    const std::string& /*name*/,
    const std::vector<exec::VectorFunctionArg>& /*inputArgs*/,
    const core::QueryConfig& /*config*/) {
  return std::make_shared<FusedMd5ConcatWs>();
}

exec::VectorFunctionMetadata fusedMd5ConcatWsMetadata() {
  return exec::VectorFunctionMetadataBuilder()
      .defaultNullBehavior(false)
      .build();
}

core::TypedExprPtr rewriteMd5ConcatWs(
    const std::string& prefix,
    const core::TypedExprPtr& expr) {
  if (md5ConcatWsHook() == nullptr) {
    return nullptr;
  }

  const auto md5Call =
      std::dynamic_pointer_cast<const core::CallTypedExpr>(expr);
  if (md5Call == nullptr || md5Call->name() != prefix + "md5" ||
      md5Call->inputs().size() != 1) {
    return nullptr;
  }

  auto child = md5Call->inputs()[0];
  if (const auto cast =
          std::dynamic_pointer_cast<const core::CastTypedExpr>(child)) {
    child = cast->inputs()[0];
  }

  const auto concatCall =
      std::dynamic_pointer_cast<const core::CallTypedExpr>(child);
  if (concatCall == nullptr ||
      (concatCall->name() != "concat_ws" &&
       concatCall->name() != prefix + "concat_ws") ||
      concatCall->inputs().empty()) {
    return nullptr;
  }
  for (const auto& input : concatCall->inputs()) {
    if (input->type()->kind() != TypeKind::VARCHAR) {
      return nullptr;
    }
  }

  return std::make_shared<core::CallTypedExpr>(
      VARCHAR(),
      concatCall->inputs(),
      prefix + "fused_md5_concat_ws");
}

} // namespace facebook::velox::functions::sparksql
