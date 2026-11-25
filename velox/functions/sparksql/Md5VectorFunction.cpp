#include "velox/functions/sparksql/Md5VectorFunction.h"

#include "velox/external/md5/md5.h"
#include "velox/functions/sparksql/Md5Hook.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::functions::sparksql {
namespace {

void applyScalarFallback(
    const SelectivityVector& rows,
    std::vector<VectorPtr>& args,
    const TypePtr& outputType,
    exec::EvalCtx& context,
    VectorPtr& result) {
  exec::LocalDecodedVector decoded(context, *args[0], rows);
  const auto* base = decoded->base()->as<SimpleVector<StringView>>();

  context.ensureWritable(rows, outputType, result);
  auto* flatResult = result->asFlatVector<StringView>();
  char* write = flatResult->getRawStringBufferWithSpace(
      static_cast<size_t>(rows.countSelected()) * 32U, true);

  rows.applyToSelected([&](vector_size_t row) {
    if (decoded->isNullAt(row)) {
      flatResult->setNull(row, true);
      return;
    }
    const StringView value = base->valueAt(decoded->index(row));
    crypto::MD5Context md5;
    md5.Add(
        reinterpret_cast<const unsigned char*>(value.data()),
        value.size());
    md5.FinishHex(write);
    flatResult->setNoCopy(row, StringView(write, 32));
    write += 32;
  });
}

} // namespace

void Md5VectorFunction::apply(
    const SelectivityVector& rows,
    std::vector<VectorPtr>& args,
    const TypePtr& outputType,
    exec::EvalCtx& context,
    VectorPtr& result) const {
  if (rows.countSelected() == 0) {
    return;
  }
  if (auto* hook = md5Hook(); hook != nullptr) {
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
      LOG(WARNING) << "OmniSubOperator md5_batch failed; falling back to scalar MD5";
    }
  }
  applyScalarFallback(rows, args, outputType, context, result);
}

} // namespace facebook::velox::functions::sparksql
