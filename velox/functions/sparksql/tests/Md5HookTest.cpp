#include "velox/functions/sparksql/FusedMd5ConcatWs.h"
#include "velox/functions/sparksql/Md5Hook.h"
#include "velox/functions/sparksql/Md5VectorFunction.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <glog/logging.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace facebook::velox::functions::sparksql::test {
namespace {

class Md5WarningSink final : public google::LogSink {
 public:
  Md5WarningSink() { google::AddLogSink(this); }
  ~Md5WarningSink() override { google::RemoveLogSink(this); }

  void send(google::LogSeverity severity, const char*, const char*, int,
      const std::tm*, const char* message, size_t length) override {
    if (severity == google::GLOG_WARNING &&
        std::string_view(message, length).find("OmniSubOperator md5") != std::string_view::npos) {
      ++warnings;
    }
  }

  int32_t warnings = 0;
};

class Md5HookTest : public SparkFunctionBaseTest {
 protected:
  static inline memory::MemoryPool* lastCandidatePool = nullptr;
  static inline const BaseVector* lastCandidate = nullptr;
  static inline const char* lastCandidateHex = nullptr;
  static inline int32_t hookCalls = 0;

  void SetUp() override {
    lastCandidatePool = nullptr;
    lastCandidate = nullptr;
    lastCandidateHex = nullptr;
    hookCalls = 0;
    setMd5Hook(nullptr);
    setMd5ConcatWsHook(nullptr);
  }

  void TearDown() override {
    setMd5Hook(nullptr);
    setMd5ConcatWsHook(nullptr);
    lastCandidatePool = nullptr;
    lastCandidate = nullptr;
  }

  static bool successfulHook(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) {
    lastCandidatePool = result->pool();
    lastCandidate = result.get();
    context.ensureWritable(rows, outputType, result);
    auto* flat = result->asFlatVector<StringView>();
    char* write = flat->getRawStringBufferWithSpace(
        static_cast<size_t>(rows.countSelected()) * 32U, true);
    lastCandidateHex = write;
    rows.applyToSelected([&](vector_size_t row) {
      std::memset(write, 'h', 32);
      flat->setNoCopy(row, StringView(write, 32));
      write += 32;
    });
    return true;
  }

  static bool partialThenFailHook(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) {
    context.ensureWritable(rows, outputType, result);
    auto* flat = result->asFlatVector<StringView>();
    char* write = flat->getRawStringBufferWithSpace(32, true);
    std::memset(write, 'p', 32);
    bool wrote = false;
    rows.applyToSelected([&](vector_size_t row) {
      if (!wrote) {
        flat->setNoCopy(row, StringView(write, 32));
        wrote = true;
      }
    });
    return false;
  }

  static bool throwingHook(
      const SelectivityVector& /*rows*/,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& /*context*/,
      VectorPtr& /*result*/) {
    throw std::runtime_error("injected hook failure");
  }

  static bool failingHook(
      const SelectivityVector& /*rows*/,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& /*context*/,
      VectorPtr& /*result*/) {
    return false;
  }

  static bool failOnceHook(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) {
    if (++hookCalls == 1) {
      return partialThenFailHook(rows, args, outputType, context, result);
    }
    return successfulHook(rows, args, outputType, context, result);
  }
};

TEST_F(Md5HookTest, exchangeAndIndependentSlots) {
  const auto hook = &Md5HookTest::successfulHook;
  EXPECT_EQ(setMd5Hook(hook), nullptr);
  EXPECT_EQ(md5Hook(), hook);
  EXPECT_EQ(md5ConcatWsHook(), nullptr);

  EXPECT_EQ(setMd5ConcatWsHook(&Md5HookTest::failingHook), nullptr);
  EXPECT_EQ(md5Hook(), hook);
  EXPECT_NE(md5ConcatWsHook(), nullptr);

  EXPECT_EQ(setMd5Hook(nullptr), hook);
  EXPECT_EQ(md5Hook(), nullptr);
  EXPECT_EQ(setMd5ConcatWsHook(nullptr), &Md5HookTest::failingHook);
}

TEST_F(Md5HookTest, ordinaryMd5NoHookAndFalseHookFallback) {
  auto input = makeNullableFlatVector<std::string>({"", "abc", std::nullopt});
  const auto rows = makeRowVector({input});

  auto noHook = evaluate<SimpleVector<StringView>>("md5(c0)", rows);
  EXPECT_EQ(noHook->valueAt(0).str(), "d41d8cd98f00b204e9800998ecf8427e");
  EXPECT_EQ(noHook->valueAt(1).str(), "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_TRUE(noHook->isNullAt(2));

  setMd5Hook(&Md5HookTest::failingHook);
  auto falseHook = evaluate<SimpleVector<StringView>>("md5(c0)", rows);
  EXPECT_EQ(falseHook->valueAt(0).str(), noHook->valueAt(0).str());
  EXPECT_EQ(falseHook->valueAt(1).str(), noHook->valueAt(1).str());
  EXPECT_TRUE(falseHook->isNullAt(2));
  EXPECT_EQ(md5Hook(), &Md5HookTest::failingHook);

  setMd5Hook(nullptr);
  auto afterUnregister = evaluate<SimpleVector<StringView>>("md5(c0)", rows);
  EXPECT_EQ(afterUnregister->valueAt(1).str(), noHook->valueAt(1).str());
}

TEST_F(Md5HookTest, ordinaryMd5SuccessfulHook) {
  auto input = makeFlatVector<std::string>({"abc"});
  setMd5Hook(&Md5HookTest::successfulHook);
  auto result = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({input}));
  EXPECT_EQ(result->valueAt(0).str(), std::string(32, 'h'));
}

TEST_F(Md5HookTest, halfWrittenCandidateIsDiscardedBeforeFallback) {
  auto input = makeFlatVector<std::string>({"abc", "def"});
  setMd5Hook(&Md5HookTest::partialThenFailHook);
  auto result = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({input}));
  EXPECT_EQ(result->valueAt(0).str(), "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(result->valueAt(1).str(), "4ed9407630eb1000c0f6b63842defa7d");
  EXPECT_EQ(md5Hook(), &Md5HookTest::partialThenFailHook);
}

TEST_F(Md5HookTest, hookExceptionFallsBackWithoutClearingSlot) {
  auto input = makeFlatVector<std::string>({"abc"});
  setMd5Hook(&Md5HookTest::throwingHook);
  auto result = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({input}));
  EXPECT_EQ(result->valueAt(0).str(), "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(md5Hook(), &Md5HookTest::throwingHook);
}

TEST_F(Md5HookTest, failedCallDoesNotDisableNextBatch) {
  Md5WarningSink logs;
  const auto data = makeRowVector({makeFlatVector<std::string>({"abc"})});
  setMd5Hook(&Md5HookTest::failOnceHook);
  auto first = evaluate<SimpleVector<StringView>>("md5(c0)", data);
  EXPECT_EQ(first->valueAt(0).str(), "900150983cd24fb0d6963f7d28e17f72");
  auto next = evaluate<SimpleVector<StringView>>("md5(c0)", data);
  EXPECT_EQ(next->valueAt(0).str(), std::string(32, 'h'));
  EXPECT_EQ(hookCalls, 2);
  EXPECT_EQ(logs.warnings, 1);

  setMd5Hook(nullptr);
  hookCalls = 0;
  setMd5ConcatWsHook(&Md5HookTest::failOnceHook);
  const std::string fused = "md5(cast(concat_ws(',', c0, 'b') as varbinary))";
  first = evaluate<SimpleVector<StringView>>(fused, data);
  EXPECT_EQ(first->valueAt(0).str(), "086a79ff412f3be5b26b7bfe9545557d");
  next = evaluate<SimpleVector<StringView>>(fused, data);
  EXPECT_EQ(next->valueAt(0).str(), std::string(32, 'h'));
  EXPECT_EQ(hookCalls, 2);
  EXPECT_EQ(logs.warnings, 2);
}

TEST_F(Md5HookTest, noHookDoesNotLogFailureWarning) {
  Md5WarningSink logs;
  const auto data = makeRowVector({makeFlatVector<std::string>({"abc"})});
  evaluate<SimpleVector<StringView>>("md5(c0)", data);
  evaluate<SimpleVector<StringView>>("fused_md5_concat_ws(',', c0)", data);
  EXPECT_EQ(logs.warnings, 0);
}

TEST_F(Md5HookTest, differentContextPoolStillSharesCandidateHex) {
  auto otherPool = memory::memoryManager()->addLeafPool();
  const auto data = makeRowVector({makeFlatVector<std::string>({"abc", "b", "def", "d"})});
  auto expression = compileExpression("md5(c0)", asRowType(data->type()));
  exec::EvalCtx context(&execCtx_, expression.get(), data.get());
  SelectivityVector rows(4, false);
  rows.setValid(0, true);
  rows.setValid(2, true);
  rows.updateBounds();
  SelectivityVector allRows(4);
  *context.mutableIsFinalSelection() = false;
  *context.mutableFinalSelection() = &allRows;
  VectorPtr result = BaseVector::create(VARCHAR(), 4, otherPool.get());
  auto* flat = result->asFlatVector<StringView>();
  flat->set(1, StringView("preserved-output-string-longer-than-inline"));
  flat->setNull(3, true);
  const char* oldBytes = flat->valueAt(1).data();
  std::vector<VectorPtr> args{data->childAt(0)};
  setMd5Hook(&Md5HookTest::successfulHook);
  Md5VectorFunction function;
  function.apply(rows, args, VARCHAR(), context, result);
  EXPECT_EQ(lastCandidatePool, otherPool.get());
  EXPECT_EQ(result->pool(), otherPool.get());
  flat = result->asFlatVector<StringView>();
  EXPECT_EQ(flat->valueAt(0).str(), std::string(32, 'h'));
  EXPECT_EQ(flat->valueAt(0).data(), lastCandidateHex);
  EXPECT_EQ(flat->valueAt(2).data(), flat->valueAt(0).data() + 32);
  EXPECT_EQ(flat->valueAt(1).data(), oldBytes);
  EXPECT_TRUE(flat->isNullAt(3));
}

TEST_F(Md5HookTest, directApplyUsesSamePoolAndPreservesUnselectedRows) {
  auto input = makeNullableFlatVector<std::string>(
      {"abc", "unselected", "def", "keep"});
  auto data = makeRowVector({input});
  auto exprSet = compileExpression("md5(c0)", asRowType(data->type()));

  SelectivityVector rows(4, false);
  rows.setValid(0, true);
  rows.setValid(2, true);
  rows.updateBounds();
  SelectivityVector finalRows(4);
  exec::EvalCtx context(&execCtx_, exprSet.get(), data.get());
  *context.mutableIsFinalSelection() = false;
  *context.mutableFinalSelection() = &finalRows;

  std::vector<VectorPtr> args{data->childAt(0)};
  VectorPtr result = makeFlatVector<std::string>(
      std::vector<std::string>{"s0", "s1", "s2", "s3"});
  auto* originalResultPool = result->pool();

  setMd5Hook(&Md5HookTest::successfulHook);
  Md5VectorFunction function;
  function.apply(rows, args, VARCHAR(), context, result);

  EXPECT_EQ(lastCandidatePool, originalResultPool);
  auto* flat = result->asFlatVector<StringView>();
  EXPECT_EQ(flat->valueAt(0).str(), std::string(32, 'h'));
  EXPECT_EQ(flat->valueAt(1).str(), "s1");
  EXPECT_EQ(flat->valueAt(2).str(), std::string(32, 'h'));
  EXPECT_EQ(flat->valueAt(3).str(), "s3");
  EXPECT_EQ(input->valueAt(0).str(), "abc");
  EXPECT_EQ(input->valueAt(2).str(), "def");
}

TEST_F(Md5HookTest, directApplyTakesOverCandidateWhenPreservationIsNotNeeded) {
  auto input = makeFlatVector<std::string>({"abc"});
  auto data = makeRowVector({input});
  auto exprSet = compileExpression("md5(c0)", asRowType(data->type()));
  SelectivityVector rows(1);
  exec::EvalCtx context(&execCtx_, exprSet.get(), data.get());
  std::vector<VectorPtr> args{data->childAt(0)};
  VectorPtr result;

  setMd5Hook(&Md5HookTest::successfulHook);
  Md5VectorFunction function;
  function.apply(rows, args, VARCHAR(), context, result);

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), lastCandidate);
  EXPECT_EQ(result->pool(), context.pool());
  EXPECT_EQ(
      result->asFlatVector<StringView>()->valueAt(0).str(),
      std::string(32, 'h'));
}

TEST_F(Md5HookTest, directApplyDiscardsHalfWriteAndKeepsUnselectedRows) {
  auto input = makeFlatVector<std::string>({"abc", "b", "def", "d"});
  auto data = makeRowVector({input});
  auto exprSet = compileExpression("md5(c0)", asRowType(data->type()));
  SelectivityVector rows(4, false);
  rows.setValid(0, true);
  rows.setValid(2, true);
  rows.updateBounds();
  SelectivityVector finalRows(4);
  exec::EvalCtx context(&execCtx_, exprSet.get(), data.get());
  *context.mutableIsFinalSelection() = false;
  *context.mutableFinalSelection() = &finalRows;
  std::vector<VectorPtr> args{data->childAt(0)};
  VectorPtr result = makeFlatVector<std::string>(
      std::vector<std::string>{"s0", "s1", "s2", "s3"});

  setMd5Hook(&Md5HookTest::partialThenFailHook);
  Md5VectorFunction function;
  function.apply(rows, args, VARCHAR(), context, result);

  auto* flat = result->asFlatVector<StringView>();
  EXPECT_EQ(flat->valueAt(0).str(), "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(flat->valueAt(1).str(), "s1");
  EXPECT_EQ(flat->valueAt(2).str(), "4ed9407630eb1000c0f6b63842defa7d");
  EXPECT_EQ(flat->valueAt(3).str(), "s3");
}

core::TypedExprPtr makeFusedExpression() {
  const auto varcharType = VARCHAR();
  auto concat = std::make_shared<core::CallTypedExpr>(
      varcharType,
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(varcharType, "c0"),
          std::make_shared<core::FieldAccessTypedExpr>(varcharType, "c1"),
      },
      "concat_ws");
  auto cast = std::make_shared<core::CastTypedExpr>(
      VARBINARY(), concat, false);
  return std::make_shared<core::CallTypedExpr>(
      varcharType,
      std::vector<core::TypedExprPtr>{cast},
      "md5");
}

TEST_F(Md5HookTest, fusedRewriteRequiresHook) {
  const auto expression = makeFusedExpression();
  EXPECT_EQ(rewriteMd5ConcatWs("", expression), nullptr);

  setMd5ConcatWsHook(&Md5HookTest::failingHook);
  const auto rewritten = rewriteMd5ConcatWs("", expression);
  ASSERT_NE(rewritten, nullptr);
  const auto call =
      std::dynamic_pointer_cast<const core::CallTypedExpr>(rewritten);
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(call->name(), "fused_md5_concat_ws");

  setMd5ConcatWsHook(nullptr);
  EXPECT_EQ(rewriteMd5ConcatWs("", expression), nullptr);
}

TEST_F(Md5HookTest, fusedRewriteRejectsArrayArguments) {
  const auto varcharType = VARCHAR();
  auto concat = std::make_shared<core::CallTypedExpr>(
      varcharType,
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(varcharType, "c0"),
          std::make_shared<core::FieldAccessTypedExpr>(
              ARRAY(varcharType), "c1"),
      },
      "concat_ws");
  auto cast = std::make_shared<core::CastTypedExpr>(
      VARBINARY(), concat, false);
  auto expression = std::make_shared<core::CallTypedExpr>(
      varcharType,
      std::vector<core::TypedExprPtr>{cast},
      "md5");

  setMd5ConcatWsHook(&Md5HookTest::failingHook);
  EXPECT_EQ(rewriteMd5ConcatWs("", expression), nullptr);
}

TEST_F(Md5HookTest, fusedRewritePreservesRegistrationPrefix) {
  const auto type = VARCHAR();
  auto concat = std::make_shared<core::CallTypedExpr>(
      type, std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(type, "separator"),
          std::make_shared<core::FieldAccessTypedExpr>(type, "value")},
      "spark_concat_ws");
  auto md5 = std::make_shared<core::CallTypedExpr>(
      type, std::vector<core::TypedExprPtr>{concat}, "spark_md5");
  setMd5ConcatWsHook(&Md5HookTest::failingHook);
  const auto rewritten = rewriteMd5ConcatWs("spark_", md5);
  ASSERT_NE(rewritten, nullptr);
  EXPECT_EQ(std::dynamic_pointer_cast<const core::CallTypedExpr>(rewritten)->name(),
      "spark_fused_md5_concat_ws");
}

TEST_F(Md5HookTest, fusedFalseHookFallsBackInCurrentCall) {
  auto c0 = makeFlatVector<std::string>({"a"});
  auto c1 = makeFlatVector<std::string>({"b"});
  const auto rows = makeRowVector({c0, c1});

  setMd5ConcatWsHook(&Md5HookTest::failingHook);
  auto result = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', c0, c1) as varbinary))", rows);
  EXPECT_EQ(result->valueAt(0).str(), "b345e1dc09f20fdefdea469f09167892");
  EXPECT_EQ(md5ConcatWsHook(), &Md5HookTest::failingHook);

  setMd5ConcatWsHook(nullptr);
  auto noHook = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', c0, c1) as varbinary))", rows);
  EXPECT_EQ(noHook->valueAt(0).str(), result->valueAt(0).str());
}

TEST_F(Md5HookTest, fusedSuccessfulHook) {
  auto c0 = makeFlatVector<std::string>({"a"});
  auto c1 = makeFlatVector<std::string>({"b"});
  setMd5ConcatWsHook(&Md5HookTest::successfulHook);
  auto result = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', c0, c1) as varbinary))",
      makeRowVector({c0, c1}));
  EXPECT_EQ(result->valueAt(0).str(), std::string(32, 'h'));
}

#if defined(__linux__)
TEST_F(Md5HookTest, subOpPluginRegisterExecuteAndUnregister) {
  const char* pluginPath = std::getenv("OMNI_SUBOP_MD5_PLUGIN_PATH");
  if (pluginPath == nullptr) {
    GTEST_SKIP() << "OMNI_SUBOP_MD5_PLUGIN_PATH is not set";
  }

  void* plugin = dlopen(pluginPath, RTLD_NOW | RTLD_GLOBAL);
  ASSERT_NE(plugin, nullptr) << dlerror();

  using ControlFn = int (*)();
  auto pluginRegister = reinterpret_cast<ControlFn>(
      dlsym(plugin, "omniSubOpVeloxPluginRegister"));
  auto pluginUnregister = reinterpret_cast<ControlFn>(
      dlsym(plugin, "omniSubOpVeloxPluginUnregister"));
  auto pluginIsRegistered = reinterpret_cast<ControlFn>(
      dlsym(plugin, "omniSubOpVeloxPluginIsRegistered"));
  ASSERT_NE(pluginRegister, nullptr) << dlerror();
  ASSERT_NE(pluginUnregister, nullptr) << dlerror();
  ASSERT_NE(pluginIsRegistered, nullptr) << dlerror();

  setMd5Hook(&Md5HookTest::failingHook);
  EXPECT_EQ(pluginRegister(), 0);
  EXPECT_EQ(pluginIsRegistered(), 1);
  EXPECT_NE(md5Hook(), &Md5HookTest::failingHook);
  EXPECT_NE(md5Hook(), nullptr);
  EXPECT_NE(md5ConcatWsHook(), nullptr);

  EXPECT_EQ(pluginRegister(), 0);
  EXPECT_EQ(pluginIsRegistered(), 1);

  auto ordinary = makeNullableFlatVector<std::string>(
      {"abc",
       std::string(55, 'x'),
       std::string(56, 'x'),
       std::string(120, 'x'),
       std::string(248, 'x'),
       std::nullopt});
  auto ordinaryResult = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({ordinary}));
  {
    const auto input = makeRowVector({ordinary});
    auto expression = compileExpression("md5(c0)", asRowType(input->type()));
    exec::EvalCtx context(&execCtx_, expression.get(), input.get());
    SelectivityVector selected(ordinary->size());
    std::vector<VectorPtr> arguments{ordinary};
    VectorPtr candidate = BaseVector::create(VARCHAR(), selected.end(), pool());
    ASSERT_TRUE(md5Hook()(selected, arguments, VARCHAR(), context, candidate));
  }
  EXPECT_EQ(
      ordinaryResult->valueAt(0).str(),
      "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(
      ordinaryResult->valueAt(1).str(),
      "04364420e25c512fd958a70738aa8f72");
  EXPECT_EQ(
      ordinaryResult->valueAt(2).str(),
      "668a72d5ba17f08e62dabcafad6db14b");
  EXPECT_EQ(
      ordinaryResult->valueAt(3).str(),
      "fb98667f98096de92620b64f46e1c5b5");
  EXPECT_EQ(
      ordinaryResult->valueAt(4).str(),
      "6ea7a10266e1ebccc64da3356d547b15");
  EXPECT_TRUE(ordinaryResult->isNullAt(5));

  auto dictionaryBase =
      makeFlatVector<std::string>({"abc", "def"});
  auto dictionary = wrapInDictionary(
      makeIndices({1, 0, 1}),
      3,
      dictionaryBase);
  auto dictionaryResult = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({dictionary}));
  EXPECT_EQ(
      dictionaryResult->valueAt(0).str(),
      "4ed9407630eb1000c0f6b63842defa7d");
  EXPECT_EQ(
      dictionaryResult->valueAt(1).str(),
      "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(
      dictionaryResult->valueAt(2).str(),
      "4ed9407630eb1000c0f6b63842defa7d");

  auto constantInput = BaseVector::createConstant(
      VARCHAR(), variant(std::string("abc")), 3, pool());
  auto constantResult = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({constantInput}));
  for (int32_t row = 0; row < 3; ++row) {
    EXPECT_EQ(
        constantResult->valueAt(row).str(),
        "900150983cd24fb0d6963f7d28e17f72");
  }

  auto sparseInput = makeFlatVector<std::string>({"a", "b", "c", "d"});
  SelectivityVector sparseRows(4, false);
  sparseRows.setValid(1, true);
  sparseRows.setValid(3, true);
  sparseRows.updateBounds();
  auto sparseResult = evaluate<SimpleVector<StringView>>(
      "md5(c0)", makeRowVector({sparseInput}), sparseRows);
  EXPECT_EQ(
      sparseResult->valueAt(1).str(),
      "92eb5ffee6ae2fec3ad71c777531578f");
  EXPECT_EQ(
      sparseResult->valueAt(3).str(),
      "8277e0910d750195b448797616e091ad");

  auto c0 = makeFlatVector<std::string>({"a", "a"});
  auto c1 = makeNullableFlatVector<std::string>({"b", ""});
  auto fusedResult = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', c0, c1) as varbinary))",
      makeRowVector({c0, c1}));
  {
    const auto input = makeRowVector({c0, c1});
    auto expression = compileExpression(
        "md5(cast(concat_ws(',', c0, c1) as varbinary))", asRowType(input->type()));
    exec::EvalCtx context(&execCtx_, expression.get(), input.get());
    SelectivityVector selected(c0->size());
    std::vector<VectorPtr> arguments{
        BaseVector::createConstant(VARCHAR(), variant(std::string(",")), c0->size(), pool()),
        c0, c1};
    VectorPtr candidate = BaseVector::create(VARCHAR(), selected.end(), pool());
    ASSERT_TRUE(md5ConcatWsHook()(selected, arguments, VARCHAR(), context, candidate));
  }
  EXPECT_EQ(
      fusedResult->valueAt(0).str(),
      "b345e1dc09f20fdefdea469f09167892");
  EXPECT_EQ(
      fusedResult->valueAt(1).str(),
      "3ded2184a3e467984dba5788f82cc430");

  auto dynamic = makeFlatVector<std::string>({"b", "c"});
  auto mergedConstantsResult = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', 'a', 'b', c0) as varbinary))",
      makeRowVector({dynamic}));
  EXPECT_EQ(
      mergedConstantsResult->valueAt(0).str(),
      "22cfd76038d64031b6368f1248fb0194");
  EXPECT_EQ(
      mergedConstantsResult->valueAt(1).str(),
      "a44c56c8177e32d3613988f4dba7962e");

  auto nullable = makeNullableFlatVector<std::string>({"", std::nullopt});
  auto nullableResult = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', 'a', c0, 'b') as varbinary))",
      makeRowVector({nullable}));
  EXPECT_EQ(
      nullableResult->valueAt(0).str(),
      "9ec2fb2c0f61fa8033289ce3710b4634");
  EXPECT_EQ(
      nullableResult->valueAt(1).str(),
      "b345e1dc09f20fdefdea469f09167892");

  auto separators = makeNullableFlatVector<std::string>({",", std::nullopt, ";", ""});
  auto separatorOnly = evaluate<SimpleVector<StringView>>(
      "fused_md5_concat_ws(c0)", makeRowVector({separators}));
  EXPECT_EQ(separatorOnly->valueAt(0).str(), "d41d8cd98f00b204e9800998ecf8427e");
  EXPECT_TRUE(separatorOnly->isNullAt(1));
  EXPECT_EQ(separatorOnly->valueAt(2).str(), "d41d8cd98f00b204e9800998ecf8427e");

  auto sparseFused = evaluate<SimpleVector<StringView>>(
      "fused_md5_concat_ws(',', c0, 'b')", makeRowVector({sparseInput}), sparseRows);
  EXPECT_EQ(sparseFused->valueAt(1).str(), "378d88827d4408b7b035421c41fbfa91");
  EXPECT_EQ(sparseFused->valueAt(3).str(), "d146f8d0b4b941d4b4576da713d1c934");

  EXPECT_EQ(pluginUnregister(), 0);
  EXPECT_EQ(pluginIsRegistered(), 0);
  EXPECT_EQ(md5Hook(), nullptr);
  EXPECT_EQ(md5ConcatWsHook(), nullptr);

  auto afterUnregister = evaluate<SimpleVector<StringView>>(
      "md5(cast(concat_ws(',', c0, c1) as varbinary))",
      makeRowVector({c0, c1}));
  EXPECT_EQ(
      afterUnregister->valueAt(0).str(),
      fusedResult->valueAt(0).str());
  EXPECT_EQ(
      afterUnregister->valueAt(1).str(),
      fusedResult->valueAt(1).str());

  EXPECT_EQ(dlclose(plugin), 0);
}
#endif

} // namespace
} // namespace facebook::velox::functions::sparksql::test
