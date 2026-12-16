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

#include "velox/experimental/cudf/exec/AggregationRegistry.h"

namespace facebook::velox::cudf_velox {

namespace {

void appendAggregationFunctionForStep(
    StepAwareAggregationRegistry& registry,
    const std::string& name,
    core::AggregationNode::Step step,
    const exec::FunctionSignaturePtr& signature) {
  registry[name][step].push_back(signature);
}

} // namespace

StepAwareAggregationRegistry& getGroupbyAggregationRegistry() {
  static StepAwareAggregationRegistry registry;
  return registry;
}

StepAwareAggregationRegistry& getReduceAggregationRegistry() {
  static StepAwareAggregationRegistry registry;
  return registry;
}

std::unordered_set<std::string>& maskSupportedAggregations(
    const StepAwareAggregationRegistry& registry) {
  static std::unordered_set<std::string> groupbyNames;
  static std::unordered_set<std::string> reduceNames;
  if (&registry == &getGroupbyAggregationRegistry()) {
    return groupbyNames;
  }
  VELOX_CHECK(
      &registry == &getReduceAggregationRegistry(),
      "FILTER mask support is declared for the groupby and reduce registries");
  return reduceNames;
}

bool registerAggregationFunctionForStep(
    StepAwareAggregationRegistry& registry,
    const std::string& name,
    core::AggregationNode::Step step,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite) {
  if (!overwrite && registry.find(name) != registry.end() &&
      registry[name].find(step) != registry[name].end()) {
    return false;
  }

  registry[name][step] = signatures;
  return true;
}

void registerCommonAggregationFunctions(
    StepAwareAggregationRegistry& registry,
    const std::string& prefix) {
  using exec::FunctionSignatureBuilder;

  auto sumSingleSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("tinyint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("double")
          .build()};

  auto decimalSumSingle = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .returnType("decimal(38, a_scale)")
          .argumentType("decimal(a_precision, a_scale)")
          .build()};
  auto decimalSumPartial = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .returnType("varbinary")
          .argumentType("decimal(a_precision, a_scale)")
          .build()};
  auto decimalSumFinal = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .integerVariable("a_scale")
          .returnType("decimal(38, a_scale)")
          .argumentType("varbinary")
          .build()};
  auto decimalSumIntermediate =
      std::vector<exec::FunctionSignaturePtr>{FunctionSignatureBuilder()
                                                  .returnType("varbinary")
                                                  .argumentType("varbinary")
                                                  .build()};

  sumSingleSignatures.insert(
      sumSingleSignatures.end(),
      decimalSumSingle.begin(),
      decimalSumSingle.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "sum",
      core::AggregationNode::Step::kSingle,
      sumSingleSignatures);

  auto sumPartialSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("tinyint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("double")
          .build()};

  sumPartialSignatures.insert(
      sumPartialSignatures.end(),
      decimalSumPartial.begin(),
      decimalSumPartial.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "sum",
      core::AggregationNode::Step::kPartial,
      sumPartialSignatures);

  auto sumFinalIntermediateSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("double")
          .build()};

  auto sumFinalSignatures = sumFinalIntermediateSignatures;
  sumFinalSignatures.insert(
      sumFinalSignatures.end(), decimalSumFinal.begin(), decimalSumFinal.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "sum",
      core::AggregationNode::Step::kFinal,
      sumFinalSignatures);

  auto sumIntermediateSignatures = sumFinalIntermediateSignatures;
  sumIntermediateSignatures.insert(
      sumIntermediateSignatures.end(),
      decimalSumIntermediate.begin(),
      decimalSumIntermediate.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "sum",
      core::AggregationNode::Step::kIntermediate,
      sumIntermediateSignatures);

  auto countSinglePartialSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("tinyint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("real")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("double")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("varchar")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("boolean")
          .build(),
      FunctionSignatureBuilder().returnType("bigint").build()};

  registerAggregationFunctionForStep(
      registry,
      prefix + "count",
      core::AggregationNode::Step::kSingle,
      countSinglePartialSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "count",
      core::AggregationNode::Step::kPartial,
      countSinglePartialSignatures);

  auto countFinalIntermediateSignatures =
      std::vector<exec::FunctionSignaturePtr>{FunctionSignatureBuilder()
                                                  .returnType("bigint")
                                                  .argumentType("bigint")
                                                  .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "count",
      core::AggregationNode::Step::kFinal,
      countFinalIntermediateSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "count",
      core::AggregationNode::Step::kIntermediate,
      countFinalIntermediateSignatures);

  auto minMaxSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("tinyint")
          .argumentType("tinyint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("smallint")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("integer")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("real")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("double")
          .build(),
      FunctionSignatureBuilder()
          .returnType("date")
          .argumentType("date")
          .build(),
      FunctionSignatureBuilder()
          .returnType("timestamp")
          .argumentType("timestamp")
          .build(),
      FunctionSignatureBuilder()
          .returnType("varchar")
          .argumentType("varchar")
          .build(),
      FunctionSignatureBuilder()
          .integerVariable("p")
          .integerVariable("s")
          .returnType("decimal(p,s)")
          .argumentType("decimal(p,s)")
          .build()};

  registerAggregationFunctionForStep(
      registry,
      prefix + "min",
      core::AggregationNode::Step::kSingle,
      minMaxSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "min",
      core::AggregationNode::Step::kPartial,
      minMaxSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "min",
      core::AggregationNode::Step::kFinal,
      minMaxSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "min",
      core::AggregationNode::Step::kIntermediate,
      minMaxSignatures);

  registerAggregationFunctionForStep(
      registry,
      prefix + "max",
      core::AggregationNode::Step::kSingle,
      minMaxSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "max",
      core::AggregationNode::Step::kPartial,
      minMaxSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "max",
      core::AggregationNode::Step::kFinal,
      minMaxSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "max",
      core::AggregationNode::Step::kIntermediate,
      minMaxSignatures);

  // Patch 119: max_by and min_by take a value of any type cuDF holds and a
  // compare key of the types cuDF's ARGMAX/ARGMIN order: the min/max types
  // plus varbinary and boolean. A ROW, ARRAY or MAP key binds no signature and
  // stays on the CPU, as does the N-ary max_by(x, y, n), whose three arguments
  // (and three-field state) bind none. The partial and intermediate state is
  // the CPU function's row(V, C), the intermediate type the Presto coordinator
  // plans under use-alternative-function-signatures=true (its stock max_by
  // state is row(boolean, boolean, K, V), which binds nothing here, and which
  // the CPU worker could not merge either).
  {
    const std::vector<std::string> compareTypes = {
        "tinyint",
        "smallint",
        "integer",
        "bigint",
        "real",
        "double",
        "date",
        "timestamp",
        "varchar",
        "varbinary",
        "boolean",
        "decimal(p,s)"};
    std::vector<exec::FunctionSignaturePtr> singleSignatures;
    std::vector<exec::FunctionSignaturePtr> partialSignatures;
    std::vector<exec::FunctionSignaturePtr> intermediateSignatures;
    std::vector<exec::FunctionSignaturePtr> finalSignatures;
    for (const auto& compareType : compareTypes) {
      // V is the value's type variable; a decimal key binds its precision and
      // scale.
      auto builder = [&compareType]() {
        FunctionSignatureBuilder signature;
        signature.typeVariable("V");
        if (compareType == "decimal(p,s)") {
          signature.integerVariable("p").integerVariable("s");
        }
        return signature;
      };
      const std::string state = "row(V," + compareType + ")";
      // kSingle: V, C -> V.
      singleSignatures.push_back(builder()
                                     .returnType("V")
                                     .argumentType("V")
                                     .argumentType(compareType)
                                     .build());
      // kPartial: V, C -> row(V, C).
      partialSignatures.push_back(builder()
                                      .returnType(state)
                                      .argumentType("V")
                                      .argumentType(compareType)
                                      .build());
      // kIntermediate: row(V, C) -> row(V, C).
      intermediateSignatures.push_back(
          builder().returnType(state).argumentType(state).build());
      // kFinal: row(V, C) -> V.
      finalSignatures.push_back(
          builder().returnType("V").argumentType(state).build());
    }
    for (const auto* name : {"max_by", "min_by"}) {
      registerAggregationFunctionForStep(
          registry,
          prefix + name,
          core::AggregationNode::Step::kSingle,
          singleSignatures);
      registerAggregationFunctionForStep(
          registry,
          prefix + name,
          core::AggregationNode::Step::kPartial,
          partialSignatures);
      registerAggregationFunctionForStep(
          registry,
          prefix + name,
          core::AggregationNode::Step::kIntermediate,
          intermediateSignatures);
      registerAggregationFunctionForStep(
          registry,
          prefix + name,
          core::AggregationNode::Step::kFinal,
          finalSignatures);
    }
  }

  // These aggregations honor a FILTER mask: masked rows are null-injected, or
  // excluded via the validity column for count(*), and cuDF's null-excluding
  // aggregations skip them. Declared here, alongside their registration and
  // for the registry being populated, so mask eligibility stays with the
  // function on its path rather than being duplicated as a name list in the
  // groupby/reduce validators. Patch 119: max_by and min_by null-inject the
  // compare key alone, which ARGMAX/ARGMIN skip.
  maskSupportedAggregations(registry).insert({
      prefix + "sum",
      prefix + "count",
      prefix + "min",
      prefix + "max",
      prefix + "avg",
      prefix + "count_if",
      prefix + "bool_or",
      prefix + "bool_and",
      prefix + "arbitrary",
      prefix + "max_by",
      prefix + "min_by",
  });

  // Patch 68: count_if (a sum of the boolean), bool_or (its maximum), bool_and
  // (its minimum) and arbitrary (the minimum of the group, one of its values)
  // run as the cuDF aggregations they reduce to; see createGroupbyAggregator /
  // createReduceAggregator. Their masked rows are null-injected like min/max.
  {
    const auto booleanToBoolean = std::vector<exec::FunctionSignaturePtr>{
        FunctionSignatureBuilder()
            .returnType("boolean")
            .argumentType("boolean")
            .build()};
    const auto booleanToBigint = std::vector<exec::FunctionSignaturePtr>{
        FunctionSignatureBuilder()
            .returnType("bigint")
            .argumentType("boolean")
            .build()};
    const auto bigintToBigint = std::vector<exec::FunctionSignaturePtr>{
        FunctionSignatureBuilder()
            .returnType("bigint")
            .argumentType("bigint")
            .build()};
    const auto anyToSame = std::vector<exec::FunctionSignaturePtr>{
        FunctionSignatureBuilder()
            .typeVariable("T")
            .returnType("T")
            .argumentType("T")
            .build()};
    for (const auto step :
         {core::AggregationNode::Step::kSingle,
          core::AggregationNode::Step::kPartial,
          core::AggregationNode::Step::kFinal,
          core::AggregationNode::Step::kIntermediate}) {
      registerAggregationFunctionForStep(
          registry, prefix + "bool_or", step, booleanToBoolean);
      registerAggregationFunctionForStep(
          registry, prefix + "bool_and", step, booleanToBoolean);
      registerAggregationFunctionForStep(
          registry, prefix + "arbitrary", step, anyToSame);
      registerAggregationFunctionForStep(
          registry,
          prefix + "count_if",
          step,
          (step == core::AggregationNode::Step::kSingle ||
           step == core::AggregationNode::Step::kPartial)
              ? booleanToBigint
              : bigintToBigint);
    }
  }

  auto avgSingleSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("double")
          .build()};

  auto decimalAvgSingle = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .returnType("decimal(a_precision, a_scale)")
          .argumentType("decimal(a_precision, a_scale)")
          .build()};
  auto decimalAvgPartial = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .returnType("varbinary")
          .argumentType("decimal(a_precision, a_scale)")
          .build()};
  auto decimalAvgFinal = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .returnType("decimal(a_precision, a_scale)")
          .argumentType("varbinary")
          .build()};
  auto decimalAvgIntermediate =
      std::vector<exec::FunctionSignaturePtr>{FunctionSignatureBuilder()
                                                  .returnType("varbinary")
                                                  .argumentType("varbinary")
                                                  .build()};

  avgSingleSignatures.insert(
      avgSingleSignatures.end(),
      decimalAvgSingle.begin(),
      decimalAvgSingle.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "avg",
      core::AggregationNode::Step::kSingle,
      avgSingleSignatures);

  auto avgPartialSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("row(double,bigint)")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("row(double,bigint)")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("row(double,bigint)")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("row(double,bigint)")
          .argumentType("real")
          .build(),
      FunctionSignatureBuilder()
          .returnType("row(double,bigint)")
          .argumentType("double")
          .build()};

  avgPartialSignatures.insert(
      avgPartialSignatures.end(),
      decimalAvgPartial.begin(),
      decimalAvgPartial.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "avg",
      core::AggregationNode::Step::kPartial,
      avgPartialSignatures);

  auto avgFinalIntermediateSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("row(double,bigint)")
          .build()};

  auto avgFinalSignatures = avgFinalIntermediateSignatures;
  avgFinalSignatures.insert(
      avgFinalSignatures.end(), decimalAvgFinal.begin(), decimalAvgFinal.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "avg",
      core::AggregationNode::Step::kFinal,
      avgFinalSignatures);

  auto avgIntermediateSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("row(double,bigint)")
          .argumentType("row(double,bigint)")
          .build()};

  avgIntermediateSignatures.insert(
      avgIntermediateSignatures.end(),
      decimalAvgIntermediate.begin(),
      decimalAvgIntermediate.end());

  registerAggregationFunctionForStep(
      registry,
      prefix + "avg",
      core::AggregationNode::Step::kIntermediate,
      avgIntermediateSignatures);
}

void registerGroupbyOnlyAggregationFunctions(
    StepAwareAggregationRegistry& registry,
    const std::string& prefix) {
  using exec::FunctionSignatureBuilder;

  // Register stddev_samp function (sample standard deviation)
  // Note: stddev_samp uses M2/MERGE_M2 aggregations which are only available
  // for groupby, not reduce.

  // kSingle: numeric -> double
  auto stddevSampSingleSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("double")
          .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev_samp",
      core::AggregationNode::Step::kSingle,
      stddevSampSingleSignatures);
  // Register stddev as alias for stddev_samp
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev",
      core::AggregationNode::Step::kSingle,
      stddevSampSingleSignatures);

  // kPartial: numeric -> row(bigint, double, double) representing (count, mean,
  // m2)
  auto stddevSampPartialSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("row(bigint,double,double)")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("row(bigint,double,double)")
          .argumentType("double")
          .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev_samp",
      core::AggregationNode::Step::kPartial,
      stddevSampPartialSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev",
      core::AggregationNode::Step::kPartial,
      stddevSampPartialSignatures);

  // kIntermediate: row(bigint,double,double) -> row(bigint,double,double)
  auto stddevSampIntermediateSignatures =
      std::vector<exec::FunctionSignaturePtr>{
          FunctionSignatureBuilder()
              .returnType("row(bigint,double,double)")
              .argumentType("row(bigint,double,double)")
              .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev_samp",
      core::AggregationNode::Step::kIntermediate,
      stddevSampIntermediateSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev",
      core::AggregationNode::Step::kIntermediate,
      stddevSampIntermediateSignatures);

  // kFinal: row(bigint,double,double) -> double
  auto stddevSampFinalSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("row(bigint,double,double)")
          .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev_samp",
      core::AggregationNode::Step::kFinal,
      stddevSampFinalSignatures);
  registerAggregationFunctionForStep(
      registry,
      prefix + "stddev",
      core::AggregationNode::Step::kFinal,
      stddevSampFinalSignatures);

  // stddev honors a FILTER mask: its masked rows are null-injected, and cuDF's
  // null-excluding std, count, mean and M2 skip them.
  maskSupportedAggregations(registry).insert(
      {prefix + "stddev_samp", prefix + "stddev"});
}

void registerReduceOnlyAggregationFunctions(
    StepAwareAggregationRegistry& registry,
    const std::string& prefix) {
  using exec::FunctionSignatureBuilder;

  auto approxDistinctSingleSignatures = std::vector<exec::FunctionSignaturePtr>{
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("tinyint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("smallint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("integer")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("real")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("double")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("varchar")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("varbinary")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("date")
          .build(),
      FunctionSignatureBuilder()
          .returnType("bigint")
          .argumentType("timestamp")
          .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "approx_distinct",
      core::AggregationNode::Step::kSingle,
      approxDistinctSingleSignatures);

  auto approxDistinctPartialSignatures =
      std::vector<exec::FunctionSignaturePtr>{
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("tinyint")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("smallint")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("integer")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("bigint")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("real")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("double")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("varchar")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("varbinary")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("date")
              .build(),
          FunctionSignatureBuilder()
              .returnType("varbinary")
              .argumentType("timestamp")
              .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "approx_distinct",
      core::AggregationNode::Step::kPartial,
      approxDistinctPartialSignatures);

  auto approxDistinctIntermediateSignatures =
      std::vector<exec::FunctionSignaturePtr>{FunctionSignatureBuilder()
                                                  .returnType("varbinary")
                                                  .argumentType("varbinary")
                                                  .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "approx_distinct",
      core::AggregationNode::Step::kIntermediate,
      approxDistinctIntermediateSignatures);

  auto approxDistinctFinalSignatures =
      std::vector<exec::FunctionSignaturePtr>{FunctionSignatureBuilder()
                                                  .returnType("bigint")
                                                  .argumentType("varbinary")
                                                  .build()};
  registerAggregationFunctionForStep(
      registry,
      prefix + "approx_distinct",
      core::AggregationNode::Step::kFinal,
      approxDistinctFinalSignatures);

  // approx_distinct honors a FILTER mask: its masked rows are null-injected,
  // and the sketch excludes nulls.
  maskSupportedAggregations(registry).insert({prefix + "approx_distinct"});
}

void appendGroupbyAggregationFunctionForStep(
    const std::string& name,
    core::AggregationNode::Step step,
    const exec::FunctionSignaturePtr& signature) {
  appendAggregationFunctionForStep(
      getGroupbyAggregationRegistry(), name, step, signature);
}

void appendReduceAggregationFunctionForStep(
    const std::string& name,
    core::AggregationNode::Step step,
    const exec::FunctionSignaturePtr& signature) {
  appendAggregationFunctionForStep(
      getReduceAggregationRegistry(), name, step, signature);
}

void unregisterAggregateFunctions() {
  maskSupportedAggregations(getGroupbyAggregationRegistry()).clear();
  maskSupportedAggregations(getReduceAggregationRegistry()).clear();
  getGroupbyAggregationRegistry().clear();
  getReduceAggregationRegistry().clear();
}

} // namespace facebook::velox::cudf_velox
