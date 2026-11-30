#ifndef VELOX_FUNCTIONS_SPARKSQL_AGGREGATES_COUNT_AGGREGATE_H
#define VELOX_FUNCTIONS_SPARKSQL_AGGREGATES_COUNT_AGGREGATE_H

#include <string>
#include "velox/exec/Aggregate.h"

namespace facebook::velox::functions::aggregate::sparksql {
exec::AggregateRegistrationResult registerCount(
    const std::string& name,
    bool withCompanionFunctions,
    bool overwrite);
} // namespace facebook::velox::functions::aggregate::sparksql
#endif
