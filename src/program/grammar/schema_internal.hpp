// src/program/grammar/schema_internal.hpp - the JSON schema tree and the converter from it to GBNF. A port of
// llama.cpp's common/json-schema.cpp (schema -> tree) and common/json-schema-to-grammar.cpp (tree -> GBNF); the
// grammar text it writes is the same. Internal to the grammar library.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "json_value.hpp"

namespace halo::program::grammar {

struct SchemaNode;
using SchemaPtr = std::unique_ptr<SchemaNode>;

struct SchemaProperty {
    std::string name;
    SchemaPtr schema;
    bool required = false;
};

struct SchemaNode {
    enum Kind { Any, Ref, AnyOf, AllOf, Const, Enum, Null, Boolean, Number, Integer, String, Array, Tuple, Object };
    enum Format { FormatNone, FormatUuid, FormatDate, FormatTime, FormatDateTime };

    Kind kind = Any;
    // Ref: the $ref text and its target (owned by SchemaDocument::refs)
    std::string ref;
    const SchemaNode* target = nullptr;
    // AnyOf / AllOf alternatives, Tuple items
    std::vector<SchemaPtr> children;
    // Const (one value) / Enum
    std::vector<JsonValue> values;
    // Integer bounds, inclusive
    int64_t minimum = INT64_MIN;
    int64_t maximum = INT64_MAX;
    // String
    std::string pattern;
    Format format = FormatNone;
    int min_length = 0;
    int max_length = -1;
    // Array: the item schema
    SchemaPtr items;
    int min_items = 0;
    int max_items = -1;
    // Object
    std::vector<SchemaProperty> properties;
    SchemaPtr additional_properties;   ///< null when not allowed
};

struct SchemaDocument {
    SchemaPtr root;
    std::map<std::string, SchemaPtr> refs;
};

/// A schema whose grammar would pass a SchemaBudget limit: the request is refused.
struct SchemaLimitError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// What one request's schemas may cost. An anyOf/oneOf beside properties repeats them in every alternative and an allOf
/// visits its $refs again, so a few nested levels in a small request would otherwise double the work at each level.
/// Every count throws SchemaLimitError past its limit.
class SchemaBudget {
public:
    static constexpr size_t kMaxNodes = 200000;            ///< schemas built, and again schemas converted
    static constexpr size_t kMaxCopied = 256u << 20;       ///< bytes of schema copied into alternatives
    static constexpr size_t kMaxText = 8u << 20;           ///< bytes of grammar text (parsed in about 70 ms)
    void built() { count(built_, 1, kMaxNodes, "200000 nodes"); }
    void converted() { count(converted_, 1, kMaxNodes, "200000 nodes"); }
    void copied(size_t bytes) { count(copied_, bytes, kMaxCopied, "256 MiB of copies"); }
    void text(size_t bytes) { count(text_, bytes, kMaxText, "8 MiB of grammar"); }

private:
    static void count(size_t& used, size_t n, size_t most, const char* what) {
        if (n > most - used)
            throw SchemaLimitError(std::string("the schema is too large: it expands to more than ") + what +
                                   "; use fewer nested anyOf, oneOf or allOf levels");
        used += n;
    }
    size_t built_ = 0, converted_ = 0, copied_ = 0, text_ = 0;
};

/// Builds the tree for `schema`; `root` is the document that local $refs point into (the schema itself when null).
/// Throws std::runtime_error with llama.cpp's message when the schema is outside the supported subset, and
/// SchemaLimitError when it passes `budget` (one of its own when null).
SchemaDocument build_schema_document(const JsonValue& schema, const JsonValue* root = nullptr,
                                     SchemaBudget* budget = nullptr);

/// GBNF text for a literal string, quoted and escaped.
std::string gbnf_format_literal(const std::string& literal);

class SchemaConverter {
public:
    explicit SchemaConverter(bool dotall = false);

    /// Adds a rule (the name is made safe; an existing rule with other content gets a numeric suffix); returns the name.
    std::string add_rule(const std::string& name, const std::string& rule);
    /// Adds the rules for a schema under `name` ("" for the root) and returns the rule name.
    std::string add_schema(const std::string& name, const SchemaNode& schema);
    /// Throws std::invalid_argument when the schema produced errors.
    void check_errors();
    std::string format_grammar() const;
    /// The budget add_rule and add_schema count in; a request's documents are built with it too.
    SchemaBudget& budget();

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

/// The grammar for a whole document (rule `root`), as llama.cpp's json_schema_to_grammar. Throws std::invalid_argument.
std::string schema_document_to_gbnf(const SchemaDocument& doc);

}  // namespace halo::program::grammar
