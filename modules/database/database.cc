#include "database/database.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "common/constants.h"

namespace music_search {
namespace {

template <typename T, auto Destroy>
struct Handle {
  T value{};
  Handle() = default;
  ~Handle() { Destroy(&value); }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
};

using Result = Handle<duckdb_result, duckdb_destroy_result>;
using Chunk = Handle<duckdb_data_chunk, duckdb_destroy_data_chunk>;

void Check(duckdb_state state, const char* message) {
  if (state != DuckDBSuccess)
    throw std::runtime_error(message ? message : "DuckDB operation failed");
}

void Run(duckdb_connection connection, const std::string& sql, const Row& params, Result& result) {
  if (params.empty()) {
    auto status = duckdb_query(connection, sql.c_str(), &result.value);
    Check(status, duckdb_result_error(&result.value));
    return;
  }
  Handle<duckdb_prepared_statement, duckdb_destroy_prepare> statement;
  auto status = duckdb_prepare(connection, sql.c_str(), &statement.value);
  Check(status, duckdb_prepare_error(statement.value));
  for (size_t i = 0; i < params.size(); ++i) {
    Check(duckdb_bind_varchar(statement.value, i + 1, params[i].c_str()), "Cannot bind parameter");
  }
  status = duckdb_execute_prepared(statement.value, &result.value);
  Check(status, duckdb_result_error(&result.value));
}

bool IsEmbedding(duckdb_logical_type type) {
  if (duckdb_get_type_id(type) != DUCKDB_TYPE_ARRAY || duckdb_array_type_array_size(type) != kDim)
    return false;
  Handle<duckdb_logical_type, duckdb_destroy_logical_type> element;
  element.value = duckdb_array_type_child_type(type);
  return duckdb_get_type_id(element.value) == DUCKDB_TYPE_FLOAT;
}

void CheckValid(duckdb_vector vector, size_t rows) {
  auto* mask = duckdb_vector_get_validity(vector);
  if (!mask) return;
  // All 64 bits of a complete word must be valid. Ignore padding in the last word.
  for (size_t i = 0; i < rows / 64; ++i) {
    if (mask[i] != UINT64_MAX) throw std::runtime_error("Null embedding data");
  }
  for (size_t i = rows / 64 * 64; i < rows; ++i) {
    if (!duckdb_validity_row_is_valid(mask, i)) throw std::runtime_error("Null embedding data");
  }
}

void CheckSamples(const float* samples, size_t count) {
  if (!samples ||
      !std::all_of(samples, samples + count, [](float x) { return std::isfinite(x); })) {
    throw std::runtime_error("Invalid embedding values");
  }
}

}  // namespace

Database::Database(const std::filesystem::path& path, Mode mode) {
  Handle<duckdb_config, duckdb_destroy_config> config;
  Check(duckdb_create_config(&config.value), "Cannot initialize DuckDB");
  Check(duckdb_set_config(config.value, "threads", "2"), "Cannot configure database threads");
  if (mode == Mode::kManaged) {
    // Keep checkpoints from merging and rewriting hundreds of MiB of unchanged frame arrays.
    Check(duckdb_set_config(config.value, "max_vacuum_tasks", "0"), "Cannot configure checkpoints");
  }
  if (mode == Mode::kReadOnly) {
    Check(duckdb_set_config(config.value, "access_mode", "READ_ONLY"), "Cannot set read-only mode");
  }
  char* message = nullptr;
  auto status = duckdb_open_ext(path.c_str(), &database_, config.value, &message);
  std::unique_ptr<char, decltype(&duckdb_free)> error(message, duckdb_free);
  Check(status, message);
  if (duckdb_connect(database_, &connection_) != DuckDBSuccess) {
    duckdb_close(&database_);
    throw std::runtime_error("Cannot connect to " + path.string());
  }
}

Database::~Database() {
  duckdb_disconnect(&connection_);
  duckdb_close(&database_);
}

std::vector<Row> Database::Query(const std::string& sql, const Row& params) {
  Result result;
  Run(connection_, sql, params, result);
  std::vector<Row> rows;
  for (idx_t i = 0; i < duckdb_row_count(&result.value); ++i) {
    Row row;
    for (idx_t j = 0; j < duckdb_column_count(&result.value); ++j) {
      std::unique_ptr<char, decltype(&duckdb_free)> text(duckdb_value_varchar(&result.value, j, i),
                                                         duckdb_free);
      if (!text) throw std::runtime_error("Missing catalog field");
      row.emplace_back(text.get());
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

std::string Database::Scalar(const std::string& sql, const Row& params) {
  auto rows = Query(sql, params);
  if (rows.size() != 1 || rows.front().size() != 1) throw std::runtime_error("Expected one value");
  return rows.front().front();
}

std::string Database::FileHash(const std::filesystem::path& path) {
  if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("Missing " + path.string());
  return Scalar("SELECT sha256(content) FROM read_blob(?)", {path.string()});
}

void Database::WriteFrames(const std::string& id, const std::vector<float>& frames) {
  static_assert(kDim == 1024);
  const size_t count = frames.size() / kDim;
  if (count < kFrames || frames.size() % kDim || count > INT32_MAX) {
    throw std::invalid_argument("Invalid frame count");
  }
  CheckSamples(frames.data(), frames.size());
  Handle<duckdb_appender, duckdb_appender_destroy> appender;
  Check(duckdb_appender_create(connection_, nullptr, "embeddings", &appender.value),
        "Cannot open embeddings table");
  if (duckdb_appender_column_count(appender.value) != 3)
    throw std::runtime_error("Invalid embeddings table");
  duckdb_logical_type types[] = {duckdb_appender_column_type(appender.value, 0),
                                 duckdb_appender_column_type(appender.value, 1),
                                 duckdb_appender_column_type(appender.value, 2)};
  Chunk chunk;
  if (duckdb_get_type_id(types[0]) == DUCKDB_TYPE_VARCHAR &&
      duckdb_get_type_id(types[1]) == DUCKDB_TYPE_INTEGER && IsEmbedding(types[2])) {
    chunk.value = duckdb_create_data_chunk(types, 3);
  }
  for (auto& type : types) duckdb_destroy_logical_type(&type);
  if (!chunk.value)
    throw std::runtime_error("Invalid embeddings table or chunk allocation failure");
  for (size_t first = 0; first < count; first += duckdb_vector_size()) {
    duckdb_data_chunk_reset(chunk.value);
    const size_t rows = std::min<size_t>(duckdb_vector_size(), count - first);
    auto ids = duckdb_data_chunk_get_vector(chunk.value, 0);
    auto indices =
        static_cast<int32_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk.value, 1)));
    auto samples = duckdb_array_vector_get_child(duckdb_data_chunk_get_vector(chunk.value, 2));
    for (size_t i = 0; i < rows; ++i) {
      duckdb_vector_assign_string_element(ids, i, id.c_str());
      indices[i] = static_cast<int32_t>(first + i);
    }
    std::memcpy(duckdb_vector_get_data(samples), frames.data() + first * kDim,
                rows * kDim * sizeof(float));
    duckdb_data_chunk_set_size(chunk.value, rows);
    auto status = duckdb_append_data_chunk(appender.value, chunk.value);
    if (status != DuckDBSuccess) Check(status, duckdb_appender_error(appender.value));
  }
  auto status = duckdb_appender_close(appender.value);
  if (status != DuckDBSuccess) Check(status, duckdb_appender_error(appender.value));
}

void Database::ReadFrames(const std::vector<std::string>& ids, const std::vector<int>& offsets,
                          std::vector<float>& frames) {
  if (offsets.size() != ids.size() + 1 || offsets.front() != 0 || ids.empty()) {
    throw std::runtime_error("Invalid recording offsets");
  }
  std::unordered_map<std::string_view, size_t> positions;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (offsets[i + 1] <= offsets[i] || !positions.emplace(ids[i], i).second) {
      throw std::runtime_error("Invalid recording metadata");
    }
  }
  frames.resize(size_t(offsets.back()) * kDim);
  std::vector<bool> seen(offsets.back());
  size_t loaded = 0;
  Handle<duckdb_prepared_statement, duckdb_destroy_prepare> statement;
  auto status = duckdb_prepare(
      connection_, "SELECT recording_id, frame_index, embedding FROM embeddings", &statement.value);
  Check(status, duckdb_prepare_error(statement.value));
  Result result;
  status = duckdb_execute_prepared_streaming(statement.value, &result.value);
  Check(status, duckdb_result_error(&result.value));
  Handle<duckdb_logical_type, duckdb_destroy_logical_type> embedding;
  embedding.value = duckdb_column_logical_type(&result.value, 2);
  if (duckdb_column_type(&result.value, 0) != DUCKDB_TYPE_VARCHAR ||
      duckdb_column_type(&result.value, 1) != DUCKDB_TYPE_INTEGER || !IsEmbedding(embedding.value))
    throw std::runtime_error("Invalid embeddings table");
  // Restore the original chronology without a full-table sort or a second gallery buffer.
  for (;;) {
    Chunk chunk;
    chunk.value = duckdb_fetch_chunk(result.value);
    if (!chunk.value) break;
    const auto rows = duckdb_data_chunk_get_size(chunk.value);
    auto keys = duckdb_data_chunk_get_vector(chunk.value, 0);
    auto indices = duckdb_data_chunk_get_vector(chunk.value, 1);
    auto embeddings = duckdb_data_chunk_get_vector(chunk.value, 2);
    auto samples = duckdb_array_vector_get_child(embeddings);
    CheckValid(keys, rows);
    CheckValid(indices, rows);
    CheckValid(embeddings, rows);
    CheckValid(samples, rows * kDim);
    auto names = static_cast<duckdb_string_t*>(duckdb_vector_get_data(keys));
    auto numbers = static_cast<const int32_t*>(duckdb_vector_get_data(indices));
    auto data = static_cast<const float*>(duckdb_vector_get_data(samples));
    CheckSamples(data, rows * kDim);
    for (idx_t j = 0; j < rows; ++j) {
      std::string_view id(duckdb_string_t_data(&names[j]), duckdb_string_t_length(names[j]));
      auto pos = positions.find(id);
      if (pos == positions.end())
        throw std::runtime_error("Unexpected embedding " + std::string(id));
      const size_t i = pos->second;
      if (numbers[j] < 0 || numbers[j] >= offsets[i + 1] - offsets[i]) {
        throw std::runtime_error("Invalid frame number for " + std::string(id));
      }
      const size_t at = offsets[i] + numbers[j];
      if (seen[at]) throw std::runtime_error("Duplicate frame for " + std::string(id));
      seen[at] = true;
      ++loaded;
      std::memcpy(frames.data() + at * kDim, data + j * kDim, kDim * sizeof(float));
    }
  }
  if (const auto* message = duckdb_result_error(&result.value)) throw std::runtime_error(message);
  if (loaded != seen.size()) throw std::runtime_error("Incomplete embeddings");
}

}  // namespace music_search
