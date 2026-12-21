#include "database/database.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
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

void Validate(const PackedFrame* data, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    for (auto scale : data[i].scales) {
      // A normalized vector cannot have a negative scale or one larger than 1.
      if (scale > 0x3c00) throw std::runtime_error("Invalid INT4 scale");
    }
    for (auto value : data[i].codes) {
      if ((value & 15) == 15 || (value >> 4) == 15) throw std::runtime_error("Invalid INT4 code");
    }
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

void Database::WriteFrames(const std::string& id, const std::vector<PackedFrame>& frames) {
  if (frames.size() < kFrames || frames.size() > INT32_MAX / sizeof(PackedFrame))
    throw std::invalid_argument("Invalid frame count");
  Validate(frames.data(), frames.size());
  Handle<duckdb_prepared_statement, duckdb_destroy_prepare> statement;
  auto status =
      duckdb_prepare(connection_, "INSERT INTO embeddings VALUES (?, ?)", &statement.value);
  Check(status, duckdb_prepare_error(statement.value));
  Check(duckdb_bind_varchar(statement.value, 1, id.c_str()), "Cannot bind recording ID");
  Check(duckdb_bind_blob(statement.value, 2, frames.data(), frames.size() * sizeof(PackedFrame)),
        "Cannot bind packed frames");
  Result result;
  status = duckdb_execute_prepared(statement.value, &result.value);
  Check(status, duckdb_result_error(&result.value));
}

void Database::ReadFrames(const std::vector<std::string>& ids, const std::vector<int>& offsets,
                          std::vector<PackedFrame>& frames) {
  if (offsets.size() != ids.size() + 1 || offsets.front() != 0 || ids.empty())
    throw std::runtime_error("Invalid recording offsets");
  std::unordered_map<std::string, size_t> positions;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (offsets[i + 1] <= offsets[i] || !positions.emplace(ids[i], i).second)
      throw std::runtime_error("Invalid recording metadata");
  }
  Result result;
  Run(connection_, "SELECT recording_id, embedding FROM embeddings", {}, result);
  if (duckdb_column_type(&result.value, 0) != DUCKDB_TYPE_VARCHAR ||
      duckdb_column_type(&result.value, 1) != DUCKDB_TYPE_BLOB ||
      duckdb_row_count(&result.value) != ids.size())
    throw std::runtime_error("Invalid INT4 library");
  frames.resize(offsets.back());
  for (idx_t row = 0; row < ids.size(); ++row) {
    std::unique_ptr<char, decltype(&duckdb_free)> id(duckdb_value_varchar(&result.value, 0, row),
                                                     duckdb_free);
    if (!id) throw std::runtime_error("Missing recording ID");
    auto pos = positions.extract(id.get());
    if (pos.empty()) throw std::runtime_error("Unexpected recording ID");
    const size_t i = pos.mapped();
    auto blob = duckdb_value_blob(&result.value, 1, row);
    std::unique_ptr<void, decltype(&duckdb_free)> owner(blob.data, duckdb_free);
    if (!blob.data || blob.size != size_t(offsets[i + 1] - offsets[i]) * sizeof(PackedFrame))
      throw std::runtime_error("Invalid packed length for " + ids[i]);
    std::memcpy(frames.data() + offsets[i], blob.data, blob.size);
  }
  Validate(frames.data(), frames.size());
}

std::vector<Row> Database::AudioShard(const std::filesystem::path& path,
                                      const std::set<std::string>& ids) {
  if (ids.empty()) return {};
  // Filter before DuckDB materializes the audio blobs in the query result.
  std::string sql = "SELECT id, audio.bytes FROM read_parquet(?) WHERE id IN (";
  Row params{path.string()};
  for (const auto& id : ids) {
    sql += params.size() == 1 ? "?" : ", ?";
    params.push_back(id);
  }
  Result result;
  Run(connection_, sql + ")", params, result);
  std::vector<Row> records;
  for (idx_t i = 0; i < duckdb_row_count(&result.value); ++i) {
    std::unique_ptr<char, decltype(&duckdb_free)> id(duckdb_value_varchar(&result.value, 0, i),
                                                     duckdb_free);
    auto blob = duckdb_value_blob(&result.value, 1, i);
    std::unique_ptr<void, decltype(&duckdb_free)> owner(blob.data, duckdb_free);
    if (!id || !blob.data || !blob.size) throw std::runtime_error("Invalid SHS audio");
    Row row;
    row.emplace_back(id.get());
    row.emplace_back(static_cast<const char*>(blob.data), blob.size);
    records.push_back(std::move(row));
  }
  return records;
}
}  // namespace music_search
