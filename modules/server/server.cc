#include "server/server.h"

#include <httplib.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <future>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "audio/audio.h"
#include "common/constants.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

using Json = nlohmann::json;
using httplib::Request;
using httplib::Response;

void Reply(Response& response, const Json& body, int status = 200) {
  response.status = status;
  response.set_content(body.dump(-1, ' ', false, Json::error_handler_t::replace),
                       "application/json");
}

Json Describe(const Track& track) {
  const auto path = AudioPath(track);
  const auto extension = path.extension();
  std::string url = "/api/recordings/" + track.id + "/audio";
  // Some browsers cannot play AAC, ALAC or AIFF directly.
  if (extension == ".m4a" || extension == ".aac" || extension == ".aif" || extension == ".aiff")
    url += "?format=wav";
  return {{"id", track.id},
          {"title", track.title},
          {"artist", track.artist},
          {"duration", track.duration},
          {"start", 0},
          {"playable", !path.empty()},
          {"audio_url", url}};
}

std::string_view Clip(const Request& request) {
  if (request.is_multipart_form_data()) {
    if (request.form.get_file_count("audio") != 1) return {};
    return request.form.files.find("audio")->second.content;
  }
  if (request.get_header_value("Content-Type").find("audio/wav") == 0) return request.body;
  return {};
}

std::string Lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return value;
}

Json Browse(std::vector<Track> tracks, const Request& req) {
  constexpr size_t page_size = 12;
  const auto query = Lower(req.get_param_value("q"));
  const auto sort = req.get_param_value("sort");
  if (!query.empty()) {
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                [&](const Track& track) {
                                  return Lower(track.title + " " + track.artist).find(query) ==
                                         std::string::npos;
                                }),
                 tracks.end());
  }
  std::stable_sort(tracks.begin(), tracks.end(), [&](const Track& a, const Track& b) {
    if (sort == "duration") return a.duration > b.duration;
    if (sort == "artist") return std::tie(a.artist, a.title) < std::tie(b.artist, b.title);
    return std::tie(a.title, a.artist) < std::tie(b.title, b.artist);
  });
  size_t page = 1;
  auto value = req.get_param_value("page");
  std::from_chars(value.data(), value.data() + value.size(), page);
  const size_t pages = std::max<size_t>(1, (tracks.size() + page_size - 1) / page_size);
  page = std::clamp<size_t>(page, 1, pages);
  Json items = Json::array();
  for (size_t i = (page - 1) * page_size; i < std::min(tracks.size(), page * page_size); ++i)
    items.push_back(Describe(tracks[i]));
  return {{"recordings", items}, {"total", tracks.size()}, {"page", page}, {"pages", pages}};
}

// The local server accepts one batch at a time. Polling never owns the GPU lock.
class Imports {
 public:
  Json Status() {
    std::lock_guard lock(mutex_);
    return status_;
  }

  bool Busy() { return Status().value("running", false); }

  Json Start(Library& library, std::vector<Upload> files) {
    std::lock_guard lock(mutex_);
    Json next = {{"id", std::to_string(++id_)},
                 {"running", true},
                 {"processed", 0},
                 {"total", files.size()}};
    worker_ = std::async(std::launch::async, [this, &library, files = std::move(files)] {
      try {
        auto result = library.Import(files, [this](size_t processed) {
          std::lock_guard lock(mutex_);
          status_["processed"] = processed;
        });
        std::lock_guard lock(mutex_);
        status_["added"] = result.added;
        status_["duplicates"] = result.duplicates;
        status_["errors"] = result.errors;
        status_["running"] = false;
      } catch (const std::exception& e) {
        spdlog::error("Import failed: {}", e.what());
        std::lock_guard lock(mutex_);
        status_["error"] = dynamic_cast<const std::length_error*>(&e)
                               ? e.what()
                               : "Import failed. The library is unchanged.";
        status_["running"] = false;
      }
    });
    status_ = std::move(next);
    return status_;
  }

 private:
  size_t id_ = 0;
  std::mutex mutex_;
  Json status_ = Json::object();
  std::future<void> worker_;
};

}  // namespace

void Serve(Library& library, const std::string& host, int port, const fs::path& web) {
  Imports imports;
  std::mutex writes;
  httplib::Server server;
  server.new_task_queue = [] { return new httplib::ThreadPool(4, 16); };
  constexpr size_t mib = 1024 * 1024;
  server.set_payload_max_length(81 * mib);
  server.set_default_headers({{"X-Content-Type-Options", "nosniff"}});
  server.set_pre_routing_handler([](const Request& req, Response& res) {
    using Action = httplib::Server::HandlerResponse;
    if (req.path.rfind("/api/", 0) != 0) return Action::Unhandled;
    res.set_header("Cache-Control", "no-store");
    if (req.method == "GET" || req.method == "HEAD") return Action::Unhandled;
    const bool search = req.path == "/api/search";
    const auto origin = req.get_header_value("Origin");
    const auto host = req.get_header_value("Host");
    if (!search &&
        (req.get_header_value("X-Music-Search") != "library" ||
         (!origin.empty() && origin != "http://" + host && origin != "https://" + host))) {
      Reply(res, {{"error", "Library changes require a same-origin request."}}, 403);
      return Action::Handled;
    }
    size_t limit = search ? 2 * mib : (req.path == "/api/recordings" ? 81 * mib : 8192);
    if (req.has_header("Transfer-Encoding") || req.get_header_value_u64("Content-Length") > limit) {
      Reply(res, {{"error", search ? "Clip exceeds 2 MiB." : "Request too large."}}, 413);
      return Action::Handled;
    }
    return Action::Unhandled;
  });
  if (!fs::is_regular_file(web / "index.html") || !server.set_mount_point("/", web.string())) {
    throw std::runtime_error("Missing frontend. Run make serve from the project root.");
  }
  server.set_exception_handler([](const Request&, Response& res, std::exception_ptr error) {
    try {
      std::rethrow_exception(error);
    } catch (const std::invalid_argument& e) {
      return Reply(res, {{"error", e.what()}}, 400);
    } catch (const std::length_error& e) {
      return Reply(res, {{"error", e.what()}}, 409);
    } catch (const std::exception& e) {
      spdlog::error("Request failed: {}", e.what());
    } catch (...) {
      spdlog::error("Unknown request error");
    }
    Reply(res, {{"error", "The service could not complete the request. Check the server log."}},
          500);
  });
  server.set_error_handler([](const Request&, Response& res) {
    if (res.body.empty()) {
      Reply(res, {{"error", res.status == 413 ? "Request too large." : "Request unavailable."}},
            res.status);
    }
  });

  server.Get("/api/health", [&](const Request&, Response& res) {
    Reply(res, {{"status", "ready"}, {"recordings", library.TrackCount()}});
  });
  server.Get("/api/library/stats", [&](const Request&, Response& res) {
    auto stats = library.Stats();
    Reply(res, {{"recordings", stats.recordings},
                {"frames", stats.frames},
                {"audio_bytes", stats.audio_bytes},
                {"database_bytes", stats.database_bytes},
                {"vector_bytes", stats.frames * sizeof(PackedFrame)},
                {"job", imports.Status()}});
  });
  server.Get("/api/recordings",
             [&](const Request& req, Response& res) { Reply(res, Browse(library.Tracks(), req)); });
  server.Get(R"(/api/jobs/([0-9]+))", [&](const Request& req, Response& res) {
    auto job = imports.Status();
    if (job.value("id", "") != req.matches[1].str())
      return Reply(res, {{"error", "Import job no longer available."}}, 404);
    Reply(res, job);
  });
  auto idle = [&](Response& res) {
    if (!imports.Busy()) return true;
    Reply(res, {{"error", "Wait for the current import to finish."}}, 409);
    return false;
  };
  server.Post("/api/recordings", [&](const Request& req, Response& res) {
    std::lock_guard lock(writes);
    if (!idle(res)) return;
    if (!req.is_multipart_form_data() || !req.form.has_file("audio") || req.form.files.size() > 32)
      return Reply(res, {{"error", "Select 1–32 audio files."}}, 400);
    std::vector<Upload> files;
    size_t bytes = 0;
    for (const auto& [key, file] : req.form.files) {
      bytes += file.content.size();
      if (bytes > 80 * mib) return Reply(res, {{"error", "Select up to 80 MiB per batch."}}, 413);
      if (key != "audio" || file.filename.size() > 512)
        return Reply(res, {{"error", "Invalid recording upload."}}, 400);
      files.push_back({fs::path(file.filename).filename().string(), file.content});
    }
    Reply(res, imports.Start(library, std::move(files)), 202);
  });
  const std::string recording = R"(/api/recordings/([A-Za-z0-9_-]+))";
  server.Patch(recording, [&](const Request& req, Response& res) {
    std::lock_guard lock(writes);
    if (!idle(res)) return;
    auto body = Json::parse(req.body, nullptr, false);
    if (!body.is_object() || !body["title"].is_string() || !body["artist"].is_string())
      return Reply(res, {{"error", "Enter a title and artist."}}, 400);
    if (!library.Rename(req.matches[1].str(), body.at("title"), body.at("artist")))
      return Reply(res, {{"error", "Unknown recording."}}, 404);
    Reply(res, {{"updated", true}});
  });
  server.Delete(recording, [&](const Request& req, Response& res) {
    std::lock_guard lock(writes);
    if (!idle(res)) return;
    if (!library.Remove(req.matches[1].str()))
      return Reply(res, {{"error", "Unknown recording."}}, 404);
    Reply(res, {{"removed", true}});
  });
  server.Post("/api/library/reset", [&](const Request& req, Response& res) {
    std::lock_guard lock(writes);
    if (!idle(res)) return;
    const auto body = Json::parse(req.body, nullptr, false);
    if (!body.is_object() || body != Json{{"confirm", true}})
      return Reply(res, {{"error", "Confirm the library reset first."}}, 400);
    library.Reset();
    Reply(res, {{"recordings", library.TrackCount()}});
  });
  server.Get(R"(/api/recordings/([A-Za-z0-9_-]+)(/audio)?)",
             [&](const Request& req, Response& res) {
               auto track = library.FindTrack(req.matches[1].str());
               if (!track) return Reply(res, {{"error", "Unknown recording."}}, 404);
               if (!req.matches[2].matched) return Reply(res, Describe(*track));
               auto path = AudioPath(*track);
               if (path.empty()) return Reply(res, {{"error", "Recording unavailable."}}, 404);
               res.set_header("Accept-Ranges", "bytes");
               if (req.get_param_value("format") == "wav") {
                 res.set_content(PreviewWav(path), "audio/wav");
                 return;
               }
               const auto* mime = AudioMimeType(path.extension().string());
               res.set_file_content(path.string(), mime ? mime : "application/octet-stream");
             });

  server.Post("/api/search", [&](const Request& req, Response& res) {
    Audio clip;
    try {
      const auto bytes = Clip(req);
      if (bytes.size() > 2 * mib) return Reply(res, {{"error", "Clip exceeds 2 MiB."}}, 413);
      clip = ReadQueryWav(bytes);
    } catch (const std::invalid_argument& error) {
      return Reply(res, {{"error", error.what()}}, 400);
    }
    const auto start = std::chrono::steady_clock::now();
    auto hits = library.Search(clip);
    auto results = Json::array();
    for (const auto& hit : hits) {
      auto item = Describe(hit.track);
      item["score"] = hit.score;
      item["start"] = hit.start_seconds;
      item["end"] = hit.end_seconds;
      results.push_back(std::move(item));
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    spdlog::info("Search returned {} matches in {} ms", hits.size(), elapsed);
    Reply(res, {{"results", results}, {"elapsed_ms", elapsed}});
  });

  if (!server.bind_to_port(host, port)) throw std::runtime_error("Cannot bind HTTP port");
  spdlog::info("Music Search listening on {}:{}", host, port);
  if (!server.listen_after_bind()) throw std::runtime_error("HTTP server stopped unexpectedly");
}

}  // namespace music_search
