// Host only: GET /v1/telemetry (server/server.cc) - the identity, the queue and the KV pools as of the scheduler's
// last tick, the slots holding a request, the requests that ended most recently and the cumulative counters. The
// route exists without --metrics (the counters are recorded whatever the flag says, the route and the exporter stay
// behind it); the monitor client (tools/monitor) reads it. One request (EngineSlots over MockEngine) and several
// (MockBatchEngine); the API key gates it like every other /v1 route.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/api_key.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

constexpr const char* kKey = "sk-b70-telemetry-key";
const httplib::Headers kAuth = {{"Authorization", std::string("Bearer ") + kKey}};

struct Http {
  int port;
  std::string get(const std::string& path, const httplib::Headers& headers = {}) {
    httplib::Client c("127.0.0.1", port);
    const auto r = c.Get(path, headers);
    CHECK(r);
    return r->body;
  }
  json telemetry(const httplib::Headers& headers = {}) { return json::parse(get("/v1/telemetry", headers)); }
  json chat(const std::string& text, uint32_t max_tokens) {
    json b = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", text}}})},
              {"max_tokens", max_tokens}, {"chat_template_kwargs", {{"enable_thinking", false}}}};
    httplib::Client c("127.0.0.1", port);
    const auto r = c.Post("/v1/chat/completions", b.dump(), "application/json");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    return json::parse(r->body);
  }
};

server::Options options() {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.parallel_desc = "1 card";   // what b70-serve sets for one card
  return o;
}

// The JSON shape of the one-request server without --metrics: the identity, the empty queue and pools, the empty slot
// rows and recent list and the zero totals; after one request that ends by max_tokens, its record and the counters.
void test_shape() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, options(), &srv_slots);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  const json j = h.telemetry();
  CHECK_EQ(j["model"].get<std::string>(), std::string("mock-model"));
  CHECK_EQ(j["version"].get<std::string>(), json::parse(h.get("/version"))["version"].get<std::string>());
  CHECK_EQ(j["mode"].get<std::string>(), std::string("1 card"));
  CHECK_EQ(j["slots"].get<size_t>(), size_t(1));
  CHECK_EQ(j["max_len"].get<size_t>(), size_t(1024));
  CHECK_EQ(j["running"].get<size_t>(), size_t(0));
  CHECK_EQ(j["waiting"].get<size_t>(), size_t(0));
  CHECK_EQ(j["kv_usage"].get<double>(), 0.0);
  for (const char* k : {"pages", "free", "borrowed", "ceiling", "page_positions"})
    CHECK_EQ(j["kv_pool"][k].get<size_t>(), size_t(0));
  CHECK(j["slot_rows"].empty());
  CHECK(j["recent"].empty());
  const json zero = j["totals"];
  CHECK_EQ(zero["prompt_tokens"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(zero["generation_tokens"].get<uint64_t>(), uint64_t(0));
  for (const char* k : {"stop", "length", "abort", "error", "repetition"})
    CHECK_EQ(zero["finished"][k].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(zero["prefix_queries"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(zero["prefix_hits"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(zero["spec_drafts"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(zero["spec_accepted"].get<uint64_t>(), uint64_t(0));

  engine.script = tok.encode("a b c d e f");
  const json done = h.chat("hello there", 4);
  CHECK_EQ(done["choices"][0]["finish_reason"].get<std::string>(), std::string("length"));
  const json t = h.telemetry();
  CHECK_EQ(t["recent"].size(), size_t(1));
  const json rec = t["recent"][0];
  CHECK_EQ(rec["reason"].get<std::string>(), std::string("length"));
  CHECK_EQ(rec["slot"].get<int>(), 0);
  CHECK(rec["seq"].get<uint64_t>() > 0);   // the scheduler's grant generation
  CHECK_EQ(rec["prompt_tokens"].get<uint64_t>(), done["usage"]["prompt_tokens"].get<uint64_t>());
  CHECK_EQ(rec["completion_tokens"].get<uint64_t>(), uint64_t(4));
  CHECK_EQ(rec["cached_tokens"].get<uint64_t>(), uint64_t(0));
  CHECK(rec["first_s"].get<double>() > 0);
  CHECK(rec["decode_s"].get<double>() > 0);
  CHECK(rec["gen_tps"].get<double>() > 0);
  CHECK_EQ(rec["spec_drafted"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(rec["spec_accepted"].get<uint64_t>(), uint64_t(0));
  const json totals = t["totals"];
  CHECK_EQ(totals["prompt_tokens"].get<uint64_t>(), done["usage"]["prompt_tokens"].get<uint64_t>());
  CHECK_EQ(totals["generation_tokens"].get<uint64_t>(), uint64_t(4));
  CHECK_EQ(totals["finished"]["length"].get<uint64_t>(), uint64_t(1));
  CHECK_EQ(totals["finished"]["stop"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(totals["finished"]["abort"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(totals["finished"]["error"].get<uint64_t>(), uint64_t(0));
  CHECK_EQ(totals["finished"]["repetition"].get<uint64_t>(), uint64_t(0));
  srv.stop();
  std::printf("shape: identity, queue, pools, slot rows, recent and totals of the one-request server\n");
}

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// The one-request server with the prefix cache: the second identical prompt is a hit; the totals carry the queries and
// the hits.
void test_prefix() {
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine engine;
  for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
  MallocAlloc alloc;
  server::Options o = options();
  o.prefix_cache_bytes = size_t(1) << 20;
  o.prefix_alloc = &alloc;
  EngineSlots srv_slots(engine, /*hooked=*/true);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  const json first = h.chat("one two three four five six seven eight nine", 4);
  const json again = h.chat("one two three four five six seven eight nine", 4);
  const json t = h.telemetry();
  const json totals = t["totals"];
  const uint64_t prompts =
      first["usage"]["prompt_tokens"].get<uint64_t>() + again["usage"]["prompt_tokens"].get<uint64_t>();
  CHECK_EQ(totals["prefix_queries"].get<uint64_t>(), prompts);
  const uint64_t hits = totals["prefix_hits"].get<uint64_t>();
  CHECK(hits > 0);
  CHECK(hits <= prompts);
  srv.stop();
  std::printf("prefix cache: %llu of the second turn's ids hit\n", (unsigned long long)hits);
}

// The one-request server with a speculative engine (MTP bursts): the speculative counters in the totals and in the
// finished request's record.
void test_serial_spec() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.mtp = 3;
  engine.bursts = {2};   // every K = 3 iteration keeps one draft
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, options(), &srv_slots);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  engine.script = tok.encode("a b c d e f g h");
  const json done = h.chat("hello there", 8);
  CHECK_EQ(done["choices"][0]["finish_reason"].get<std::string>(), std::string("length"));
  const json t = h.telemetry();
  const json totals = t["totals"];
  const uint64_t drafted = totals["spec_drafts"].get<uint64_t>();
  const uint64_t accepted = totals["spec_accepted"].get<uint64_t>();
  CHECK(drafted > 0);
  CHECK(accepted > 0);
  CHECK(accepted <= drafted);
  const json rec = t["recent"][0];
  CHECK(rec["spec_drafted"].get<uint64_t>() > 0);
  CHECK(rec["spec_accepted"].get<uint64_t>() > 0);
  CHECK(rec["spec_accepted"].get<uint64_t>() <= rec["spec_drafted"].get<uint64_t>());
  srv.stop();
  std::printf("serial, MTP: %llu drafts of 3 ids, %llu kept, in the totals and the record\n",
              (unsigned long long)drafted, (unsigned long long)accepted);
}

// Under the scheduler (two slots, DFlash-like drafts): the slot rows track the occupying requests - state, pos,
// tokens, seq - and a second request on the same slot after the first ends bumps the generation.
void test_scheduler_slots() {
  MockTok tok;
  for (int i = 0; i < 24; ++i) (void)tok.id_of("w" + std::to_string(i));
  MockTemplate tmpl;
  StateMockEngine unused;   // only its properties are read
  MockBatchEngine batch(2);
  batch.spec = 7;
  batch.step_us = 4000;   // slow steps: the rows are observable while a request runs
  server::Server srv({tok, tmpl, unused}, options(), &batch);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  json a, b;
  std::thread ta([&] { a = h.chat("first request here", 4); });
  json row;
  for (int i = 0; i < 1000 && row.empty(); ++i) {
    const json t = h.telemetry();
    if (!t["slot_rows"].empty() && t["slot_rows"][0]["state"] == "decoding") row = t["slot_rows"][0];
    else std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(!row.empty());
  CHECK_EQ(row["slot"].get<int>(), 0);
  CHECK(row["pos"].get<uint64_t>() > 0);
  CHECK(row["tokens"].get<uint64_t>() > 0);
  const uint64_t seq_a = row["seq"].get<uint64_t>();
  CHECK(seq_a > 0);
  ta.join();
  for (int i = 0; i < 1000; ++i) {
    if (h.telemetry()["slot_rows"].empty()) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  std::thread tb([&] { b = h.chat("second one", 4); });
  row = {};
  for (int i = 0; i < 1000 && row.empty(); ++i) {
    const json t = h.telemetry();
    if (!t["slot_rows"].empty() && t["slot_rows"][0]["state"] == "decoding") row = t["slot_rows"][0];
    else std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(!row.empty());
  CHECK(row["seq"].get<uint64_t>() > seq_a);   // a new grant on the slot: the generation bumps
  tb.join();
  const json t = h.telemetry();
  CHECK_EQ(t["recent"].size(), size_t(2));
  CHECK_EQ(t["recent"][0]["seq"].get<uint64_t>(), seq_a);
  CHECK(t["recent"][1]["seq"].get<uint64_t>() > seq_a);
  const json totals = t["totals"];
  CHECK(totals["spec_drafts"].get<uint64_t>() > 0);
  CHECK(totals["spec_accepted"].get<uint64_t>() <= totals["spec_drafts"].get<uint64_t>());
  CHECK_EQ(totals["generation_tokens"].get<uint64_t>(),
           a["usage"]["completion_tokens"].get<uint64_t>() + b["usage"]["completion_tokens"].get<uint64_t>());
  srv.stop();
  std::printf("scheduler: slot rows track the occupying requests; a second grant bumps the generation\n");
}

// The route on the LoadingListener: 503 while the model loads (and the key gates it there too).
void test_loading() {
  int port = 0;
  {   // a free port: one a Server bound and let go
    MockTok tok;
    MockTemplate tmpl;
    MockEngine engine;
    EngineSlots srv_slots(engine);
    server::Server srv({tok, tmpl, engine}, options(), &srv_slots);
    CHECK(srv.start());
    port = srv.bound_port();
    srv.stop();
  }
  server::Options o;
  o.host = "127.0.0.1";
  o.port = port;
  o.api_keys = server::ApiKeys::single(kKey);
  server::LoadingListener loading(o);
  CHECK(loading.start());
  httplib::Client c("127.0.0.1", port);
  const auto refused = c.Get("/v1/telemetry");
  CHECK(refused);
  CHECK_EQ(refused->status, 401);
  const auto loading_reply = c.Get("/v1/telemetry", kAuth);
  CHECK(loading_reply);
  CHECK_EQ(loading_reply->status, 503);
  loading.stop();
  std::printf("loading: 503 while the model loads, 401 without the key\n");
}

// The API key gates the route like every other /v1 route.
void test_api_key() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  server::Options o = options();
  o.api_keys = server::ApiKeys::single(kKey);
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  const int port = srv.bound_port();
  httplib::Client c("127.0.0.1", port);
  const auto refused = c.Get("/v1/telemetry");
  CHECK(refused);
  CHECK_EQ(refused->status, 401);
  const json body = json::parse(refused->body);
  CHECK_EQ(body["error"]["code"].get<std::string>(), std::string("invalid_api_key"));
  const auto served = c.Get("/v1/telemetry", kAuth);
  CHECK(served);
  CHECK_EQ(served->status, 200);
  srv.stop();
  std::printf("api key: 401 without it, 200 with it\n");
}

}  // namespace

int main() {
  test_shape();
  test_prefix();
  test_serial_spec();
  test_scheduler_slots();
  test_loading();
  test_api_key();
  std::printf("telemetry_test: OK\n");
  return 0;
}
