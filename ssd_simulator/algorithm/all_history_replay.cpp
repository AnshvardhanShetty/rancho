// Replay requests in arrival order and count the prompt blocks SSD saves.
// process_request() shows one request from start to finish:
//   1. Read the prefix available in HBM and SSD before changing either cache.
//   2. Make room in HBM. Decide whether each evicted block is worth saving.
//   3. Fill the freed slots and count which tier served the request.
// The predictor supplies the scores. The controller enforces the write budget.
#include "ssd_replay_types.hpp"

// The simulator owns the two caches, the write allowance and per-block history.
class SsdReplay {
  const ReplaySettings &settings;
  MappedArray<int32_t> block_counts, block_ids;
  MappedArray<int64_t> arrival_times, token_counts;
  unique_ptr<MappedArray<double>> scores;
  unique_ptr<MappedArray<uint8_t>> recorded_writes;
  unique_ptr<MappedArray<EvictionRecord>> expected;
  LruCache hbm_cache, ssd_cache;
  SsdWriteController controller;
  vector<int32_t> seen_in_request, fetched_in_request, last_request,
      touch_count, prior_evictions, entered_hbm_at;
  vector<uint8_t> previously_written, programs;
  ofstream decision_log, rows, eviction_log, event_log, debug;
  SHA256_CTX decision_hash;
  BlockDigest eviction_hash, event_hash;
  ReplayMetrics measured_totals;
  int64_t eviction_count = 0;
  size_t block_offset = 0;
  string initial_hbm_hash, initial_ssd_hash;
  uint64_t zero_cost_offers = 0, startup_paid = 0, threshold_paid = 0,
           declined = 0;

public:
  explicit SsdReplay(const ReplaySettings &config);

private:
  // Keep the first occurrence of each requested block, in prompt order.
  vector<int> unique_request_blocks(int request_index) {
    vector<int> distinct_blocks;
    distinct_blocks.reserve(block_counts[request_index]);
    for (int j = 0; j < block_counts[request_index]; j++) {
      int block = block_ids[block_offset + j];
      require_condition(block >= 0 && block < settings.block_id_count,
                        "block ID");
      if (seen_in_request[block] != request_index) {
        seen_in_request[block] = request_index;
        distinct_blocks.push_back(block);
      }
    }
    return distinct_blocks;
  }

  // Stop at the first missing block. Count each readable position, but fetch
  // each SSD block only once.
  void read_cached_prefix(int request_index, int64_t cap, ReplayMetrics &row,
                          vector<int> &fetched_blocks) {
    for (int j = 0; j < cap; j++) {
      if (!hbm_cache.has(block_ids[block_offset + j]))
        break;
      row.hbm_prefix++;
    }
    // Next, find how far the same request can read with both caches.
    for (int j = 0; j < cap; j++) {
      int block = block_ids[block_offset + j];
      if (hbm_cache.has(block)) {
        row.prefix++;
        continue;
      }
      if (!ssd_cache.has(block))
        break;
      require_condition(last_request[block] >= 0, "SSD contains cold hash");
      row.prefix++;
      row.ssd_positions++;
      if (fetched_in_request[block] != request_index) {
        fetched_in_request[block] = request_index;
        ssd_cache.touch(block);
        row.ssd_payloads++;
        fetched_blocks.push_back(block);
      }
    }
  }

  // Only a block missing from SSD costs a write. Test its saved score against
  // the current cutoff.
  bool should_write(int64_t eviction_id, int request_index, int block,
                    int64_t now, bool desired) {
    if (settings.mode == "bits") {
      require_condition(!desired ||
                            controller.written_blocks < settings.write_budget,
                        "forced budget");
      return desired;
    }
    if (settings.mode == "all")
      return controller.written_blocks < settings.write_budget;
    if (settings.mode == "coin")
      return controller.written_blocks < settings.write_budget &&
             random_value(eviction_id, settings.seed) < 0.5;
    require_condition(scores && size_t(eviction_id) < scores->n,
                      "score coverage");
    double score = (*scores)[eviction_id];
    require_condition(isfinite(score) && score >= 0, "score value");
    WriteCutoff cutoff = controller.cutoff_for(now);
    bool admit = controller.written_blocks < settings.write_budget &&
                 (!cutoff.ready || score > cutoff.score ||
                  (score == cutoff.score &&
                   random_value(eviction_id, settings.seed) < cutoff.tie));

    startup_paid += admit && !cutoff.ready;
    threshold_paid += admit && cutoff.ready;
    declined += !admit;
    record_decision(eviction_id, request_index, block, now,
                    (*scores)[eviction_id], score, cutoff, admit);
    controller.observe(score, 1, eviction_id, now);
    return admit;
  }

  void write_to_ssd(int block, int64_t eviction_id, ReplayMetrics &row) {
    require_condition(controller.written_blocks < settings.write_budget,
                      "write budget");
    controller.written_blocks++;
    row.reprograms += previously_written[block];
    previously_written[block] = 1;
    programs[eviction_id / 8] |= uint8_t(1u << (eviction_id % 8));
    int recycle = -1;
    if (ssd_cache.n == ssd_cache.cap) {
      recycle = ssd_cache.pop();
      row.ssd_evictions++;
    }
    ssd_cache.add(block, recycle);
  }

  // The next eviction must match the block for which the model produced this
  // score.
  void handle_eviction(int request_index, int64_t now, int block,
                       ReplayMetrics &row, vector<int> &offered_blocks) {
    require_condition(last_request[block] >= 0 && entered_hbm_at[block] >= 0,
                      "victim history");
    EvictionRecord ev{request_index,          block,
                      last_request[block],    touch_count[block],
                      prior_evictions[block], entered_hbm_at[block]};
    if (expected) {
      require_condition(
          size_t(eviction_count) < expected->n &&
              !memcmp(&ev, &(*expected)[eviction_count], sizeof ev),
          "HBM eviction identity mismatch at " + to_string(eviction_count));
    }
    if (eviction_log)
      eviction_log.write((char *)&ev, sizeof ev);
    for (int32_t x : {ev.row, ev.block, ev.last_request, ev.touch_count,
                      ev.prior_evictions, ev.entered_hbm_at})
      eviction_hash.add(x);
    emit_event(block, request_index);
    prior_evictions[block]++;
    row.evictions++;
    offered_blocks.push_back(block);
    int64_t eviction_id = eviction_count++;
    if (programs.size() < size_t((eviction_count + 7) / 8))
      programs.push_back(0);

    bool desired = false;
    if (settings.mode == "bits") {
      require_condition(size_t(eviction_id / 8) < recorded_writes->n,
                        "decision bit coverage");
      desired = ((*recorded_writes)[eviction_id / 8] >> (eviction_id % 8)) & 1;
    }
    if (ssd_cache.has(block)) {
      require_condition(!desired, "fixed program on resident copy");
      ssd_cache.touch(block);
      row.free_retained++;
      if (settings.mode == "quantile") {
        WriteCutoff cutoff = controller.cutoff_for(now, 0);
        require_condition(size_t(eviction_id) < scores->n,
                          "free score coverage");
        record_decision(eviction_id, request_index, block, now,
                        (*scores)[eviction_id], INFINITY, cutoff, true);
        controller.observe(INFINITY, 0, eviction_id, now);
        ++zero_cost_offers;
      }

      return;
    }
    row.absent_offers++;
    if (should_write(eviction_id, request_index, block, now, desired))
      write_to_ssd(block, eviction_id, row);
  }

  // Protect blocks the request already has in HBM, then evict only enough to
  // fit the rest.
  void update_hbm(int request_index, int64_t now,
                  const vector<int> &distinct_blocks, ReplayMetrics &row,
                  vector<int> &offered_blocks) {
    int missing = 0;
    for (int block : distinct_blocks) {
      if (hbm_cache.has(block))
        hbm_cache.touch(block);
      else
        missing++;
    }
    vector<int> free_slots;
    while (settings.hbm_capacity - hbm_cache.n < missing) {
      int block = hbm_cache.victim();
      handle_eviction(request_index, now, block, row, offered_blocks);
      free_slots.push_back(hbm_cache.pop());
    }
    for (int block : distinct_blocks)
      if (!hbm_cache.has(block)) {
        if (last_request[block] >= 0) {
          emit_event(~block, request_index);
          row.eligible_raw++;
        }
        int recycle = -1;
        if (!free_slots.empty()) {
          recycle = free_slots.back();
          free_slots.pop_back();
        }
        hbm_cache.add(block, recycle);
        entered_hbm_at[block] = request_index;
      }
    require_condition(free_slots.empty(), "unused HBM slots");
    for (int block : distinct_blocks) {
      last_request[block] = request_index;
      require_condition(touch_count[block] < INT_MAX, "frequency overflow");
      touch_count[block]++;
    }
  }

  // Record the decision before charging it so another replay can verify the
  // same choices.
  void record_decision(int64_t eviction_id, int row, int block, int64_t now,
                       double prediction, double score, WriteCutoff cutoff,
                       bool admitted) {
    int64_t integers[] = {eviction_id,
                          row,
                          block,
                          now,
                          uint32_t(prior_evictions[block] - 1),
                          cutoff.ready,
                          admitted,
                          controller.written_blocks};
    double values[] = {prediction, score, cutoff.score, cutoff.tie};
    SHA256_Update(&decision_hash, integers, sizeof integers);
    SHA256_Update(&decision_hash, values, sizeof values);
    if (settings.block_id_count <= 4096 || eviction_id < 2000 ||
        eviction_id % 1000 == 0)
      decision_log << eviction_id << " " << row << " " << block << " " << now
                   << " " << uint32_t(prior_evictions[block] - 1) << " "
                   << setprecision(17) << prediction << " " << score << " "
                   << cutoff.score << " " << cutoff.tie << " " << cutoff.ready
                   << " " << admitted << " " << controller.written_blocks
                   << "\n";
  }

  void emit_event(int32_t block, int32_t request_index) {
    event_hash.add(block);
    event_hash.add(request_index);
    if (event_log) {
      int32_t z[2] = {block, request_index};
      event_log.write((char *)z, sizeof z);
    }
  }

  // Handle one measured request. An oversized request bypasses both caches.
  void process_request(int request_index, int64_t now) {
    ReplayMetrics row;
    row.requests = 1;
    row.prompt_blocks = block_counts[request_index];
    row.prompt_tokens = token_counts[request_index];
    row.tail_tokens = token_counts[request_index] % 16;
    // Cache whole 16-token blocks and leave at least the final token to compute.
    int64_t cap = token_counts[request_index] > 0
                      ? (token_counts[request_index] - 1) / 16
                      : 0;
    row.cap_lost = block_counts[request_index] - cap;
    require_condition(cap >= 0 && cap <= block_counts[request_index] &&
                          row.cap_lost <= 1,
                      "prefix cap");

    const auto distinct_blocks = unique_request_blocks(request_index);
    row.bypass = distinct_blocks.size() > size_t(settings.hbm_capacity);
    vector<int> offered_blocks, fetched_blocks;
    const int64_t writes_before = controller.written_blocks;
    if (!row.bypass) {
      read_cached_prefix(request_index, cap, row, fetched_blocks);
      update_hbm(request_index, now, distinct_blocks, row, offered_blocks);
    }
    row.writes = controller.written_blocks - writes_before;
    record_request(request_index, now, row, offered_blocks, fetched_blocks);
  }

public:
  // Skip requests before evaluation. Both caches and the write counter start
  // empty.
  void run() {
    for (int request_index = 0; request_index < int(block_counts.n);
         request_index++) {
      int64_t now = arrival_times[request_index];
      require_condition(request_index == 0 ||
                            now >= arrival_times[request_index - 1],
                        "nonmonotonic timestamps");
      require_condition(
          block_counts[request_index] >= 0 &&
              block_offset + size_t(block_counts[request_index]) <=
                  block_ids.n &&
              token_counts[request_index] >= 0 &&
              token_counts[request_index] / 16 == block_counts[request_index],
          "token/hash mapping");
      if (now < settings.start_us) {
        block_offset += block_counts[request_index];
        continue;
      }

      if (now >= settings.stop_us)
        break;
      process_request(request_index, now);
      block_offset += block_counts[request_index];
    }
  }

private:
  void record_request(int request_index, int64_t now, const ReplayMetrics &row,
                      const vector<int> &offered_blocks,
                      const vector<int> &fetched_blocks) {
    require_condition(row.prefix >= row.hbm_prefix &&
                          row.ssd_positions <= row.prefix - row.hbm_prefix,
                      "prefix metric invariant");
    measured_totals.requests += row.requests;
    measured_totals.prompt_blocks += row.prompt_blocks;
    measured_totals.prompt_tokens += row.prompt_tokens;
    measured_totals.tail_tokens += row.tail_tokens;
    measured_totals.hbm_prefix += row.hbm_prefix;
    measured_totals.prefix += row.prefix;
    measured_totals.ssd_positions += row.ssd_positions;
    measured_totals.ssd_payloads += row.ssd_payloads;
    measured_totals.writes += row.writes;
    measured_totals.evictions += row.evictions;
    measured_totals.absent_offers += row.absent_offers;
    measured_totals.free_retained += row.free_retained;
    measured_totals.eligible_raw += row.eligible_raw;
    measured_totals.bypass += row.bypass;
    measured_totals.cap_lost += row.cap_lost;
    measured_totals.reprograms += row.reprograms;
    measured_totals.ssd_evictions += row.ssd_evictions;

    int64_t z[13] = {request_index,
                     now,
                     block_counts[request_index],
                     row.hbm_prefix,
                     row.prefix,
                     row.ssd_positions,
                     row.ssd_payloads,
                     row.writes,
                     row.evictions,
                     row.bypass,
                     row.cap_lost,
                     row.eligible_raw,
                     token_counts[request_index]};
    rows.write((char *)z, sizeof z);
    if (debug) {
      debug << "{\"row\":" << request_index << ",\"now\":" << now
            << ",\"metrics\":" << metrics_json(row)
            << ",\"writes_total\":" << controller.written_blocks
            << ",\"hbm\":" << hbm_cache.json()
            << ",\"ssd\":" << ssd_cache.json() << ",\"offers\":[";
      for (size_t j = 0; j < offered_blocks.size(); j++) {
        if (j)
          debug << ',';
        debug << offered_blocks[j];
      }
      debug << "],\"fetched\":[";
      for (size_t j = 0; j < fetched_blocks.size(); j++) {
        if (j)
          debug << ',';
        debug << fetched_blocks[j];
      }
      debug << "]}\n";
    }
  }

public:
  // Save the decisions and counters in the format used by the independent
  // replay checker.
  void save_results() {
    const auto &out = settings.out;
    decision_log.close();
    unsigned char decision_bytes[32];
    SHA256_Final(decision_bytes, &decision_hash);
    ostringstream decision_digest;
    for (auto byte : decision_bytes)
      decision_digest << hex << setw(2) << setfill('0') << int(byte);
    ofstream policy(out + ".hbf_policy.json");
    policy << "{\"score_rule\":\"raw_prediction\","
           << "\"score_history\":\"" << settings.window
           << "\",\"demand_window\":\""
           << (controller.expanding ? "all" : "20000") << "\""
           << ",\"refresh_offers\":1000,\"half_behind\":true,"
           << "\"history_repricing\":false,\"ssd_overrides\":false,"
           << "\"repeat_gain\":1,\"zero_cost_offers\":" << zero_cost_offers
           << ",\"boosted_positive_cost_offers\":" << 0
           << ",\"startup_writes\":" << startup_paid
           << ",\"cutoff_writes\":" << threshold_paid
           << ",\"declined\":" << declined << ",\"decision_sha256\":\""
           << decision_digest.str() << "\"}\n";
    policy.close();
    require_condition(bool(policy), "policy receipt");
    require_condition(controller.written_blocks <= settings.write_budget &&
                          measured_totals.writes == controller.written_blocks,
                      "final wallet identity");
    rows.close();
    require_condition(bool(rows), "row output flush");
    if (eviction_log) {
      eviction_log.close();
      require_condition(bool(eviction_log), "eviction flush");
    }
    if (event_log) {
      event_log.close();
      require_condition(bool(event_log), "events flush");
    }
    ofstream bitsout(out + ".programs.bits", ios::binary);
    bitsout.write((char *)programs.data(), programs.size());
    bitsout.close();
    require_condition(bool(bitsout), "program bit output");
    cout << "{\"event\":\"result\",\"status\":\"PASS\",\"schema\":\"ssd_joint_"
            "prefix_"
            "atomic_v1\",\"physical_scope\":\"request_atomic_hash_deduplicated_"
            "HBM_not_"
            "vLLM_slots\",\"primary_metric\":\"ssd_fetched_prefix_positions\","
            "\"session_filter\":false,\"budget\":"
         << settings.write_budget << ",\"writes\":" << controller.written_blocks
         << ",\"W_pre\":" << 0 << ",\"W_test\":" << controller.written_blocks
         << ",\"processed_evictions\":" << eviction_count
         << ",\"warm_evictions\":" << 0
         << ",\"controller_observations\":" << controller.observations
         << ",\"repricing_snapshots\":0" << ",\"peak_hbm\":" << hbm_cache.peak
         << ",\"peak_ssd\":" << ssd_cache.peak << ",\"warm_hbm_sha256\":\""
         << initial_hbm_hash << "\",\"warm_ssd_sha256\":\"" << initial_ssd_hash
         << "\",\"final_hbm_sha256\":\"" << hbm_cache.hash()
         << "\",\"final_ssd_sha256\":\"" << ssd_cache.hash()
         << "\",\"eviction_records_sha256\":\"" << eviction_hash.finish()
         << "\",\"hbm_signed_event_sha256\":\"" << event_hash.finish()
         << "\",\"total\":" << metrics_json(measured_totals)
         << ",\"evaluation\":" << metrics_json(measured_totals) << "}" << endl;
  }
};
// Open the inputs, allocate the two empty caches, and start the output files.
SsdReplay::SsdReplay(const ReplaySettings &config)
    : settings(config), block_counts(config.prefix + "_nb.i32"),
      block_ids(config.prefix + "_ids.i32"),
      arrival_times(config.prefix + "_ts.i64"),
      token_counts(config.options.at("--tokens")),
      hbm_cache(config.block_id_count,
                min(config.block_id_count, config.hbm_capacity)),
      ssd_cache(config.block_id_count,
                int(min<int64_t>(config.block_id_count, config.ssd_capacity))),
      controller(config.write_budget, config.start_us, config.end_us),
      seen_in_request(config.block_id_count, -1),
      fetched_in_request(config.block_id_count, -1),
      last_request(config.block_id_count, -1),
      touch_count(config.block_id_count),
      prior_evictions(config.block_id_count),
      entered_hbm_at(config.block_id_count, -1),
      previously_written(config.block_id_count) {
  const auto &options = settings.options;
  const auto &out = settings.out;
  require_condition(block_counts.n == arrival_times.n &&
                        block_counts.n == token_counts.n &&
                        block_counts.n <= INT_MAX,
                    "request shapes");
  if (options.count("--scores"))
    scores = make_unique<MappedArray<double>>(options.at("--scores"));
  require_condition(settings.mode != "quantile" || scores,
                    "quantile scores required");

  // Accept historical input bundles with a warm-up bitmap. This replay starts
  // cold.
  if (options.count("--warm-program-bits")) {
    MappedArray<uint8_t> checked(options.at("--warm-program-bits"));
  }
  if (options.count("--fixed-program-bits"))
    recorded_writes =
        make_unique<MappedArray<uint8_t>>(options.at("--fixed-program-bits"));
  require_condition(settings.mode != "bits" || recorded_writes,
                    "fixed bits required");
  if (options.count("--expected-evictions"))
    expected = make_unique<MappedArray<EvictionRecord>>(
        options.at("--expected-evictions"));
  require_condition(access((out + ".rows.i64").c_str(), F_OK) != 0 &&
                        access((out + ".programs.bits").c_str(), F_OK) != 0,
                    "output already exists");
  for (string k : {"--evictions-out", "--events-out", "--debug-jsonl"})
    if (options.count(k))
      require_condition(access(options.at(k).c_str(), F_OK) != 0,
                        "output already exists " + k);

  controller.expanding = settings.window == "expanding";
  controller.order.combine_equal = controller.expanding;
  decision_log.open(out + ".decisions.tsv");
  decision_log
      << "eviction request block time prior_evictions prediction score "
         "cutoff tie ready admitted spent_before\n";
  SHA256_Init(&decision_hash);

  rows.open(out + ".rows.i64", ios::binary);
  require_condition(bool(rows), "rows output");
  if (options.count("--evictions-out")) {
    eviction_log.open(options.at("--evictions-out"), ios::binary);
    require_condition(bool(eviction_log), "eviction output");
  }
  if (options.count("--events-out")) {
    event_log.open(options.at("--events-out"), ios::binary);
    require_condition(bool(event_log), "event output");
  }
  if (options.count("--debug-jsonl")) {
    debug.open(options.at("--debug-jsonl"));
    require_condition(bool(debug), "debug output");
  }

  require_condition(hbm_cache.n == 0 && ssd_cache.n == 0 &&
                        controller.written_blocks == 0,
                    "Expected empty caches at evaluation start");
  initial_hbm_hash = hbm_cache.hash();
  initial_ssd_hash = ssd_cache.hash();
}

int main(int argc, char **argv) {
  try {
    const auto settings = read_settings(argc, argv);
    SsdReplay replay(settings);
    replay.run();
    replay.save_results();
    return 0;
  } catch (const exception &e) {
    cerr << "ssd_prefix_replay: " << e.what() << '\n';
    return 2;
  }
}
