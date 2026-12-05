// Replay SSD evictions using raw reuse scores. Expanding history uses all
// earlier offers for demand and ranking.
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <openssl/sha.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
using namespace std;
// Stop with a readable error if a required input or state check fails.
static void require_condition(bool ok, const string &why) {
  if (!ok)
    throw runtime_error(why);
}
template <class T> struct MappedArray {
  int fd = -1;
  size_t n = 0, bytes = 0;
  const T *p = nullptr;
  // Open and map a read-only typed array without copying the entire file into
  // RAM.
  explicit MappedArray(const string &s) {
    fd = open(s.c_str(), O_RDONLY);
    require_condition(fd >= 0, "open " + s);
    struct stat st{};
    require_condition(fstat(fd, &st) == 0, "stat " + s);
    bytes = st.st_size;
    require_condition(bytes % sizeof(T) == 0, "unaligned " + s);
    n = bytes / sizeof(T);
    if (bytes) {
      void *z = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
      require_condition(z != MAP_FAILED, "mmap " + s);
      p = (T *)z;
    }
  }
  // Unmap the input bytes and close their file descriptor.
  ~MappedArray() {
    if (bytes)
      munmap((void *)p, bytes);
    if (fd >= 0)
      close(fd);
  }
  // Check the index and return the selected mapped-array element.
  const T &operator[](size_t i) const {
    require_condition(i < n, "mapped index");
    return p[i];
  }
};
struct BlockDigest {
  SHA256_CTX c;
  // Start a SHA-256 checksum for a sequence of block IDs.
  BlockDigest() { SHA256_Init(&c); }
  // Add this integer's bytes to the running checksum.
  void add(int32_t x) { SHA256_Update(&c, &x, 4); }
  // Finish a copy of the hash state and return its hexadecimal checksum.
  string finish() const {
    auto q = c;
    unsigned char b[32];
    SHA256_Final(b, &q);
    ostringstream z;
    for (auto x : b)
      z << hex << setw(2) << setfill('0') << int(x);
    return z.str();
  }
};
// One block leaving GPU memory: row, block, last-touch row, request-touch
// count, prior eviction count (excluding this eviction), and residency-start
// row.
struct EvictionRecord {
  int32_t row, block, last, freq, nev, born;
};
static_assert(sizeof(EvictionRecord) == 24);
// Mix integer bits to obtain a reproducible hash for deterministic choices.
static uint64_t mix_hash(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}
// Convert an event ID and seed into a repeatable equal-score decision draw.
static double random_value(int64_t id, uint64_t seed) {
  return double(mix_hash(uint64_t(id) * 0x9e3779b97f4a7c15ULL ^ seed ^
                         0x5bf03635ULL) >>
                11) /
         9007199254740992.;
}
// Portable order-statistics treap. Allocation is bounded by live history plus
// one temporary observation; deleting old observations recycles their nodes.
// Keep recent scores sorted so the controller can find a rank cutoff.
class ScoreHistory {
  using Key = pair<double, int64_t>;
  struct Item {
    Key key;
    uint64_t priority;
    int left = -1, right = -1, size = 1, copies = 1;
  };
  vector<Item> nodes;
  vector<int> free;
  int root = -1;
  // Return the number of entries in this subtree, using zero for a missing
  // child.
  int count(int x) const { return x < 0 ? 0 : nodes[x].size; }
  // Recalculate a score-tree node's subtree size after changing its children.
  void pull(int x) {
    if (x >= 0)
      nodes[x].size =
          nodes[x].copies + count(nodes[x].left) + count(nodes[x].right);
  }
  // Rotate a score-tree child upward while preserving key order and refreshing
  // subtree sizes.
  int rotate_left(int x) {
    int y = nodes[x].right;
    nodes[x].right = nodes[y].left;
    nodes[y].left = x;
    pull(x);
    pull(y);
    return y;
  }
  // Rotate the left score-tree child upward and refresh both subtree sizes.
  int rotate_right(int x) {
    int y = nodes[x].left;
    nodes[x].left = nodes[y].right;
    nodes[y].right = x;
    pull(x);
    pull(y);
    return y;
  }
  // Recursively insert a score-tree node while preserving key order, priorities
  // and subtree sizes.
  int put(int x, int y) {
    if (x < 0)
      return y;
    // The expanding rank needs counts of equal scores, so store them in one
    // node.
    if (combine_equal && nodes[x].key.first == nodes[y].key.first) {
      ++nodes[x].copies;
      free.push_back(y);
      pull(x);
      return x;
    }
    require_condition(nodes[x].key != nodes[y].key, "duplicate history ID");
    if (nodes[y].key < nodes[x].key) {
      nodes[x].left = put(nodes[x].left, y);
      if (nodes[nodes[x].left].priority > nodes[x].priority)
        x = rotate_right(x);
    } else {
      nodes[x].right = put(nodes[x].right, y);
      if (nodes[nodes[x].right].priority > nodes[x].priority)
        x = rotate_left(x);
    }
    pull(x);
    return x;
  }
  // Join two ordered score subtrees while preserving their priority invariant.
  int merge(int l, int r) {
    if (l < 0)
      return r;
    if (r < 0)
      return l;
    if (nodes[l].priority > nodes[r].priority) {
      nodes[l].right = merge(nodes[l].right, r);
      pull(l);
      return l;
    }
    nodes[r].left = merge(l, nodes[r].left);
    pull(r);
    return r;
  }
  // Delete a score key, recycle its node and repair ancestor subtree sizes.
  int remove(int x, const Key &k) {
    require_condition(x >= 0, "missing history key");
    if (k == nodes[x].key) {
      int z = merge(nodes[x].left, nodes[x].right);
      free.push_back(x);
      return z;
    }
    if (k < nodes[x].key)
      nodes[x].left = remove(nodes[x].left, k);
    else
      nodes[x].right = remove(nodes[x].right, k);
    pull(x);
    return x;
  }

  // Discard all score-tree entries and reset its root and reusable-node list.
public:
  bool combine_equal = false;
  void clear() {
    nodes.clear();
    free.clear();
    root = -1;
  }
  // Insert an identity into this ordered data structure, using a reusable slot
  // when available.
  void insert(Key k) {
    int x;
    if (free.empty()) {
      x = nodes.size();
      nodes.push_back({});
    } else {
      x = free.back();
      free.pop_back();
    }
    nodes[x] = {k, mix_hash(uint64_t(k.second) ^ 0xd6e8feb86659fd93ULL), -1, -1,
                1};
    root = put(root, x);
  }
  // Remove this score key and recycle its tree node.
  void erase(Key k) { root = remove(root, k); }
  // Count score keys strictly smaller than this key without sorting the full
  // history again.
  size_t order_of_key(Key k) const {
    int x = root;
    size_t n = 0;
    while (x >= 0) {
      if (nodes[x].key < k) {
        n += count(nodes[x].left) + nodes[x].copies;
        x = nodes[x].right;
      } else
        x = nodes[x].left;
    }
    return n;
  }
  // Use subtree sizes to find the key at sorted position k.
  const Key *find_by_order(size_t k) const {
    int x = root;
    while (x >= 0) {
      size_t l = count(nodes[x].left);
      if (l <= k && k < l + nodes[x].copies)
        return &nodes[x].key;
      if (k < l)
        x = nodes[x].left;
      else {
        k -= l + nodes[x].copies;
        x = nodes[x].right;
      }
    }
    throw runtime_error("history order out of bounds");
  }
};
struct CacheSlot {
  int32_t b = -1, prev = -1, next = -1;
};
// Store block IDs and their order of use; no KV payload is allocated here.
struct LruCache {
  vector<int32_t> slot;
  vector<CacheSlot> nd;
  int cap, n = 0, head = -1, tail = -1;
  int64_t peak = 0;
  // Create an empty cache that will replace its least recently used block.
  LruCache(int nb, int c) : slot(nb, -1), cap(c) {
    nd.reserve(min(c, 1000000));
  }
  // Check whether this block ID is currently stored in the cache.
  bool has(int b) const { return slot[b] >= 0; }
  // Move a present block to the most recently used end; do not write another
  // copy.
  void touch(int b) {
    int s = slot[b];
    require_condition(s >= 0, "touch absent");
    if (s == head)
      return;
    auto &z = nd[s];
    if (z.prev >= 0)
      nd[z.prev].next = z.next;
    else
      head = z.next;
    if (z.next >= 0)
      nd[z.next].prev = z.prev;
    else
      tail = z.prev;
    z.prev = -1;
    z.next = head;
    if (head >= 0)
      nd[head].prev = s;
    head = s;
    if (tail < 0)
      tail = s;
  }
  // Remove the least recently used block and return its now-reusable storage
  // slot.
  int pop() {
    require_condition(tail >= 0, "empty eviction");
    int s = tail, b = nd[s].b;
    tail = nd[s].prev;
    if (tail >= 0)
      nd[tail].next = -1;
    else
      head = -1;
    slot[b] = -1;
    n--;
    nd[s].b = -1;
    return s;
  }
  // Return the least recently used block without removing it.
  int victim() const {
    require_condition(tail >= 0, "empty victim");
    return nd[tail].b;
  }
  // Insert an absent block in a new or recycled slot and mark it most recently
  // used.
  void add(int b, int recycled = -1) {
    require_condition(!has(b) && n < cap, "cache insert geometry");
    int s = recycled;
    if (s < 0) {
      s = nd.size();
      nd.push_back({});
    }
    require_condition(s < int(nd.size()) && nd[s].b < 0, "recycled slot");
    nd[s] = {b, -1, head};
    if (head >= 0)
      nd[head].prev = s;
    head = s;
    if (tail < 0)
      tail = s;
    slot[b] = s;
    n++;
    peak = max(peak, int64_t(n));
  }
  // Hash cache contents in use order so another replay can check the final
  // state.
  string hash() const {
    BlockDigest h;
    int count = 0;
    for (int s = head; s >= 0; s = nd[s].next) {
      h.add(nd[s].b);
      require_condition(++count <= n, "cache cycle");
    }
    require_condition(count == n, "cache length");
    return h.finish();
  }
  // Write counters or ordered cache IDs in the JSON shape used by the caller.
  string json() const {
    ostringstream s;
    s << '[';
    bool comma = false;
    for (int p = head; p >= 0; p = nd[p].next) {
      if (comma)
        s << ',';
      comma = true;
      s << nd[p].b;
    }
    s << ']';
    return s.str();
  }
};
#include "all_history_cutoff.hpp"
struct ReplayMetrics {
  int64_t requests = 0, prompt_blocks = 0, prompt_tokens = 0, tail_tokens = 0,
          hbm_prefix = 0, prefix = 0, ssd_positions = 0, ssd_payloads = 0,
          writes = 0, evictions = 0, absent_offers = 0, free_retained = 0,
          eligible_raw = 0, bypass = 0, cap_lost = 0, reprograms = 0,
          ssd_evictions = 0;
};
// Serialize the replay counters; these are block-position counts, not GPU
// timings.
static string metrics_json(const ReplayMetrics &m) {
  ostringstream s;
  s << "{\"requests\":" << m.requests
    << ",\"prompt_blocks\":" << m.prompt_blocks
    << ",\"prompt_tokens\":" << m.prompt_tokens
    << ",\"unrepresented_tail_tokens\":" << m.tail_tokens
    << ",\"hbm_only_prefix_positions\":" << m.hbm_prefix
    << ",\"combined_prefix_positions\":" << m.prefix
    << ",\"ssd_fetched_prefix_positions\":" << m.ssd_positions
    << ",\"ssd_payload_reads\":" << m.ssd_payloads
    << ",\"incremental_prefix_positions\":" << m.prefix - m.hbm_prefix
    << ",\"physical_writes\":" << m.writes
    << ",\"hbm_evictions\":" << m.evictions
    << ",\"absent_offers\":" << m.absent_offers
    << ",\"free_retained\":" << m.free_retained
    << ",\"raw_repeated_hbm_misses_diagnostic\":" << m.eligible_raw
    << ",\"oversized_bypass\":" << m.bypass
    << ",\"last_token_cap_excluded_positions\":" << m.cap_lost
    << ",\"reprograms\":" << m.reprograms
    << ",\"ssd_evictions\":" << m.ssd_evictions << '}';
  return s.str();
}
// Replay the specified repeat preference and shared HBF controller.
int main(int argc, char **argv) {
  try {
    const set<string> allowed = {"--prefix",
                                 "--out-prefix",
                                 "--mode",
                                 "--nb",
                                 "--hbm",
                                 "--ssd",
                                 "--budget",
                                 "--eval-start-us",
                                 "--end-us",
                                 "--stop-us",
                                 "--seed",
                                 "--tokens",
                                 "--scores",
                                 "--warm-program-bits",
                                 "--fixed-program-bits",
                                 "--score-history",
                                 "--expected-evictions",
                                 "--evictions-out",
                                 "--events-out",
                                 "--debug-jsonl"};
    map<string, string> a;
    for (int j = 1; j < argc; j++) {
      string k = argv[j];
      require_condition(allowed.count(k) && j + 1 < argc && !a.count(k),
                        "option " + k);
      a[k] = argv[++j];
    }
    auto req = [&](string k) {
      require_condition(a.count(k), "missing " + k);
      return a[k];
    };
    auto val = [&](string k, string d) { return a.count(k) ? a[k] : d; };
    string p = req("--prefix"), out = req("--out-prefix"),
           mode = val("--mode", "quantile");
    int block_id_count = stoi(req("--nb")), hbm_capacity = stoi(req("--hbm"));
    int64_t ssd_capacity = stoll(req("--ssd")),
            write_budget = stoll(req("--budget")),
            split = stoll(req("--eval-start-us")),
            end = stoll(val("--end-us", "604800000000")),
            stop = stoll(val("--stop-us", to_string(end)));
    uint64_t seed = stoull(val("--seed", "17"));
    require_condition(block_id_count > 0 && hbm_capacity > 0 &&
                          ssd_capacity > 0 && write_budget >= 0 && split >= 0 &&
                          end > split && stop <= end && stop >= 0,
                      "geometry");
    require_condition(mode == "quantile" || mode == "all" || mode == "coin" ||
                          mode == "bits",
                      "mode");
    double coin = 0.5;
    MappedArray<int32_t> block_counts(p + "_nb.i32"), block_ids(p + "_ids.i32");
    MappedArray<int64_t> arrival_times(p + "_ts.i64"),
        token_counts(req("--tokens"));
    require_condition(block_counts.n == arrival_times.n &&
                          block_counts.n == token_counts.n &&
                          block_counts.n <= INT_MAX,
                      "request shapes");
    unique_ptr<MappedArray<double>> scores;
    if (a.count("--scores"))
      scores = make_unique<MappedArray<double>>(a["--scores"]);
    require_condition(mode != "quantile" || scores, "quantile scores required");
    unique_ptr<MappedArray<uint8_t>> warmbits, fixedbits;
    if (a.count("--warm-program-bits"))
      warmbits = make_unique<MappedArray<uint8_t>>(a["--warm-program-bits"]);
    if (a.count("--fixed-program-bits"))
      fixedbits = make_unique<MappedArray<uint8_t>>(a["--fixed-program-bits"]);
    require_condition(mode != "bits" || fixedbits, "fixed bits required");
    unique_ptr<MappedArray<EvictionRecord>> expected;
    if (a.count("--expected-evictions"))
      expected =
          make_unique<MappedArray<EvictionRecord>>(a["--expected-evictions"]);
    require_condition(access((out + ".rows.i64").c_str(), F_OK) != 0 &&
                          access((out + ".programs.bits").c_str(), F_OK) != 0,
                      "output already exists");
    for (string k : {"--evictions-out", "--events-out", "--debug-jsonl"})
      if (a.count(k))
        require_condition(access(a[k].c_str(), F_OK) != 0,
                          "output already exists " + k);
    LruCache hbm_cache(block_id_count, min(block_id_count, hbm_capacity)),
        ssd_cache(block_id_count,
                  int(min<int64_t>(block_id_count, ssd_capacity)));
    vector<int32_t> mark(block_id_count, -1), fetched(block_id_count, -1),
        last(block_id_count, -1), freq(block_id_count), nev(block_id_count),
        born(block_id_count, -1);
    vector<uint8_t> ever(block_id_count), programs;
    const string window = req("--score-history");
    require_condition(window == "rolling" || window == "expanding",
                      "score-history option");
    HbfUnitController wallet(write_budget, split, end);
    wallet.expanding = window == "expanding";
    wallet.order.combine_equal = wallet.expanding;
    uint64_t zero_cost_offers = 0, boosted_offers = 0, startup_paid = 0,
             threshold_paid = 0, declined = 0;
    ofstream sampled_decisions(out + ".decisions.tsv");
    sampled_decisions
        << "eviction request block time prior_evictions prediction score "
           "cutoff tie ready admitted spent_before\n";
    SHA256_CTX decision_hash;
    SHA256_Init(&decision_hash);
    auto record_decision = [&](int64_t eid, int row, int block, int64_t now,
                               double prediction, double score,
                               HbfCutoff cutoff, bool admitted) {
      int64_t integers[] = {eid,
                            row,
                            block,
                            now,
                            uint32_t(nev[block] - 1),
                            cutoff.ready,
                            admitted,
                            wallet.written_blocks};
      double values[] = {prediction, score, cutoff.score, cutoff.tie};
      SHA256_Update(&decision_hash, integers, sizeof integers);
      SHA256_Update(&decision_hash, values, sizeof values);
      if (block_id_count <= 4096 || eid < 2000 || eid % 1000 == 0)
        sampled_decisions << eid << " " << row << " " << block << " " << now
                          << " " << uint32_t(nev[block] - 1) << " "
                          << setprecision(17) << prediction << " " << score
                          << " " << cutoff.score << " " << cutoff.tie << " "
                          << cutoff.ready << " " << admitted << " "
                          << wallet.written_blocks << "\n";
    };

    ofstream rows(out + ".rows.i64", ios::binary), evout, eventsout, debug;
    require_condition(bool(rows), "rows output");
    if (a.count("--evictions-out")) {
      evout.open(a["--evictions-out"], ios::binary);
      require_condition(bool(evout), "eviction output");
    }
    if (a.count("--events-out")) {
      eventsout.open(a["--events-out"], ios::binary);
      require_condition(bool(eventsout), "event output");
    }
    if (a.count("--debug-jsonl")) {
      debug.open(a["--debug-jsonl"]);
      require_condition(bool(debug), "debug output");
    }
    BlockDigest evhash, eventhash;
    ReplayMetrics total, eval;
    int64_t eviction_count = 0, Wpre = 0;
    size_t block_offset = 0;
    bool snapped = false, initialized = false;
    string warmh, warms;
    int64_t warmE = 0;
    auto emit_event = [&](int32_t block, int32_t request_index) {
      eventhash.add(block);
      eventhash.add(request_index);
      if (eventsout) {
        int32_t z[2] = {block, request_index};
        eventsout.write((char *)z, sizeof z);
      }
    };
    auto bit = [&](const MappedArray<uint8_t> &m, int64_t e) {
      require_condition(size_t(e / 8) < m.n, "decision bit coverage");
      return bool((m[e / 8] >> (e % 8)) & 1);
    };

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
      if (now < split) {
        block_offset += block_counts[request_index];
        continue;
      }

      if (now >= split && !snapped) {
        require_condition(hbm_cache.n == 0 && ssd_cache.n == 0 &&
                              wallet.written_blocks == 0,
                          "cold day4");
        Wpre = wallet.written_blocks;
        warmE = eviction_count;
        warmh = hbm_cache.hash();
        warms = ssd_cache.hash();
        snapped = true;
      }
      if (now >= stop)
        break;
      ReplayMetrics row;
      row.requests = 1;
      row.prompt_blocks = block_counts[request_index];
      row.prompt_tokens = token_counts[request_index];
      row.tail_tokens = token_counts[request_index] % 16;
      int64_t cap = token_counts[request_index] > 0
                        ? (token_counts[request_index] - 1) / 16
                        : 0;
      row.cap_lost = block_counts[request_index] - cap;
      require_condition(cap >= 0 && cap <= block_counts[request_index] &&
                            row.cap_lost <= 1,
                        "prefix cap");
      vector<int> distinct_blocks;
      distinct_blocks.reserve(block_counts[request_index]);
      for (int j = 0; j < block_counts[request_index]; j++) {
        int block = block_ids[block_offset + j];
        require_condition(block >= 0 && block < block_id_count, "block ID");
        if (mark[block] != request_index) {
          mark[block] = request_index;
          distinct_blocks.push_back(block);
        }
      }
      bool bypass = distinct_blocks.size() > size_t(hbm_capacity);
      row.bypass = bypass;
      vector<int> rowoffers, rowfetches;
      int64_t beforeW = wallet.written_blocks;
      if (!bypass) {
        for (int j = 0; j < cap; j++) {
          if (!hbm_cache.has(block_ids[block_offset + j]))
            break;
          row.hbm_prefix++;
        }
        // Entire prefix is selected and staged before any eviction callback.
        for (int j = 0; j < cap; j++) {
          int block = block_ids[block_offset + j];
          if (hbm_cache.has(block)) {
            row.prefix++;
            continue;
          }
          if (!ssd_cache.has(block))
            break;
          require_condition(last[block] >= 0, "SSD contains cold hash");
          row.prefix++;
          row.ssd_positions++;
          if (fetched[block] != request_index) {
            fetched[block] = request_index;
            ssd_cache.touch(block);
            row.ssd_payloads++;
            rowfetches.push_back(block);
          }
        }
        int missing = 0;
        for (int block : distinct_blocks) {
          if (hbm_cache.has(block))
            hbm_cache.touch(block);
          else
            missing++;
        }
        vector<int> free_slots;
        while (hbm_capacity - hbm_cache.n < missing) {
          int block = hbm_cache.victim();
          require_condition(last[block] >= 0 && born[block] >= 0,
                            "victim history");
          EvictionRecord ev{request_index, block,      last[block],
                            freq[block],   nev[block], born[block]};
          if (expected) {
            require_condition(
                size_t(eviction_count) < expected->n &&
                    !memcmp(&ev, &(*expected)[eviction_count], sizeof ev),
                "HBM eviction identity mismatch at " +
                    to_string(eviction_count));
          }
          if (evout)
            evout.write((char *)&ev, sizeof ev);
          for (int32_t x :
               {ev.row, ev.block, ev.last, ev.freq, ev.nev, ev.born})
            evhash.add(x);
          emit_event(block, request_index);
          nev[block]++;
          row.evictions++;
          rowoffers.push_back(block);
          int64_t eviction_id = eviction_count++;
          if (programs.size() < size_t((eviction_count + 7) / 8))
            programs.push_back(0);
          bool forced = mode == "bits" || (warmbits && now < split);
          bool desired =
              forced ? bit(warmbits && now < split ? *warmbits : *fixedbits,
                           eviction_id)
                     : false;
          if (ssd_cache.has(block)) {
            require_condition(!desired, "fixed program on resident copy");
            ssd_cache.touch(block);
            row.free_retained++;
            if (mode == "quantile") {
              HbfCutoff cutoff = wallet.cutoff_for(now, 0);
              require_condition(size_t(eviction_id) < scores->n,
                                "free score coverage");
              record_decision(eviction_id, request_index, block, now,
                              (*scores)[eviction_id], INFINITY, cutoff, true);
              wallet.observe(INFINITY, 0, eviction_id, now);
              ++zero_cost_offers;
            }
          } else if (now < 0) {
            require_condition(!desired, "negative-time program");
          } else {
            row.absent_offers++;
            bool admit = false;
            double score = 0;
            if (mode == "quantile") {
              require_condition(scores && size_t(eviction_id) < scores->n,
                                "score coverage");
              score = (*scores)[eviction_id];
              require_condition(isfinite(score) && score >= 0, "score value");
            }
            HbfCutoff cutoff = wallet.cutoff_for(now);
            if (forced) {
              admit = desired;
              require_condition(!admit || wallet.written_blocks < write_budget,
                                "forced budget");
            } else if (mode == "all") {
              admit = wallet.written_blocks < write_budget;
            } else if (mode == "coin") {
              admit = wallet.written_blocks < write_budget &&
                      random_value(eviction_id, seed) < coin;
            } else {
              admit = wallet.written_blocks < write_budget &&
                      (!cutoff.ready || score > cutoff.score ||
                       (score == cutoff.score &&
                        random_value(eviction_id, seed) < cutoff.tie));

              startup_paid += admit && !cutoff.ready;
              threshold_paid += admit && cutoff.ready;
              declined += !admit;
              record_decision(eviction_id, request_index, block, now,
                              (*scores)[eviction_id], score, cutoff, admit);
              wallet.observe(score, 1, eviction_id, now);
            }
            if (admit) {
              require_condition(wallet.written_blocks < write_budget,
                                "write budget");
              wallet.written_blocks++;
              row.reprograms += ever[block];
              ever[block] = 1;
              programs[eviction_id / 8] |= uint8_t(1u << (eviction_id % 8));
              int recycle = -1;
              if (ssd_cache.n == ssd_cache.cap) {
                recycle = ssd_cache.pop();
                row.ssd_evictions++;
              }
              ssd_cache.add(block, recycle);
            }
          }
          free_slots.push_back(hbm_cache.pop());
        }
        for (int block : distinct_blocks)
          if (!hbm_cache.has(block)) {
            if (last[block] >= 0) {
              emit_event(~block, request_index);
              row.eligible_raw++;
            }
            int recycle = -1;
            if (!free_slots.empty()) {
              recycle = free_slots.back();
              free_slots.pop_back();
            }
            hbm_cache.add(block, recycle);
            born[block] = request_index;
          }
        require_condition(free_slots.empty(), "unused HBM slots");
        for (int block : distinct_blocks) {
          last[block] = request_index;
          require_condition(freq[block] < INT_MAX, "frequency overflow");
          freq[block]++;
        }
      }
      row.writes = wallet.written_blocks - beforeW;
      require_condition(row.prefix >= row.hbm_prefix &&
                            row.ssd_positions <= row.prefix - row.hbm_prefix,
                        "prefix metric invariant");
      auto add = [&](ReplayMetrics &m) {
        m.requests += row.requests;
        m.prompt_blocks += row.prompt_blocks;
        m.prompt_tokens += row.prompt_tokens;
        m.tail_tokens += row.tail_tokens;
        m.hbm_prefix += row.hbm_prefix;
        m.prefix += row.prefix;
        m.ssd_positions += row.ssd_positions;
        m.ssd_payloads += row.ssd_payloads;
        m.writes += row.writes;
        m.evictions += row.evictions;
        m.absent_offers += row.absent_offers;
        m.free_retained += row.free_retained;
        m.eligible_raw += row.eligible_raw;
        m.bypass += row.bypass;
        m.cap_lost += row.cap_lost;
        m.reprograms += row.reprograms;
        m.ssd_evictions += row.ssd_evictions;
      };
      if (now >= 0)
        add(total);
      if (now >= split) {
        add(eval);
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
      }
      if (debug) {
        debug << "{\"row\":" << request_index << ",\"now\":" << now
              << ",\"metrics\":" << metrics_json(row)
              << ",\"writes_total\":" << wallet.written_blocks
              << ",\"hbm\":" << hbm_cache.json()
              << ",\"ssd\":" << ssd_cache.json() << ",\"offers\":[";
        for (size_t j = 0; j < rowoffers.size(); j++) {
          if (j)
            debug << ',';
          debug << rowoffers[j];
        }
        debug << "],\"fetched\":[";
        for (size_t j = 0; j < rowfetches.size(); j++) {
          if (j)
            debug << ',';
          debug << rowfetches[j];
        }
        debug << "]}\n";
      }
      block_offset += block_counts[request_index];
    }
    sampled_decisions.close();
    unsigned char decision_bytes[32];
    SHA256_Final(decision_bytes, &decision_hash);
    ostringstream decision_digest;
    for (auto byte : decision_bytes)
      decision_digest << hex << setw(2) << setfill('0') << int(byte);
    ofstream policy(out + ".hbf_policy.json");
    policy << "{\"score_rule\":\"raw_prediction\","
           << "\"score_history\":\"" << window << "\",\"demand_window\":\""
           << (wallet.expanding ? "all" : "20000") << "\""
           << ",\"refresh_offers\":1000,\"half_behind\":true,"
           << "\"history_repricing\":false,\"ssd_overrides\":false,"
           << "\"repeat_gain\":1,\"zero_cost_offers\":" << zero_cost_offers
           << ",\"boosted_positive_cost_offers\":" << boosted_offers
           << ",\"startup_writes\":" << startup_paid
           << ",\"cutoff_writes\":" << threshold_paid
           << ",\"declined\":" << declined << ",\"decision_sha256\":\""
           << decision_digest.str() << "\"}\n";
    policy.close();
    require_condition(bool(policy), "policy receipt");
    if (!snapped) {
      Wpre = wallet.written_blocks;
      warmE = eviction_count;
      warmh = hbm_cache.hash();
      warms = ssd_cache.hash();
    }
    require_condition(wallet.written_blocks <= write_budget &&
                          eval.writes == wallet.written_blocks - Wpre,
                      "final wallet identity");
    rows.close();
    require_condition(bool(rows), "row output flush");
    if (evout) {
      evout.close();
      require_condition(bool(evout), "eviction flush");
    }
    if (eventsout) {
      eventsout.close();
      require_condition(bool(eventsout), "events flush");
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
         << write_budget << ",\"writes\":" << wallet.written_blocks
         << ",\"W_pre\":" << Wpre
         << ",\"W_test\":" << wallet.written_blocks - Wpre
         << ",\"processed_evictions\":" << eviction_count
         << ",\"warm_evictions\":" << warmE
         << ",\"controller_observations\":" << wallet.observations
         << ",\"repricing_snapshots\":0" << ",\"peak_hbm\":" << hbm_cache.peak
         << ",\"peak_ssd\":" << ssd_cache.peak << ",\"warm_hbm_sha256\":\""
         << warmh << "\",\"warm_ssd_sha256\":\"" << warms
         << "\",\"final_hbm_sha256\":\"" << hbm_cache.hash()
         << "\",\"final_ssd_sha256\":\"" << ssd_cache.hash()
         << "\",\"eviction_records_sha256\":\"" << evhash.finish()
         << "\",\"hbm_signed_event_sha256\":\"" << eventhash.finish()
         << "\",\"total\":" << metrics_json(total)
         << ",\"evaluation\":" << metrics_json(eval) << "}" << endl;
    return 0;
  } catch (const exception &e) {
    cerr << "ssd_prefix_replay: " << e.what() << '\n';
    return 2;
  }
}
