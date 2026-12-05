#pragma once
// Storage used by the SSD replay: mapped input files, cache slots, score
// history, and counters.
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
// One block leaving GPU memory: row, block, last_request-touch row,
// request-touch count, prior eviction count (excluding this eviction), and
// residency-start row.
struct EvictionRecord {
  int32_t row, block, last_request, touch_count, prior_evictions,
      entered_hbm_at;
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

// Command-line settings and paths to the prepared request files.
struct ReplaySettings {
  string prefix, out, mode, window;
  map<string, string> options;
  int block_id_count, hbm_capacity;
  int64_t ssd_capacity, write_budget, start_us, end_us, stop_us;
  uint64_t seed;
};

static ReplaySettings read_settings(int argc, char **argv) {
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
  ReplaySettings settings{};
  auto &options = settings.options;
  for (int j = 1; j < argc; j++) {
    string k = argv[j];
    require_condition(allowed.count(k) && j + 1 < argc && !options.count(k),
                      "option " + k);
    options[k] = argv[++j];
  }
  auto required = [&](string k) {
    require_condition(options.count(k), "missing " + k);
    return options[k];
  };
  auto optional = [&](string k, string d) {
    return options.count(k) ? options[k] : d;
  };
  settings.prefix = required("--prefix");
  settings.out = required("--out-prefix");
  settings.mode = optional("--mode", "quantile");
  settings.window = required("--score-history");
  settings.block_id_count = stoi(required("--nb"));
  settings.hbm_capacity = stoi(required("--hbm"));
  settings.ssd_capacity = stoll(required("--ssd"));
  settings.write_budget = stoll(required("--budget"));
  settings.start_us = stoll(required("--eval-start-us"));
  settings.end_us = stoll(optional("--end-us", "604800000000"));
  settings.stop_us = stoll(optional("--stop-us", to_string(settings.end_us)));
  settings.seed = stoull(optional("--seed", "17"));
  required("--tokens");

  require_condition(settings.block_id_count > 0 && settings.hbm_capacity > 0 &&
                        settings.ssd_capacity > 0 && settings.write_budget >= 0,
                    "Invalid cache capacity or budget");
  require_condition(
      settings.start_us >= 0 && settings.end_us > settings.start_us &&
          settings.stop_us <= settings.end_us && settings.stop_us >= 0,
      "Invalid evaluation period");
  require_condition(settings.mode == "quantile" || settings.mode == "all" ||
                        settings.mode == "coin" || settings.mode == "bits",
                    "Unknown replay mode");
  require_condition(settings.window == "rolling" ||
                        settings.window == "expanding",
                    "Unknown score history");
  return settings;
}
