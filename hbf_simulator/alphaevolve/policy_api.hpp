// These values describe the current offer and the budget before this write.
#pragma once
#include <cstdint>

struct OfferInput {
  int64_t distinct_blocks, write_cost, earlier_reuse;
  int64_t now_us, start_us, end_us, budget, spent, refresh_offers, history_offers;
  double prediction, tie_coin;
};

struct PolicyResult {
  double score, cutoff, tie_probability;
  uint64_t cutoff_ready, wants_write;
};

static_assert(sizeof(OfferInput) == 96 && sizeof(PolicyResult) == 40);
