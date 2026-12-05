// Use the simulator's global cutoff on the GPU worker's real write offers.
// The worker supplies its available write credit and number of free
// destinations.
#define main simulator_main
#include "../../hbf_simulator/rancho.cpp"
#undef main

extern "C" {
WriteController *create(int64_t budget, int64_t start, int64_t end) {
  return new WriteController(budget, start, end, /*use_bands=*/false);
}

int64_t writes(const WriteController *controller) {
  return controller->blocks_written;
}
void release_wallet(WriteController *controller) { delete controller; }

bool decision(WriteController *controller, int64_t row, int64_t now,
              int64_t seed, int64_t distinct, int64_t cost, int64_t past,
              double prediction, int64_t available) {
  SuffixOffer offer;
  offer.distinct_blocks = distinct;
  offer.write_cost = cost;
  offer.earlier_reuses = past;
  const PolicyConnection built_in;
  require_condition(!built_in.connected(),
                    "Serving uses the built-in admission rule");
  const auto result = decide_admission(offer, prediction, row, now, seed,
                                       *controller, built_in);
  controller->record_priced_offer(result.score, cost, now);
  const bool admit = result.admitted && cost <= available;
  if (admit)
    controller->blocks_written += cost;
  return admit;
}
}
