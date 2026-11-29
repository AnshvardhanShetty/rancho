// Expose two small buffers to the local WebAssembly worker.
#include "policy_api.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "candidate.hpp"

static OfferInput current_offer;
static PolicyResult answer;

extern "C" OfferInput *offer_buffer() { return &current_offer; }
extern "C" PolicyResult *answer_buffer() { return &answer; }
extern "C" void decide() { answer = decide_offer(current_offer); }
