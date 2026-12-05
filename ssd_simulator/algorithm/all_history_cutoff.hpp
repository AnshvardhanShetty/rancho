// Track the scores and write costs of earlier offers. Every 1,000 offers,
// estimate how much of the remaining demand fits the budget and set the cutoff.
// The current SSD experiment uses the full history.
#pragma once

struct HbfCutoff {
  double score = -INFINITY, tie = 1;
  bool ready = false;
};

struct HbfObservation {
  double score;
  int64_t cost, time, id;
};

struct HbfUnitController {
  static constexpr size_t history_capacity = 20000;
  int64_t budget, start, end, written_blocks = 0, observations = 0;
  // Expanding mode uses every earlier offer for both demand and score ranking.
  bool expanding = false;
  int64_t first_offer_time = 0;
  size_t positive_count = 0, rank_count = 0;
  HbfCutoff global;
  deque<HbfObservation> history;
  ScoreHistory order;

  HbfUnitController(int64_t b, int64_t lo, int64_t hi)
      : budget(b), start(lo), end(hi) {}

  // Estimate affordable demand from the same time span and costs as HBF.
  void recompute(int64_t now) {
    const size_t demand_count = expanding ? rank_count : positive_count;
    if (demand_count < 100)
      return;
    double seconds =
        max(double(history.back().time -
                   (expanding ? first_offer_time : history.front().time)) /
                1e6,
            1.0);
    double rate = double(demand_count) / seconds;
    double remaining_seconds = max((double(end) - double(now)) / 1e6, 1.0);
    double remaining_blocks = max(double(budget - written_blocks), 0.0);
    double fraction = max(
        0.0, min(1.0, remaining_blocks / max(rate * remaining_seconds, 1e-9)));
    global.ready = true;
    if (fraction <= 0) {
      global.score = INFINITY;
      global.tie = 0;
      return;
    }
    if (fraction >= 1) {
      global.score = -INFINITY;
      global.tie = 1;
      return;
    }
    double desired = fraction * double(rank_count);
    size_t k = min(rank_count - 1, size_t(floor(double(rank_count) - desired)));
    // Correct floating-point cancellation at an exact score-group boundary.
    // The final inequalities are the same as HBF's descending cumulative-cost
    // walk.
    for (;;) {
      double score = order.find_by_order(k)->first;
      size_t lo = order.order_of_key({score, LLONG_MIN});
      size_t hi = order.order_of_key({score, LLONG_MAX});
      double above = double(rank_count - hi), equal = double(hi - lo);
      if (desired <= above) {
        require_condition(hi < rank_count, "upper boundary");
        k = hi;
        continue;
      }
      if (desired > above + equal) {
        require_condition(lo > 0, "lower boundary");
        k = lo - 1;
        continue;
      }
      global.score = score;
      global.tie = clamp((desired - above) / equal, 0.0, 1.0);
      return;
    }
  }

  // Use the global cutoff and HBF's original half-cutoff rule when behind
  // schedule.
  HbfCutoff cutoff_for(int64_t now, int64_t cost = 1) const {
    HbfCutoff result = global;
    if (cost > 0 && result.ready &&
        __int128(written_blocks) * (end - start) <
            __int128(budget) * (now - start))
      result.score *= 0.5;
    return result;
  }

  // Record after deciding and before charging, including free SSD retentions.
  void observe(double score, int64_t cost, int64_t id, int64_t now) {
    require_condition(cost == 0 || cost == 1, "unit-cost specialization");
    require_condition(cost == 0 || (isfinite(score) && score >= 0),
                      "invalid positive-cost score");
    require_condition(history.empty() || history.back().time <= now,
                      "offer chronology");
    if (observations == 0)
      first_offer_time = now;
    history.push_back({score, cost, now, id});
    if (cost > 0) {
      order.insert({score, id});
      ++positive_count;
      ++rank_count;
    }
    if (history.size() > history_capacity) {
      const auto old = history.front();
      history.pop_front();
      if (old.cost > 0) {
        --positive_count;
        if (!expanding) {
          order.erase({old.score, old.id});
          --rank_count;
        }
      }
    }
    ++observations;
    if (observations % 1000 == 0)
      recompute(now);
  }
};
