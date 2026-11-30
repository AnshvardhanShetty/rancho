// EVOLVE-BLOCK-START
// Use recent offers to estimate demand and pace writes against the budget.
constexpr double reuse_weight = 0.6;          // TUNE 0.0 2.0
constexpr double reuse_multiplier = 0.25;     // TUNE 0.0 1.0
constexpr double budget_safety_margin = 0.95; // TUNE 0.7 1.1
constexpr double pacing_weight = 0.5;         // TUNE 0.0 1.5
constexpr int64_t refresh_interval = 100;     // TUNE 25 400

struct OfferRecord {
  double score = 0.0;
  int64_t write_cost = 0;
  int64_t arrival_us = 0;
};

struct FlashAdmissionController {
  int64_t last_start_us = -1;
  int64_t last_end_us = -1;
  int64_t last_budget = -1;
  int64_t last_now_us = -1;
  int64_t last_spent = -1;

  int64_t history_capacity = 4096;
  std::vector<OfferRecord> history;
  int64_t next_history_slot = 0;
  int64_t history_count = 0;
  int64_t offers_seen = 0;
  int64_t total_offered_write_cost = 0;

  double score_cutoff = 0.0;
  double tie_probability = 1.0;
  bool cutoff_ready = false;

  void reset(const OfferInput &offer) {
    last_start_us = offer.start_us;
    last_end_us = offer.end_us;
    last_budget = offer.budget;
    last_now_us = offer.now_us;
    last_spent = offer.spent;

    int64_t requested_capacity = offer.history_offers > 0 ? offer.history_offers : 4096;
    history_capacity = std::clamp(requested_capacity, int64_t(256), int64_t(8192));
    history.assign(static_cast<size_t>(history_capacity), OfferRecord{});
    next_history_slot = 0;
    history_count = 0;
    offers_seen = 0;
    total_offered_write_cost = 0;

    score_cutoff = 0.0;
    tie_probability = 1.0;
    cutoff_ready = false;
  }

  // Keep both a fixed-size recent history and the total offered write cost.
  void record_offer(double score, int64_t write_cost, int64_t arrival_us,
                    const OfferInput &offer) {
    history[static_cast<size_t>(next_history_slot)] = {score, write_cost, arrival_us};
    next_history_slot = (next_history_slot + 1) % history_capacity;
    if (history_count < history_capacity) {
      history_count++;
    }
    offers_seen++;
    if (write_cost > 0) {
      total_offered_write_cost += write_cost;
    }

    int64_t warmup_threshold =
        std::min(int64_t(25), std::max(int64_t(5), offer.refresh_offers / 4));
    if (offers_seen >= warmup_threshold &&
        (offers_seen % refresh_interval == 0 || !cutoff_ready)) {
      recalculate_cutoff(offer);
    }
  }

  void recalculate_cutoff(const OfferInput &offer) {
    if (history_count == 0)
      return;

    // Use only offers with a finite score and a positive write cost.
    std::vector<std::pair<double, int64_t>> ranked_offers;
    ranked_offers.reserve(static_cast<size_t>(history_count));
    int64_t window_write_cost = 0;
    int64_t earliest_offer_us = offer.now_us;
    int64_t latest_offer_us = offer.now_us;

    for (int64_t offer_index = 0; offer_index < history_count; ++offer_index) {
      const auto &record = history[static_cast<size_t>(offer_index)];
      if (record.write_cost > 0 && std::isfinite(record.score)) {
        ranked_offers.emplace_back(record.score, record.write_cost);
        window_write_cost += record.write_cost;
        earliest_offer_us = std::min(earliest_offer_us, record.arrival_us);
        latest_offer_us = std::max(latest_offer_us, record.arrival_us);
      }
    }

    if (ranked_offers.size() < 5)
      return;

    int64_t window_duration_us = latest_offer_us - earliest_offer_us;
    int64_t run_duration_us = std::max(int64_t(1), offer.end_us - offer.start_us);
    int64_t elapsed_us = std::max(int64_t(1), offer.now_us - offer.start_us);
    int64_t remaining_us = std::max(int64_t(1), offer.end_us - offer.now_us);
    int64_t remaining_budget = std::max(int64_t(0), offer.budget - offer.spent);

    double offered_write_rate = 0.0;
    if (window_duration_us >= 1000) {
      offered_write_rate = double(window_write_cost) / double(window_duration_us);
    } else {
      int64_t fallback_duration_us = std::max(elapsed_us, int64_t(1000));
      int64_t fallback_write_cost =
          std::max(window_write_cost, total_offered_write_cost);
      offered_write_rate = double(fallback_write_cost) / double(fallback_duration_us);
    }

    // Compare what we can afford per microsecond with the offered write rate.
    double target_write_rate = double(remaining_budget) / double(remaining_us);

    // Raise the target when time is passing faster than we spend the budget.
    double budget_fraction_spent =
        double(offer.spent) / double(std::max(int64_t(1), offer.budget));
    double time_fraction_elapsed = double(elapsed_us) / double(run_duration_us);
    double spending_gap = time_fraction_elapsed - budget_fraction_spent;
    double pacing_factor = 1.0 + pacing_weight * spending_gap;
    pacing_factor = std::clamp(pacing_factor, 0.2, 2.0);

    target_write_rate *= (pacing_factor * budget_safety_margin);

    double affordable_fraction = target_write_rate / std::max(offered_write_rate, 1e-9);
    affordable_fraction = std::clamp(affordable_fraction, 0.0, 1.0);

    if (affordable_fraction <= 0.0) {
      score_cutoff = 1e9;
      tie_probability = 0.0;
    } else if (affordable_fraction >= 1.0) {
      score_cutoff = 0.0;
      tie_probability = 1.0;
    } else {
      std::sort(ranked_offers.begin(), ranked_offers.end(),
                [](const std::pair<double, int64_t> &a,
                   const std::pair<double, int64_t> &b) { return a.first > b.first; });

      // Rank offers and count their write costs to find the score boundary.
      double target_history_write_cost =
          affordable_fraction * double(window_write_cost);
      double write_cost_above_cutoff = 0.0;
      score_cutoff = ranked_offers.back().first;
      tie_probability = 1.0;

      for (size_t offer_index = 0; offer_index < ranked_offers.size();) {
        size_t next_offer_index = offer_index;
        double cost_at_score = 0.0;
        while (next_offer_index < ranked_offers.size() &&
               ranked_offers[next_offer_index].first ==
                   ranked_offers[offer_index].first) {
          cost_at_score += double(ranked_offers[next_offer_index].second);
          next_offer_index++;
        }
        if (write_cost_above_cutoff + cost_at_score >= target_history_write_cost) {
          score_cutoff = ranked_offers[offer_index].first;
          tie_probability =
              cost_at_score > 0.0
                  ? (target_history_write_cost - write_cost_above_cutoff) /
                        cost_at_score
                  : 0.0;
          tie_probability = std::clamp(tie_probability, 0.0, 1.0);
          break;
        }
        write_cost_above_cutoff += cost_at_score;
        offer_index = next_offer_index;
      }
    }

    cutoff_ready = true;
  }
};

static FlashAdmissionController controller;

PolicyResult decide_offer(const OfferInput &offer) {
  if (controller.last_start_us != offer.start_us ||
      controller.last_end_us != offer.end_us ||
      controller.last_budget != offer.budget || offer.now_us < controller.last_now_us ||
      offer.spent < controller.last_spent) {
    controller.reset(offer);
  }
  controller.last_now_us = offer.now_us;
  controller.last_spent = offer.spent;

  // Combine the prediction and past reuse and divide by the cost of the write.
  double score = 0.0;
  if (offer.write_cost <= 0) {
    score = 1e6;
  } else if (offer.distinct_blocks > 0) {
    double predicted_reuse =
        std::isfinite(offer.prediction) ? std::max(0.0, offer.prediction) : 0.0;
    double reuses_per_block = double(std::max(int64_t(0), offer.earlier_reuse)) /
                              double(offer.distinct_blocks);
    double value_per_block = (predicted_reuse + reuse_weight * reuses_per_block) *
                             (1.0 + reuse_multiplier * reuses_per_block);
    score =
        (value_per_block * double(offer.distinct_blocks)) / double(offer.write_cost);
    if (!std::isfinite(score) || score < 0.0) {
      score = 0.0;
    }
  }

  uint64_t wants_write = 0;
  if (offer.write_cost <= 0) {
    wants_write = 1;
  } else if (controller.cutoff_ready &&
             (offer.spent + offer.write_cost <= offer.budget)) {
    if (score > controller.score_cutoff) {
      wants_write = 1;
    } else if (score == controller.score_cutoff) {
      wants_write = (offer.tie_coin < controller.tie_probability) ? 1 : 0;
    }
  }

  // This offer can change the cutoff for later decisions.
  controller.record_offer(score, offer.write_cost, offer.now_us, offer);

  double reported_cutoff = controller.cutoff_ready ? controller.score_cutoff : 0.0;
  double reported_tie_probability =
      controller.cutoff_ready ? controller.tie_probability : 0.0;
  uint64_t reported_cutoff_ready = controller.cutoff_ready ? 1 : 0;

  return {score, reported_cutoff, reported_tie_probability, reported_cutoff_ready,
          wants_write};
}
// EVOLVE-BLOCK-END
