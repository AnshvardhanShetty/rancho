// Set a score cutoff for flash writes using recent offers and the budget left.
//
// 1. Keep up to 20,000 recent offers and try to refresh the cutoff every 1,000.
//    Use offers with a positive write cost and a finite score for the estimate.
// 2. Estimate future demand in blocks.
//    usable offers per second × seconds left × average blocks per usable offer.
// 3. Divide the remaining write budget by that demand to get the share we can afford.
// 4. Sort the recent usable offers by score, highest first. Add up their write
//    costs until they reach that share of the recent total. The score there is
//    the cutoff. For ties, set an acceptance chance from the cost still needed.
//
// Use the same calculation for similar-sized writes when enough are recorded.
// If spending is behind schedule, halve the selected cutoff for that decision.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Offer records and cutoff ties.

// Score cutoff and admission probability for exactly equal scores.
struct AdmissionCutoff {
    double score_cutoff = 0, tie_probability = 0;
    bool is_ready = false;
};

// One observed offer's score, write cost, and arrival time.
struct PricedOffer {
    double score = 0;
    int64_t write_cost_blocks = 0, arrival_time_us = 0;
};

// Predict reuse per block and boost it with past reads of the offered blocks.
inline double score_reuse_offer(double prediction, int64_t blocks, int64_t past_reads,
                                int64_t write_cost) {
    if (write_cost <= 0 || blocks <= 0) {
        return INFINITY;
    }
    return prediction * (1.0 + double(past_reads) / double(blocks));
}

// Track spending and the last 20,000 offers; update cutoffs every 1,000 offers.
struct WriteController {
    static constexpr int64_t history_capacity = 20000;
    static constexpr int64_t refresh_every_offers = 1000;

    int64_t write_budget_blocks, evaluation_start_us, evaluation_end_us;

    int64_t blocks_written = 0, history_count = 0, next_history_slot = 0, offers_seen = 0;
    bool use_cost_bands;
    AdmissionCutoff global_cutoff{-INFINITY, 1, false};
    std::array<AdmissionCutoff, 64> cutoffs_by_cost_band{};
    std::vector<PricedOffer> recent_offers;

    // Start with the full budget and no learned cutoff.
    WriteController(int64_t write_allowance_blocks, int64_t start_us, int64_t end_us, bool use_bands = true)
        : write_budget_blocks(write_allowance_blocks),
          evaluation_start_us(start_us),
          evaluation_end_us(end_us),
          use_cost_bands(use_bands),
          recent_offers(history_capacity) {
    }

    // Record offers and estimate how much more we can write.

    // Save the offer after its decision and before charging any write.
    void record_priced_offer(double score, int64_t write_cost_blocks, int64_t arrival_us) {
        recent_offers[next_history_slot] = {score, write_cost_blocks, arrival_us};
        next_history_slot = (next_history_slot + 1) % history_capacity;
        if (history_count < history_capacity) {
            history_count++;
        }
        offers_seen++;
        if (offers_seen % refresh_every_offers == 0) {
            recalculate_admission_cutoffs(arrival_us);
        }
    }

    // Project recent write demand to the end of the run and compare it with the budget.
    void recalculate_admission_cutoffs(int64_t arrival_us) {
        // Collect positive-cost, finite-score offers and the history time span.
        std::vector<PricedOffer> priced_offers;
        priced_offers.reserve(history_count);
        double total_write_cost = 0;
        int64_t earliest_time = recent_offers[0].arrival_time_us;
        int64_t latest_time = earliest_time;

        for (int64_t history_slot = 0; history_slot < history_count; history_slot++) {
            const PricedOffer &offer = recent_offers[history_slot];
            earliest_time = std::min(earliest_time, offer.arrival_time_us);
            latest_time = std::max(latest_time, offer.arrival_time_us);
            if (offer.write_cost_blocks > 0 && std::isfinite(offer.score)) {
                priced_offers.push_back({offer.score, offer.write_cost_blocks});
                total_write_cost += offer.write_cost_blocks;
            }
        }

        // Keep the existing cutoffs until there are 100 usable offers.
        if (priced_offers.size() < 100) {
            return;
        }

        // Measure the recent offer rate and average write cost.
        double elapsed_seconds = std::max(double(latest_time - earliest_time) / 1e6, 1.0);
        double offers_per_second = double(priced_offers.size()) / elapsed_seconds;
        double average_write_cost = total_write_cost / priced_offers.size();

        // Calculate the time and write allowance remaining.
        double remaining_seconds =
            std::max((double(evaluation_end_us) - double(arrival_us)) / 1e6, 1.0);
        double remaining_blocks =
            std::max(double(write_budget_blocks - blocks_written), 0.0);

        // If future offers cost 100 blocks and 30 remain, aim to pay for 30%.
        double estimated_write_demand =
            offers_per_second * remaining_seconds * average_write_cost;
        double budget_share = remaining_blocks / std::max(estimated_write_demand, 1e-9);
        double affordable_fraction = std::max(0.0, std::min(1.0, budget_share));

        // Recalculate stored cutoffs for subsequent decisions.
        if (use_cost_bands) update_cost_band_cutoffs(priced_offers, affordable_fraction);
        global_cutoff =
            find_score_cutoff(priced_offers, affordable_fraction, total_write_cost);
    }

    // Find and apply the score cutoff.

    // Walk down the ranked offers until their write costs fill the target.
    static AdmissionCutoff find_score_cutoff(
        std::vector<PricedOffer> &offers,
        double affordable_fraction,
        double total_write_cost
    ) {
        if (affordable_fraction <= 0) {
            return {INFINITY, 0, true};
        }
        if (affordable_fraction >= 1) {
            return {-INFINITY, 1, true};
        }

        std::sort(
            offers.begin(),
            offers.end(),
            [](const PricedOffer &left, const PricedOffer &right) {
                return left.score > right.score;
            }
        );
        const double target_write_cost = affordable_fraction * total_write_cost;
        double higher_score_cost = 0;
        for (size_t group_start = 0; group_start < offers.size();) {
            const double score = offers[group_start].score;
            size_t next_group = group_start;
            double equal_score_cost = 0;
            while (next_group < offers.size() && offers[next_group].score == score) {
                equal_score_cost += offers[next_group].write_cost_blocks;
                ++next_group;
            }
            if (higher_score_cost + equal_score_cost >= target_write_cost) {
                const double remaining_cost = target_write_cost - higher_score_cost;
                const double tie_probability =
                    std::clamp(remaining_cost / equal_score_cost, 0.0, 1.0);
                return {score, tie_probability, true};
            }
            higher_score_cost += equal_score_cost;
            group_start = next_group;
        }
        return {offers.back().score, 0, true};
    }

    // Use the cost-group cutoff when available, otherwise the global cutoff.
    // Halve it when the fraction spent is below the fraction of evaluation time
    // elapsed.
    AdmissionCutoff
    select_admission_cutoff(int64_t write_cost_blocks, int64_t arrival_us) const {
        AdmissionCutoff cutoff = global_cutoff;
        if (use_cost_bands && write_cost_blocks > 0 && global_cutoff.is_ready) {
            const auto &band_cutoff =
                cutoffs_by_cost_band[write_cost_band(write_cost_blocks)];
            if (band_cutoff.is_ready) {
                cutoff = band_cutoff;
            }
        }
        if (write_cost_blocks > 0 && cutoff.is_ready &&
            (__int128)blocks_written * (evaluation_end_us - evaluation_start_us) <
                (__int128)write_budget_blocks * (arrival_us - evaluation_start_us)) {
            cutoff.score_cutoff *= 0.5;
        }
        return cutoff;
    }

    static int write_cost_band(int64_t write_cost_blocks);
    void update_cost_band_cutoffs(
        const std::vector<PricedOffer> &priced_offers,
        double affordable_fraction
    );
};

// Cost-group cutoffs: use a separate cutoff for each sufficiently populated
// price range.
inline int WriteController::write_cost_band(int64_t write_cost_blocks) {
    return write_cost_blocks > 0
               ? 63 - __builtin_clzll(static_cast<unsigned long long>(write_cost_blocks))
               : 0;
}

inline void WriteController::update_cost_band_cutoffs(
    const std::vector<PricedOffer> &priced_offers,
    double affordable_fraction
) {
    cutoffs_by_cost_band = {};
    std::array<std::vector<PricedOffer>, 64> offers_by_cost_band;
    for (const auto &offer : priced_offers) {
        offers_by_cost_band[write_cost_band(offer.write_cost_blocks)].push_back(offer);
    }
    for (int cost_band_index = 0; cost_band_index < 64; ++cost_band_index) {
        auto &band_offers = offers_by_cost_band[cost_band_index];
        if (band_offers.size() < 100) {
            continue;
        }
        int64_t band_write_cost = 0;
        for (const auto &offer : band_offers) {
            band_write_cost += offer.write_cost_blocks;
        }
        cutoffs_by_cost_band[cost_band_index] =
            find_score_cutoff(band_offers, affordable_fraction, band_write_cost);
    }
}
