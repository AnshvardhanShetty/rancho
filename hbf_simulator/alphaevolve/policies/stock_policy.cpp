// Use the same score and controller as the simulator's built-in rule.
PolicyResult decide_offer(const OfferInput &offer) {
    static WriteController controller(offer.budget, offer.start_us, offer.end_us);
    controller.blocks_written = offer.spent;
    const double score = score_reuse_offer(
        offer.prediction, offer.distinct_blocks, offer.earlier_reuse, offer.write_cost
    );
    const auto cutoff = controller.select_admission_cutoff(offer.write_cost, offer.now_us);
    const bool wants_write = !cutoff.is_ready || score > cutoff.score_cutoff ||
        (score == cutoff.score_cutoff && offer.tie_coin < cutoff.tie_probability);
    controller.record_priced_offer(score, offer.write_cost, offer.now_us);
    return {score, cutoff.score_cutoff, cutoff.tie_probability, cutoff.is_ready, wants_write};
}
