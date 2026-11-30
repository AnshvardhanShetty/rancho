// Start the search with a rule that declines every paid flash write.
PolicyResult decide_offer(const OfferInput &) {
    return {0.0, 0.0, 0.0, 1, 0};
}
