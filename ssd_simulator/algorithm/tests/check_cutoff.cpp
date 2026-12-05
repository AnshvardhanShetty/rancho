// Compare online cutoffs with a fresh sort of past paid offers, including
// wraparound and ties.
#define main simulation_main
#include "../all_history_replay.cpp"
#undef main
int main() {
  constexpr int events = 68000;
  for (bool expanding : {false, true}) {
    for (int budget : {0, 3000, 18000, 90000}) {
      HbfUnitController w(budget, 0, events * 1000000LL);
      w.expanding = w.order.combine_equal = expanding;
      vector<double> observed;
      for (int i = 0; i < events; ++i) {
        int cost = (i % 9 != 0 && i % 35000 > 160);
        double score =
            cost ? ((i / 17000 + 1) * int(mix_hash(i) % 97)) : INFINITY;
        observed.push_back(score);
        int64_t time = i * 1000000LL;
        w.observe(score, cost, i, time);
        if ((i + 1) % 1000 == 0) {
          int start = expanding ? 0 : max(0, i + 1 - 20000);
          vector<double> recent, ranked;
          for (int j = (expanding ? 0 : start); j <= i; ++j) {
            if (!isfinite(observed[j]))
              continue;
            ranked.push_back(observed[j]);
            if (j >= start)
              recent.push_back(observed[j]);
          }
          if (recent.size() >= 100) {
            double fraction =
                clamp((budget - w.written_blocks) /
                          max(double(recent.size()) / max(i - start, 1) *
                                  (events - i),
                              1e-9),
                      0.0, 1.0);
            double goal = ranked.size() * fraction;
            sort(ranked.begin(), ranked.end(), greater<double>());
            double ref = fraction <= 0   ? INFINITY
                         : fraction >= 1 ? -INFINITY
                                         : ranked.at(size_t(ceil(goal)) - 1);
            double tie = fraction <= 0 ? 0 : 1;
            if (isfinite(ref)) {
              auto lo = lower_bound(ranked.begin(), ranked.end(), ref,
                                    greater<double>());
              auto hi = upper_bound(ranked.begin(), ranked.end(), ref,
                                    greater<double>());
              tie = (goal - (lo - ranked.begin())) / (hi - lo);
            }
            require_condition(
                w.rank_count == ranked.size() &&
                    (expanding || w.positive_count == recent.size()) &&
                    w.global.score == ref && abs(w.global.tie - tie) < 1e-10,
                "rank / tie mismatch");
          }
        }
        if (cost && i % 7 == 0 && w.written_blocks < budget)
          ++w.written_blocks;
      }
    }
  }
  cout << "PASS both ranking windows, four budgets, variable offer mix, ties "
          "and history rollover\n";
}
