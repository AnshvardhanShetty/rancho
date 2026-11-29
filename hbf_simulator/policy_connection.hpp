// Ask an isolated policy for a decision over two inherited pipes.
#pragma once
#include "alphaevolve/policy_api.hpp"
#include <cerrno>
#include <cstdlib>
#include <unistd.h>

class PolicyConnection {
  int output_fd = -1, input_fd = -1;

public:
  PolicyConnection() {
    if (auto output = std::getenv("RANCHO_POLICY_OUTPUT_FD")) {
      output_fd = std::stoi(output);
      auto input = std::getenv("RANCHO_POLICY_INPUT_FD");
      require_condition(input != nullptr, "missing policy input pipe");
      input_fd = std::stoi(input);
    }
  }

  bool connected() const { return output_fd >= 0; }

  PolicyResult decide(const OfferInput &offer) const {
    const char *out = reinterpret_cast<const char *>(&offer);
    for (size_t sent = 0; sent < sizeof(offer);) {
      const auto count = write(output_fd, out + sent, sizeof(offer) - sent);
      if (count < 0 && errno == EINTR)
        continue;
      require_condition(count > 0, "policy worker write failed");
      sent += size_t(count);
    }

    PolicyResult result{};
    char *in = reinterpret_cast<char *>(&result);
    for (size_t received = 0; received < sizeof(result);) {
      const auto count = read(input_fd, in + received, sizeof(result) - received);
      if (count < 0 && errno == EINTR)
        continue;
      require_condition(count > 0, "policy worker stopped");
      received += size_t(count);
    }
    require_condition((offer.write_cost > 0 ? std::isfinite(result.score) : !std::isnan(result.score)) &&
                          !std::isnan(result.cutoff) &&
                          std::isfinite(result.tie_probability) && result.tie_probability >= 0 &&
                          result.tie_probability <= 1 && result.cutoff_ready <= 1 &&
                          result.wants_write <= 1,
                      "invalid policy output");
    return result;
  }
};
