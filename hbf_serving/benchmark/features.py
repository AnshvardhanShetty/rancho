"""Build the four predictor inputs from earlier turns in a synthetic session."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestInfo:
    # Original request position; all aligned arrays use this same row number.
    row: int
    # Arrival time in microseconds; 1,000,000 microseconds make one second.
    time_us: int
    # User identity encoded as an integer category, not a numerical rank.
    user: int
    # Number of earlier requests in this session; the first request has position zero.
    position: int
    # Seconds since the first request in this session.
    age_seconds: float
    # Seconds since this session's previous request; minus one marks no previous request.
    gap_seconds: float

    # Return the four request features under the names expected by the predictor.
    def shared(self):
        return dict(
            user=self.user,
            causal_request_position=self.position,
            session_age_seconds=self.age_seconds,
            previous_session_gap_seconds=self.gap_seconds,
        )


class RequestHistory:
    # Start empty session histories and counters that enforce arrival order.
    def __init__(self):
        self.sessions = {}
        self.next_row = 0
        self.last_time_us = -(1 << 63)

    # Build features from prior session times, then record this arrival for the next request.
    def arrival(self, row, time_us, session, user):
        if (
            type(row) is not int
            or row != self.next_row
            or type(time_us) is not int
            or time_us < self.last_time_us
            or type(session) is not int
            or session < 0
            or type(user) is not int
            or user < 0
        ):
            raise ValueError("Original request order/IDs/clock required")
        # Read only the earlier session state before constructing this request's features.
        old = self.sessions.get(session)
        position, age, gap = (
            (0, 0.0, -1.0)
            if old is None
            else (old[0], (time_us - old[1]) / 1e6, (time_us - old[2]) / 1e6)
        )
        first = time_us if old is None else old[1]
        # Advance the stored turn count and last-arrival time for the next request.
        self.sessions[session] = (position + 1, first, time_us)
        self.next_row += 1
        self.last_time_us = time_us
        return RequestInfo(row, time_us, user, position, age, gap)
