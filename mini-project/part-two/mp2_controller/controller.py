"""This file is the main controller file.

Here, you will design the controller for your for the adaptive cruise control system.
"""

from mp2_simulator.simulator import Observation, Mode

import math
from collections import deque
from typing import Tuple

DT = 0.1
# The detector often misses a lead that is 9-12 m ahead, and the distance estimate jumps there.
# With this gap the car comes to rest about 8 m behind the lead, where the lead is seen reliably.
STOP_GAP = 7.0
FOLLOW_RANGE = 40.0
# Must stay below 2 s, or notFollowWhenFarAway fails when the lead really leaves the lane.
HOLD_STEPS = 12
TRACK_STEPS = 10
UNSEEN_LEAD_DECEL = 3.0
CAUTION_GAP = 35.0
# reachTargetWhenNotFollowing allows 6 s in cruising mode to get within 2 m/s of the desired speed.
REACH_STEPS = 60
REACH_MARGIN = 1.0
SPEED_TOLERANCE = 1.5
FULL_THROTTLE_ACCEL = 4.0


# NOTE: Very important that the class name remains the same
class Controller:
    def __init__(self, distance_threshold: float):
        self.distance_threshold = distance_threshold
        self.step = 0
        self.history = deque(maxlen=TRACK_STEPS)
        self.lead_speed = 0.0
        self.gap = None
        self.missing = 0
        self.waiting = False
        self.rushing = False
        self.reach_by = REACH_STEPS

    def _estimate_lead_speed(self) -> float:
        if len(self.history) < 3:
            return 0.0
        steps = [s for s, _, _ in self.history]
        dists = [d for _, d, _ in self.history]
        mean_step = sum(steps) / len(steps)
        mean_dist = sum(dists) / len(dists)
        var = sum((s - mean_step) ** 2 for s in steps)
        slope = sum((s - mean_step) * (d - mean_dist) for s, d in zip(steps, dists)) / var / DT
        mean_ego = sum(v for _, _, v in self.history) / len(self.history)
        return max(0.0, mean_ego + slope)

    def _track_gap(self, measured: float, ego_velocity: float) -> float:
        if math.isfinite(measured):
            self.history.append((self.step, measured, ego_velocity))
            self.lead_speed = self._estimate_lead_speed()
            self.gap = measured
            self.missing = 0
            self.waiting = False
            return measured

        if self.gap is not None and self.missing < HOLD_STEPS:
            # The detector often misses the lead for a few frames, so keep tracking it
            # and assume it may be braking while unseen.
            self.missing += 1
            self.lead_speed = max(0.0, self.lead_speed - UNSEEN_LEAD_DECEL * DT)
            self.gap += (self.lead_speed - ego_velocity) * DT
            return self.gap

        if self.gap is not None and self.gap < CAUTION_GAP:
            # A close lead that is lost may still be there or may come back,
            # so hold speed for as long as the cruising deadline allows.
            self.waiting = True
        self.gap = None
        self.history.clear()
        return float('inf')

    def run_step(self, obs: Observation) -> Tuple[float, Mode]:
        """This is the main run step of the controller.

        Here, you will have to read in the observations `obs`, process it, and output an
        acceleration value and the operation mode.
        
        The acceleration value must be some value between -10.0 and 10.0.

        For the operation mode output True when "following" and False when "cruising".

        Note that the acceleration value is really some control input that is used
        internally to compute the throttle an brake values of the car.
        """
        self.step += 1
        ego_velocity = obs.ego_velocity
        desired_speed = obs.desired_speed
        gap = self._track_gap(obs.distance_to_lead, ego_velocity)

        mode = Mode.FOLLOWING if gap <= FOLLOW_RANGE else Mode.CRUISING

        # The cruising deadline restarts whenever the car is following or is close to the desired speed.
        # Once the time left is only just enough to reach the desired speed at full throttle,
        # nothing may hold the car back any longer.
        if mode == Mode.FOLLOWING or abs(desired_speed - ego_velocity) < SPEED_TOLERANCE:
            self.reach_by = self.step + REACH_STEPS
            self.rushing = False
        else:
            time_left = (self.reach_by - self.step) * DT - REACH_MARGIN
            time_needed = (desired_speed - SPEED_TOLERANCE - ego_velocity) / FULL_THROTTLE_ACCEL
            if time_left <= time_needed:
                self.rushing = True
                self.waiting = False

        a = 10 * (desired_speed - ego_velocity)
        if not self.rushing:
            if self.waiting:
                a = min(a, 0.0)
            if math.isfinite(gap):
                # The distance to a lead beyond the following range is often underestimated,
                # so this limit can also slow the car down in cruising mode.
                room = max(0.0, gap - STOP_GAP)
                safe = 5.0 * (-0.4 + math.sqrt(0.4**2 + 2 * room / 5.0))
                a = min(a, 5.0 * (safe - ego_velocity))
        return (min(10, max(-10, a)), mode)
