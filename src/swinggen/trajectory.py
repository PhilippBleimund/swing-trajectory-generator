import numpy as np
from .swinggen import *

from abc import ABC, abstractmethod

class Motion(ABC):
    def __init__(self, points) -> None:
        pass

    @abstractmethod
    def __call__(self, t):
        pass

class PushMotion(Motion):
    def __init__(self, points) -> None:
            points = np.asarray(points)
    
            dt_move = 1.0
            v_move = (points[0] - points[2]) / dt_move
    
            pos_move = [
                [
                    {"t": 0.0, "pos": points[2][0], "vel": v_move[0]},
                    {"t": 0.0, "pos": points[2][1], "vel": v_move[1]},
                    {"t": 0.0, "pos": points[2][2], "vel": v_move[2]},
                ],
                [
                    {"t": 1.0, "pos": points[0][0], "vel": v_move[0]},
                    {"t": 1.0, "pos": points[0][1], "vel": v_move[1]},
                    {"t": 1.0, "pos": points[0][2], "vel": v_move[2]},
                ],
            ]
            self.splines_move = gen_xyz(pos_move, gen_poly_auto)
    
    def __call__(self, t):
        t = t % 1.0
        return [spline(t) for spline in self.splines_move]

class TouchDownMotion(Motion):
    def __init__(self, start_pos, start_vel, end_pos, end_vel, t=0.15, t_start=0.0) -> None:
        self.t_start = t_start
        self.t_end = t_start + t
        self.duration = t
        start_pos = np.asarray(start_pos, dtype=float)
        end_pos = np.asarray(end_pos, dtype=float)
        v_start = np.asarray(start_vel, dtype=float)
        v_end = np.asarray(end_vel, dtype=float)
        self.duration = t

        pos_touch_down = [
            [  # at t = 0: current swing state
                {"t": t_start, "pos": start_pos[0], "vel": v_start[0]},
                {"t": t_start, "pos": start_pos[1], "vel": v_start[1]},
                {"t": t_start, "pos": start_pos[2], "vel": v_start[2]},
            ],
            [  # at t = T: on the ground, moving with the stance
                {"t": t_start + t, "pos": end_pos[0], "vel": v_end[0]},
                {"t": t_start + t, "pos": end_pos[1], "vel": v_end[1]},
                {"t": t_start + t, "pos": end_pos[2], "vel": v_end[2]},
            ],
        ]
        self.splines_touch_down = gen_xyz(pos_touch_down, gen_poly_auto)

    def __call__(self, t):
        t = min(max(t, self.t_start), self.t_end)
        return np.array([spline(t) for spline in self.splines_touch_down])
    
class SwingMotion(Motion):
    def __init__(self, points, velocity, t=1.0, max_overshoot=0.05) -> None:
        points = np.asarray(points)

        v_move = np.asarray(velocity, dtype=float)

        v_mid = 1.5 * (points[2] - points[0]) - 0.5 * v_move
        v_mid[2] = 0.0

        # --- start acceleration: brake against the direction of travel ---
        a_start = np.zeros(3)
        speed_xy = np.linalg.norm(v_move[:2])
        if speed_xy > 1e-9:
            u = v_move[:2] / speed_xy
            # stopping distance s = v^2 / (2a)  ->  a = v^2 / (2 s)
            a_start[:2] = -u * speed_xy**2 / (2.0 * max_overshoot)

        # --- mid acceleration: only shape the lift (z), keep xy neutral ---
        h = points[1][2] - 0.5 * (points[0][2] + points[2][2])   # apex above chord
        a_mid = np.array([0.0, 0.0, -8.0 * h])                   # parabola: z'' = -8h

        # --- end acceleration: zero, so it hands over smoothly to stance ---
        a_end = np.zeros(3)

        pos_swing = [
            [  # at t = 0
                {"t": 0.0, "pos": points[0][0], "vel": v_move[0]},
                {"t": 0.0, "pos": points[0][1], "vel": v_move[1]},
                {"t": 0.0, "pos": points[0][2], "vel": v_move[2]},
            ],
            [  # mid swing at t = 0.25 
                {"t": t/2, "pos": points[1][0], "vel": v_mid[0]},
                {"t": t/2, "pos": points[1][1], "vel": v_mid[1]},
                {"t": t/2, "pos": points[1][2], "vel": v_mid[2]},
            ],
            [  # end of swing at t = 0.5
                {"t": t, "pos": points[2][0], "vel": v_move[0]},
                {"t": t, "pos": points[2][1], "vel": v_move[1]},
                {"t": t, "pos": points[2][2], "vel": v_move[2]},
            ],
        ]
        self.splines_swing = gen_xyz(pos_swing, gen_poly_auto)

    def __call__(self, t):
        t = t % 1.0
        return [spline(t) for spline in self.splines_swing]

class FullMotion(Motion):
    """Periodic (T = 1.0) foot trajectory through three 3D waypoints.

    Args:
        points: Sequence of three (x, y, z) waypoints.

    Usage:
        >>> leg = FullMotion([(0.0, 0.0, 0.0), (0.05, 0.0, 0.03), (0.1, 0.0, 0.0)])
        >>> x, y, z = leg(0.25)   # position at mid swing
    """


    def __init__(self, points) -> None:
        points = np.asarray(points)

        dt_move = 1.0 - 0.5
        v_move = (points[0] - points[2]) / dt_move

        d = points[2] - points[0]
        norm_d = np.linalg.norm(d)
        if norm_d == 0:
            dir_02 = np.zeros(3)
        else:
            dir_02 = d / norm_d
        v_mid = dir_02 * 1.0

        pos_swing = [
            [  # at t = 0
                {"t": 0.0, "pos": points[0][0], "vel": v_move[0]},
                {"t": 0.0, "pos": points[0][1], "vel": v_move[1]},
                {"t": 0.0, "pos": points[0][2], "vel": v_move[2]},
            ],
            [  # mid swing at t = 0.25 
                {"t": 0.25, "pos": points[1][0], "vel": v_mid[0]},
                {"t": 0.25, "pos": points[1][1], "vel": v_mid[1]},
                {"t": 0.25, "pos": points[1][2], "vel": v_mid[2]},
            ],
            [  # end of swing at t = 0.5
                {"t": 0.5, "pos": points[2][0], "vel": v_move[0]},
                {"t": 0.5, "pos": points[2][1], "vel": v_move[1]},
                {"t": 0.5, "pos": points[2][2], "vel": v_move[2]},
            ],
        ]
        self.splines_swing = gen_xyz(pos_swing, gen_poly_auto)

        pos_move = [
            [
                {"t": 0.5, "pos": points[2][0], "vel": v_move[0]},
                {"t": 0.5, "pos": points[2][1], "vel": v_move[1]},
                {"t": 0.5, "pos": points[2][2], "vel": v_move[2]},
            ],
            [
                {"t": 1.0, "pos": points[0][0], "vel": v_move[0]},
                {"t": 1.0, "pos": points[0][1], "vel": v_move[1]},
                {"t": 1.0, "pos": points[0][2], "vel": v_move[2]},
            ],
        ]
        self.splines_move = gen_xyz(pos_move, gen_poly_auto)

    def __call__(self, t):
        t = t % 1.0
        if t <= 0.5:
            return [spline(t) for spline in self.splines_swing]
        else:
            return [spline(t) for spline in self.splines_move]