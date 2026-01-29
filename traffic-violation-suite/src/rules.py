"""
Violation detection rules.
Checks truck/bus lane misuse, loading-zone stops, counterflow, illegal U-turns, and overspeed.
Supports polygon-based regions with simple dwell thresholds.
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any


class LaneViolationChecker:
    """Checks for multiple traffic violations based on vehicle position and motion."""

    def __init__(self, config: dict):
        """
        Initialize violation checker.

        Args:
            config: Site configuration dictionary
        """
        self.config = config

        # Region definitions
        self.lane_polygon = None
        self.lane_rect = None
        self.loading_zone_polygon = None
        self.counterflow_roi_polygon = None
        self.uturn_zone_polygon = None

        # Prefer polygon format if available
        if 'truck_bus_lane_polygon' in config and config['truck_bus_lane_polygon']:
            self.lane_polygon = np.array(config['truck_bus_lane_polygon'], dtype=np.int32)
        # Fall back to rectangle format
        elif 'truck_bus_lane_rect' in config:
            lane_rect = config['truck_bus_lane_rect']
            self.lane_rect = (
                lane_rect.get('x', 0),
                lane_rect.get('y', 0),
                lane_rect.get('w', 0),
                lane_rect.get('h', 0)
            )
            x, y, w, h = self.lane_rect
            self.lane_polygon = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)

        # Loading zone polygon
        if 'loading_zone_polygon' in config and config['loading_zone_polygon']:
            self.loading_zone_polygon = np.array(config['loading_zone_polygon'], dtype=np.int32)

        # Counterflow ROI polygon
        if 'counterflow_roi_polygon' in config and config['counterflow_roi_polygon']:
            self.counterflow_roi_polygon = np.array(config['counterflow_roi_polygon'], dtype=np.int32)

        # U-turn zone polygon
        if 'uturn_zone_polygon' in config and config['uturn_zone_polygon']:
            self.uturn_zone_polygon = np.array(config['uturn_zone_polygon'], dtype=np.int32)

        # Violation rules
        violation_config = config.get('violation', {}) or {}
        enabled = violation_config.get(
            'enabled',
            ['TRUCK_BUS_LANE', 'LOADING_ZONE', 'COUNTERFLOW', 'ILLEGAL_UTURN', 'OVERSPEED']
        )
        self.enabled_violations = set(enabled)
        self.dwell_frames = violation_config.get('dwell_frames', 10)
        self.classes_truck_ok = set(violation_config.get('classes_truck_ok', ['truck', 'bus']))

        # Loading-zone stop parameters
        self.loading_dwell_frames = violation_config.get('loading_dwell_frames', 15)
        self.stop_speed_kph = violation_config.get('stop_speed_kph', 2.0)
        self.stop_pixel_threshold = violation_config.get('stop_pixel_threshold', 3.0)

        # Counterflow parameters
        self.counterflow_dwell_frames = violation_config.get('counterflow_dwell_frames', 8)
        self.counterflow_cos_threshold = violation_config.get('counterflow_cos_threshold', -0.5)
        self.counterflow_direction = self._load_direction_vector(config)

        # Illegal U-turn parameters
        self.uturn_dwell_frames = violation_config.get('uturn_dwell_frames', 6)
        self.uturn_min_angle_deg = violation_config.get('uturn_min_angle_deg', 120.0)
        self.uturn_min_displacement = violation_config.get('uturn_min_displacement', 5.0)

        # Overspeed parameters
        self.overspeed_kph = violation_config.get('overspeed_kph', 60.0)
        self.overspeed_dwell_frames = violation_config.get('overspeed_dwell_frames', 5)

        # Track state for video mode
        self.track_state: Dict[int, Dict[str, Any]] = {}

    def point_in_lane(self, px: float, py: float) -> bool:
        """
        Check if a point is inside the lane polygon.

        Args:
            px: Point x coordinate
            py: Point y coordinate

        Returns:
            True if point is inside lane polygon
        """
        if self.lane_polygon is None:
            return False

        result = cv2.pointPolygonTest(self.lane_polygon, (float(px), float(py)), False)
        return result >= 0

    def point_in_polygon(self, polygon: Optional[np.ndarray], px: float, py: float) -> bool:
        """Check if a point is inside a polygon (or False if polygon is None)."""
        if polygon is None:
            return False
        result = cv2.pointPolygonTest(polygon, (float(px), float(py)), False)
        return result >= 0

    # Keep old method name for backward compatibility
    def point_in_rect(self, px: float, py: float) -> bool:
        """Deprecated: Use point_in_lane() instead."""
        return self.point_in_lane(px, py)

    def check_instant_violation(self, centroid: Tuple[float, float],
                                class_name: str) -> bool:
        """
        Check for instant violation (for image mode).

        Args:
            centroid: (cx, cy) vehicle centroid
            class_name: Vehicle class name

        Returns:
            True if violation detected
        """
        cx, cy = centroid

        if 'TRUCK_BUS_LANE' in self.enabled_violations and self.point_in_lane(cx, cy):
            if class_name not in self.classes_truck_ok:
                return True

        return False

    def check_track_violation(self, track_id: int, centroid: Tuple[float, float],
                              class_name: str) -> Tuple[bool, int]:
        """Backward compatible: returns truck/bus lane violation only."""
        events = self.check_track_violations(track_id, centroid, class_name, speed_kph=None)
        for event in events:
            if event['type'] == 'TRUCK_BUS_LANE':
                return True, event['dwell']
        return False, 0

    def check_track_violations(self, track_id: int, centroid: Tuple[float, float],
                               class_name: str, speed_kph: Optional[float]) -> List[Dict[str, Any]]:
        """
        Check for all supported violations with dwell time (for video mode).

        Returns a list of violation dicts:
          { 'type': str, 'dwell': int, 'is_new': bool }
        """
        cx, cy = centroid
        state = self._ensure_track_state(track_id)
        self._update_motion_state(state, centroid)

        events: List[Dict[str, Any]] = []

        # 1) Truck/bus lane misuse
        if 'TRUCK_BUS_LANE' in self.enabled_violations:
            in_lane = self.point_in_lane(cx, cy)
            is_allowed = class_name in self.classes_truck_ok
            events += self._update_violation_state(
                state, 'TRUCK_BUS_LANE', condition=in_lane and not is_allowed,
                dwell_frames=self.dwell_frames
            )

        # 2) Loading-zone stop
        if 'LOADING_ZONE' in self.enabled_violations:
            in_loading = self.point_in_polygon(self.loading_zone_polygon, cx, cy)
            is_stopped = self._is_stopped(state, speed_kph)
            events += self._update_violation_state(
                state, 'LOADING_ZONE', condition=in_loading and is_stopped,
                dwell_frames=self.loading_dwell_frames
            )

        # 3) Counterflow (wrong-way)
        if 'COUNTERFLOW' in self.enabled_violations:
            in_counterflow_roi = self.point_in_polygon(self.counterflow_roi_polygon, cx, cy) if self.counterflow_roi_polygon is not None else True
            is_counterflow = self._is_counterflow(state)
            events += self._update_violation_state(
                state, 'COUNTERFLOW', condition=in_counterflow_roi and is_counterflow,
                dwell_frames=self.counterflow_dwell_frames
            )

        # 4) Illegal U-turn
        if 'ILLEGAL_UTURN' in self.enabled_violations:
            in_uturn = self.point_in_polygon(self.uturn_zone_polygon, cx, cy)
            is_uturn = self._is_uturn(state)
            events += self._update_violation_state(
                state, 'ILLEGAL_UTURN', condition=in_uturn and is_uturn,
                dwell_frames=self.uturn_dwell_frames
            )

        # 5) Overspeed
        if 'OVERSPEED' in self.enabled_violations:
            is_overspeed = speed_kph is not None and speed_kph > self.overspeed_kph
            events += self._update_violation_state(
                state, 'OVERSPEED', condition=is_overspeed,
                dwell_frames=self.overspeed_dwell_frames
            )

        return events

    def reset_track(self, track_id: int):
        """Reset tracking data for a specific track."""
        if track_id in self.track_state:
            del self.track_state[track_id]

    def get_lane_polygon(self) -> Optional[np.ndarray]:
        """Get lane polygon points."""
        return self.lane_polygon

    def get_lane_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """Get lane rectangle coordinates (for backward compatibility)."""
        return self.lane_rect

    def _ensure_track_state(self, track_id: int) -> Dict[str, Any]:
        if track_id not in self.track_state:
            self.track_state[track_id] = {
                'prev_centroid': None,
                'last_centroid': None,
                'last_direction': None,
                'prev_direction': None,
                'dwell': {},
                'active': {}
            }
        return self.track_state[track_id]

    def _update_motion_state(self, state: Dict[str, Any], centroid: Tuple[float, float]):
        prev = state['last_centroid']
        state['prev_centroid'] = prev
        state['last_centroid'] = centroid

        if prev is None:
            state['last_direction'] = None
            return

        dx = centroid[0] - prev[0]
        dy = centroid[1] - prev[1]
        norm = float(np.hypot(dx, dy))
        if norm < 1e-6:
            return
        state['last_direction'] = (dx / norm, dy / norm)

    def _update_violation_state(self, state: Dict[str, Any], vtype: str,
                                condition: bool, dwell_frames: int) -> List[Dict[str, Any]]:
        dwell = state['dwell'].get(vtype, 0)
        active = state['active'].get(vtype, False)

        if condition:
            dwell += 1
            if dwell >= dwell_frames:
                is_new = not active
                active = True
                state['dwell'][vtype] = dwell
                state['active'][vtype] = active
                return [{'type': vtype, 'dwell': dwell, 'is_new': is_new}]
        else:
            dwell = 0
            active = False

        state['dwell'][vtype] = dwell
        state['active'][vtype] = active
        return [{'type': vtype, 'dwell': dwell, 'is_new': False}] if active else []

    def _is_stopped(self, state: Dict[str, Any], speed_kph: Optional[float]) -> bool:
        if speed_kph is not None:
            return speed_kph <= self.stop_speed_kph

        prev = state.get('prev_centroid')
        curr = state.get('last_centroid')
        if prev is None or curr is None:
            return False
        dist = float(np.hypot(curr[0] - prev[0], curr[1] - prev[1]))
        return dist <= self.stop_pixel_threshold

    def _is_counterflow(self, state: Dict[str, Any]) -> bool:
        if self.counterflow_direction is None:
            return False
        direction = state.get('last_direction')
        if direction is None:
            return False
        dot = direction[0] * self.counterflow_direction[0] + direction[1] * self.counterflow_direction[1]
        return dot <= self.counterflow_cos_threshold

    def _is_uturn(self, state: Dict[str, Any]) -> bool:
        prev = state.get('prev_centroid')
        curr = state.get('last_centroid')
        if prev is None or curr is None:
            return False
        dx = curr[0] - prev[0]
        dy = curr[1] - prev[1]
        if float(np.hypot(dx, dy)) < self.uturn_min_displacement:
            return False

        last_dir = state.get('last_direction')
        if last_dir is None:
            return False

        if state.get('prev_direction') is None:
            state['prev_direction'] = last_dir
            return False

        prev_dir = state.get('prev_direction')
        state['prev_direction'] = last_dir

        dot = max(-1.0, min(1.0, prev_dir[0] * last_dir[0] + prev_dir[1] * last_dir[1]))
        angle = float(np.degrees(np.arccos(dot)))
        return angle >= self.uturn_min_angle_deg

    def _load_direction_vector(self, config: dict) -> Optional[Tuple[float, float]]:
        if 'counterflow_direction_vector' in config:
            vec = config['counterflow_direction_vector']
            return self._normalize_vector(vec)
        if 'counterflow_direction_line' in config:
            line = config['counterflow_direction_line']
            if len(line) >= 2:
                dx = line[1][0] - line[0][0]
                dy = line[1][1] - line[0][1]
                return self._normalize_vector([dx, dy])
        return None

    def _normalize_vector(self, vec: List[float]) -> Optional[Tuple[float, float]]:
        dx, dy = float(vec[0]), float(vec[1])
        norm = float(np.hypot(dx, dy))
        if norm < 1e-6:
            return None
        return (dx / norm, dy / norm)

