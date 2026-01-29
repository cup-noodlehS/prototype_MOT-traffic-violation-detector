"""
Multi-object tracking module using BYTETrack.
Maintains stable track IDs across frames.
"""
import yaml
from typing import List, Dict, Any, Tuple

import numpy as np


try:
    from ultralytics.trackers.byte_tracker import BYTETracker
    BYTETRACK_AVAILABLE = True
except ImportError:
    BYTETRACK_AVAILABLE = False


class VehicleTracker:
    """Wrapper for BYTETrack multi-object tracking."""
    
    def __init__(self, config_path: str, fps: float = 30.0):
        """
        Initialize tracker.
        
        Args:
            config_path: Path to tracker config YAML
            fps: Video frame rate
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.fps = fps
        self.frame_count = 0
        
        # Use Ultralytics built-in tracking if available
        self.use_builtin = True
        
        # Track storage for manual tracking fallback
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.next_id = 1

        # Fuzzy association configuration (defaults are conservative)
        self.fuzzy_enabled = bool(self.config.get('fuzzy_enabled', False))
        self.fuzzy_weight = float(self.config.get('fuzzy_weight', 0.6))
        self.allow_class_mismatch = bool(self.config.get('allow_class_mismatch', True))
        self.motion_scale = float(self.config.get('motion_scale', 2.0))
        self.fuzzy_membership = self.config.get('fuzzy_membership', {})
    
    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of detection dicts with 'bbox', 'score', 'class_id', 'class_name'
            
        Returns:
            List of tracks with added 'track_id' field
        """
        self.frame_count += 1
        
        # Simple tracking: assign IDs based on IoU matching
        tracks = []
        
        if not detections:
            return tracks
        
        # Convert detections to tracks
        for det in detections:
            # Try to match with existing tracks
            track_id = self._match_detection(det)

            # Update track storage and stabilize class label
            track_data = self._update_track_data(track_id, det)

            track = det.copy()
            track['track_id'] = track_id
            track['frame'] = self.frame_count
            track['class_name'] = track_data['class_name']

            tracks.append(track)
        
        # Clean up old tracks
        self._cleanup_old_tracks()
        
        return tracks
    
    def _match_detection(self, detection: Dict[str, Any]) -> int:
        """
        Match detection to existing track or create new one.
        
        Args:
            detection: Detection dictionary
            
        Returns:
            Track ID
        """
        bbox = detection['bbox']
        class_name = detection['class_name']
        det_center = self._bbox_center(bbox)
        
        best_score = 0.0
        best_track_id = None
        
        # Try to match with existing tracks
        for track_id, track_data in self.tracks.items():
            # Only match same class
            if not self.allow_class_mismatch and track_data['class_name'] != class_name:
                continue
            
            # Check if track is recent
            if self.frame_count - track_data['last_frame'] > 30:
                continue
            
            # Calculate IoU
            iou = self._calculate_iou(bbox, track_data['bbox'])

            # Motion consistency (normalized)
            motion_consistency = self._motion_consistency(det_center, track_data)
            confidence = float(detection.get('score', 0.0))
            class_consistency = 1.0 if track_data['class_name'] == class_name else 0.0

            if self.fuzzy_enabled:
                fuzzy_score = self._fuzzy_match_score(
                    iou=iou,
                    motion=motion_consistency,
                    confidence=confidence,
                    class_consistency=class_consistency
                )
                combined_score = (1.0 - self.fuzzy_weight) * iou + self.fuzzy_weight * fuzzy_score
            else:
                combined_score = iou

            if combined_score > best_score:
                best_score = combined_score
                best_track_id = track_id
        
        # Use existing track if good match
        match_thresh = self.config.get('match_thresh', 0.5)
        if best_score > match_thresh and best_track_id is not None:
            return best_track_id
        
        # Create new track
        new_id = self.next_id
        self.next_id += 1
        return new_id

    def _update_track_data(self, track_id: int, detection: Dict[str, Any]) -> Dict[str, Any]:
        """Update per-track state (bbox, centers, and class histogram)."""
        bbox = detection['bbox']
        class_name = detection['class_name']
        det_center = self._bbox_center(bbox)
        score = float(detection.get('score', 0.0))

        track_data = self.tracks.get(track_id, {})
        prev_center = track_data.get('center')
        track_data['prev_center'] = prev_center
        track_data['center'] = det_center
        track_data['bbox'] = bbox
        track_data['score'] = score
        track_data['last_frame'] = self.frame_count

        class_counts = track_data.get('class_counts', {})
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        track_data['class_counts'] = class_counts
        track_data['class_name'] = max(class_counts, key=class_counts.get)

        self.tracks[track_id] = track_data
        return track_data

    def _bbox_center(self, bbox: List[float]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _motion_consistency(self, det_center: Tuple[float, float], track_data: Dict[str, Any]) -> float:
        """Return motion consistency in [0,1], higher is better."""
        center = track_data.get('center')
        if center is None:
            return 0.0

        prev_center = track_data.get('prev_center')
        if prev_center is None:
            pred_center = center
        else:
            vx = center[0] - prev_center[0]
            vy = center[1] - prev_center[1]
            pred_center = (center[0] + vx, center[1] + vy)

        dx = det_center[0] - pred_center[0]
        dy = det_center[1] - pred_center[1]
        dist = float(np.hypot(dx, dy))

        bbox = track_data.get('bbox', [0, 0, 1, 1])
        diag = float(np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        diag = max(diag, 1.0)
        norm_error = dist / diag
        consistency = max(0.0, 1.0 - (norm_error / self.motion_scale))
        return min(consistency, 1.0)

    def _fuzzy_match_score(self, iou: float, motion: float, confidence: float,
                           class_consistency: float) -> float:
        """Compute a fuzzy association score in [0,1]."""
        # Membership functions
        iou_low = self._trapmf(iou, *self._mf('iou_low', [0.0, 0.0, 0.2, 0.4]))
        iou_med = self._trimf(iou, *self._mf('iou_med', [0.3, 0.5, 0.7]))
        iou_high = self._trapmf(iou, *self._mf('iou_high', [0.6, 0.8, 1.0, 1.0]))

        mot_low = self._trapmf(motion, *self._mf('motion_low', [0.0, 0.0, 0.3, 0.5]))
        mot_med = self._trimf(motion, *self._mf('motion_med', [0.3, 0.5, 0.7]))
        mot_high = self._trapmf(motion, *self._mf('motion_high', [0.6, 0.8, 1.0, 1.0]))

        conf_low = self._trapmf(confidence, *self._mf('conf_low', [0.0, 0.0, 0.25, 0.4]))
        conf_med = self._trimf(confidence, *self._mf('conf_med', [0.3, 0.5, 0.7]))
        conf_high = self._trapmf(confidence, *self._mf('conf_high', [0.6, 0.8, 1.0, 1.0]))

        class_low = 1.0 - class_consistency
        class_high = class_consistency

        # Rule strengths (Mamdani-style)
        very_high = min(iou_high, mot_high, conf_high)
        high = max(
            min(iou_med, mot_high, conf_med),
            min(iou_med, mot_med, conf_high),
            min(iou_high, mot_med, conf_med),
            min(iou_high, mot_high, class_high)
        )
        medium = max(
            min(iou_med, mot_med, conf_med),
            min(iou_high, mot_med, conf_low),
            min(iou_med, mot_high, conf_low),
            min(iou_high, mot_high, class_low)
        )
        low = max(
            min(iou_low, mot_low),
            min(class_low, conf_low)
        )

        # Defuzzify via weighted average of output centroids
        centroids = {'low': 0.2, 'medium': 0.5, 'high': 0.75, 'very_high': 0.9}
        strengths = {'low': low, 'medium': medium, 'high': high, 'very_high': very_high}
        numerator = sum(strengths[k] * centroids[k] for k in centroids)
        denominator = sum(strengths.values())
        if denominator == 0:
            return 0.0
        return numerator / denominator

    def _mf(self, key: str, default: List[float]) -> List[float]:
        return self.fuzzy_membership.get(key, default)

    @staticmethod
    def _trimf(x: float, a: float, b: float, c: float) -> float:
        if x <= a or x >= c:
            return 0.0
        if x == b:
            return 1.0
        if x < b:
            return (x - a) / (b - a) if b != a else 0.0
        return (c - x) / (c - b) if c != b else 0.0

    @staticmethod
    def _trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
        if x <= a or x >= d:
            return 0.0
        if b <= x <= c:
            return 1.0
        if x < b:
            return (x - a) / (b - a) if b != a else 0.0
        return (d - x) / (d - c) if d != c else 0.0
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        
        Args:
            bbox1: [x1, y1, x2, y2]
            bbox2: [x1, y1, x2, y2]
            
        Returns:
            IoU score
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _cleanup_old_tracks(self):
        """Remove tracks that haven't been seen recently."""
        track_buffer = self.config.get('track_buffer', 30)
        
        tracks_to_remove = []
        for track_id, track_data in self.tracks.items():
            if self.frame_count - track_data['last_frame'] > track_buffer:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
    
    def reset(self):
        """Reset tracker state."""
        self.tracks.clear()
        self.next_id = 1
        self.frame_count = 0

