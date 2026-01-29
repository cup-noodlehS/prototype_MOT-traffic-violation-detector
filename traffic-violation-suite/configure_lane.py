"""
Interactive violation region configuration tool.
Supports lane, loading-zone, counterflow ROI, U-turn zone, and counterflow direction.
Press 's' to save, 'r' to reset, 'q' to quit.
"""
import argparse
import os

import cv2
import numpy as np
import yaml


class LaneConfigurator:
    def __init__(self, image_path, config_path, mode):
        self.image_path = image_path
        self.config_path = config_path
        self.mode = mode
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        self.display_image = self.image.copy()
        self.points = []  # List of (x, y) tuples
        self.max_points = 2 if self.mode == 'counterflow_direction' else 4

        self.mode_config = self._get_mode_config(self.mode)
        self.window_name = f"Violation Config - {self.mode_config['label']}"
        
        # Load existing config if available
        self.config = {}
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f) or {}

            key = self.mode_config['key']
            if key in self.config:
                self.points = [tuple(p) for p in self.config[key]]
            elif self.mode == 'truck_bus_lane' and 'truck_bus_lane_rect' in self.config:
                rect = self.config['truck_bus_lane_rect']
                x, y, w, h = rect['x'], rect['y'], rect['w'], rect['h']
                self.points = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for clicking polygon corners."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < self.max_points:
                # Add new point
                self.points.append((x, y))
                print(f"Point {len(self.points)}: ({x}, {y})")
                self.update_display()
            else:
                print(f"Already have {self.max_points} points. Press 'r' to reset.")
    
    def update_display(self):
        """Update the display with current polygon."""
        self.display_image = self.image.copy()
        
        # Draw polygon or line if we have points
        if len(self.points) > 0:
            # Draw points with numbers
            for i, point in enumerate(self.points):
                # Draw circle for each point
                cv2.circle(self.display_image, point, 8, (0, 255, 0), -1)
                # Draw point number
                cv2.putText(self.display_image, str(i + 1), 
                           (point[0] + 12, point[1] + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw lines connecting points
            if len(self.points) > 1:
                for i in range(len(self.points)):
                    pt1 = self.points[i]
                    pt2 = self.points[(i + 1) % len(self.points)]
                    if i < len(self.points) - 1 or len(self.points) == self.max_points:
                        cv2.line(self.display_image, pt1, pt2, (0, 255, 0), 2)

            # Fill polygon with semi-transparent overlay if complete (polygon modes only)
            if self.max_points == 4 and len(self.points) == self.max_points:
                overlay = self.display_image.copy()
                pts = np.array(self.points, np.int32)
                cv2.fillPoly(overlay, [pts], (0, 255, 0))
                cv2.addWeighted(overlay, 0.2, self.display_image, 0.8, 0, self.display_image)

                centroid_x = int(sum(p[0] for p in self.points) / len(self.points))
                centroid_y = int(sum(p[1] for p in self.points) / len(self.points))
                cv2.putText(self.display_image, self.mode_config['label'],
                           (centroid_x - 80, centroid_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Instructions
        points_remaining = self.max_points - len(self.points)
        if points_remaining > 0:
            instructions = [
                f"Click {points_remaining} more point(s) to define {self.mode_config['label'].lower()}",
                "Press 's' to save | 'r' to reset | 'q' to quit"
            ]
        else:
            instructions = [
                "Polygon complete! Press 's' to save",
                "Press 'r' to reset | 'q' to quit"
            ]
        
        for i, text in enumerate(instructions):
            cv2.putText(self.display_image, text, (10, 30 + i * 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow(self.window_name, self.display_image)
    
    def save_config(self):
        """Save the polygon to config file."""
        if len(self.points) != self.max_points:
            print(f"Need {self.max_points} points. Currently have {len(self.points)}.")
            return False
        
        key = self.mode_config['key']
        self.config[key] = [[int(p[0]), int(p[1])] for p in self.points]

        # Remove old rectangle format if present (lane only)
        if self.mode == 'truck_bus_lane' and 'truck_bus_lane_rect' in self.config:
            del self.config['truck_bus_lane_rect']

        # Enable related violation
        self._enable_violation(self.mode_config['violation'])
        
        # Save to file
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
        
        print(f"\nSaved {self.mode_config['label']} to: {self.config_path}")
        for i, p in enumerate(self.points):
            print(f"  Point {i+1}: ({p[0]}, {p[1]})")
        return True
    
    def reset(self):
        """Reset the polygon."""
        self.points = []
        self.update_display()
        print("Polygon reset")

    def _get_mode_config(self, mode):
        mapping = {
            'truck_bus_lane': {
                'key': 'truck_bus_lane_polygon',
                'label': 'TRUCK/BUS LANE',
                'violation': 'TRUCK_BUS_LANE'
            },
            'loading_zone': {
                'key': 'loading_zone_polygon',
                'label': 'LOADING ZONE',
                'violation': 'LOADING_ZONE'
            },
            'counterflow_roi': {
                'key': 'counterflow_roi_polygon',
                'label': 'COUNTERFLOW ROI',
                'violation': 'COUNTERFLOW'
            },
            'uturn_zone': {
                'key': 'uturn_zone_polygon',
                'label': 'U-TURN ZONE',
                'violation': 'ILLEGAL_UTURN'
            },
            'counterflow_direction': {
                'key': 'counterflow_direction_line',
                'label': 'COUNTERFLOW DIRECTION',
                'violation': 'COUNTERFLOW'
            }
        }
        if mode not in mapping:
            raise ValueError(f"Unknown mode: {mode}")
        return mapping[mode]

    def _enable_violation(self, violation_key):
        if 'violation' not in self.config or self.config['violation'] is None:
            self.config['violation'] = {}
        enabled = self.config['violation'].get('enabled', [])
        if violation_key not in enabled:
            enabled.append(violation_key)
        self.config['violation']['enabled'] = enabled
    
    def run(self):
        """Run the interactive configuration."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        self.update_display()
        
        print("\n" + "="*60)
        print("Violation Region Configuration Tool")
        print("="*60)
        print(f"Image: {self.image_path}")
        print(f"Config: {self.config_path}")
        print(f"Image size: {self.image.shape[1]}x{self.image.shape[0]}")
        print("\nInstructions:")
        print(f"  - Click points to define {self.mode_config['label']}")
        if self.max_points == 4:
            print("  - Points will be numbered 1, 2, 3, 4")
        else:
            print("  - Points will be numbered 1, 2")
        print("  - Press 's' to save the configuration")
        print("  - Press 'r' to reset and start over")
        print("  - Press 'q' to quit without saving")
        print("="*60 + "\n")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'):
                if self.save_config():
                    print("Configuration saved! You can now close the window or continue editing.")
            
            elif key == ord('r'):
                self.reset()
            
            elif key == ord('q'):
                print("Exiting without saving.")
                break
        
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description='Interactive violation region configuration tool'
    )
    parser.add_argument('--image', required=True,
                       help='Path to image or video (will extract first frame)')
    parser.add_argument('--config', required=True,
                       help='Path to site config YAML to update')
    parser.add_argument('--mode', default='truck_bus_lane',
                       choices=['truck_bus_lane', 'loading_zone', 'counterflow_roi', 'uturn_zone', 'counterflow_direction'],
                       help='Which region to configure')
    
    args = parser.parse_args()
    
    # Check if input is video or image
    image_path = args.image
    
    if args.image.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        # Extract first frame from video
        print(f"Extracting frame from video: {args.image}")
        cap = cv2.VideoCapture(args.image)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print(f"Error: Could not read video: {args.image}")
            return
        
        # Save temporary frame
        temp_frame = "temp_config_frame.jpg"
        cv2.imwrite(temp_frame, frame)
        image_path = temp_frame
        print(f"Saved temporary frame: {temp_frame}")
    
    # Run configurator
    configurator = LaneConfigurator(image_path, args.config, args.mode)
    configurator.run()
    
    # Clean up temp file
    if image_path == "temp_config_frame.jpg" and os.path.exists(image_path):
        os.remove(image_path)
        print(f"Cleaned up temporary frame")


if __name__ == '__main__':
    main()

