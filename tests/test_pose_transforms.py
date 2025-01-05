import unittest
import torch
from openhands.datasets.pose_transforms import (
    Compose,
    ScaleToVideoDimensions,
    PoseSelect
)

class TestPoseTransforms(unittest.TestCase):
    def setUp(self):
        # Create sample data for testing
        self.sample_data = {
            "frames": torch.zeros(2, 10, 75)  # 2 channels, 10 frames, 75 keypoints
        }
        # Add some non-zero values to test scaling
        self.sample_data["frames"][0, 0, 0] = 0.5  # x coordinate
        self.sample_data["frames"][1, 0, 0] = 0.5  # y coordinate

    def test_compose_empty(self):
        transforms = Compose([])
        result = transforms(self.sample_data)
        self.assertIs(result, self.sample_data)  # Should return same object if no transforms

    def test_scale_to_video_dimensions(self):
        width, height = 640, 480
        transform = ScaleToVideoDimensions(width=width, height=height)
        result = transform(self.sample_data.copy())
        
        # Check if scaling was applied correctly
        self.assertEqual(result["frames"][0, 0, 0].item(), 0.5 * width)
        self.assertEqual(result["frames"][1, 0, 0].item(), 0.5 * height)

    def test_pose_select(self):
        # Test with minimal preset
        transform = PoseSelect(preset="mediapipe_holistic_minimal_27")
        result = transform(self.sample_data.copy())
        
        # Check output shape
        self.assertEqual(result["frames"].shape, (2, 10, 27))  # Should have 27 keypoints

        # Test with custom indexes
        custom_indexes = [0, 1, 2]
        transform = PoseSelect(pose_indexes=custom_indexes)
        result = transform(self.sample_data.copy())
        
        # Check output shape
        self.assertEqual(result["frames"].shape, (2, 10, 3))  # Should have 3 keypoints

if __name__ == '__main__':
    unittest.main()