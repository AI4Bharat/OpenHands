import unittest
from openhands.core.data import create_pose_transforms
from openhands.datasets import pose_transforms

class TestCoreFunctions(unittest.TestCase):
    def test_create_pose_transforms_empty(self):
        # Test with empty transforms list
        transforms = create_pose_transforms([])
        self.assertIsInstance(transforms, pose_transforms.Compose)
        self.assertEqual(len(transforms.transforms), 0)

    def test_create_pose_transforms_single(self):
        # Test with a single transform
        transforms_cfg = [{"CenterAndScale": {"scale_factor": 2.0}}]
        transforms = create_pose_transforms(transforms_cfg)
        self.assertIsInstance(transforms, pose_transforms.Compose)
        self.assertEqual(len(transforms.transforms), 1)
        self.assertIsInstance(transforms.transforms[0], pose_transforms.CenterAndScale)

    def test_create_pose_transforms_no_args(self):
        # Test transform with no arguments
        transforms_cfg = [{"CenterAndScale": None}]
        transforms = create_pose_transforms(transforms_cfg)
        self.assertIsInstance(transforms, pose_transforms.Compose)
        self.assertEqual(len(transforms.transforms), 1)
        self.assertIsInstance(transforms.transforms[0], pose_transforms.CenterAndScale)

if __name__ == '__main__':
    unittest.main()