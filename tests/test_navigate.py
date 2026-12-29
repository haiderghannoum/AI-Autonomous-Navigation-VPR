import unittest

from navigate import get_relative_side


class NavigateTests(unittest.TestCase):
    def test_landmark_on_left_for_counterclockwise_angle(self):
        self.assertEqual(get_relative_side(0, 90), "left")

    def test_landmark_on_right_for_clockwise_angle(self):
        self.assertEqual(get_relative_side(0, 270), "right")


if __name__ == "__main__":
    unittest.main()
