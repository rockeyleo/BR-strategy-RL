#!/usr/bin/env python3
"""Fast geometry-only checks for teams, ramps and optional blue stairs."""

import os
import sys
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "br_sim"))

from br_sim import layout as L  # noqa: E402
from br_sim import motion as M  # noqa: E402


class TeamPathTest(unittest.TestCase):
    def test_blue_spawn_to_store_and_transfer(self):
        spawn = (L.BLUE_BR_SPAWN["x"], L.BLUE_BR_SPAWN["y"], "ground")
        self.assertIsNotNone(M.plan_route(
            spawn, (5.20, 4.10, "ground"), team="blue"))
        self.assertIsNotNone(M.plan_route(
            spawn, (L.BLUE_TR_RELEASE_X, L.BLUE_TR_RELEASE_Y, "L1"),
            team="blue"))

    def test_blue_stairs_connect_ground_and_l1(self):
        route = M.plan_route(
            (5.20, 4.10, "ground"),
            (L.BLUE_TR_RELEASE_X, L.BLUE_TR_RELEASE_Y, "L1"),
            team="blue", stairs=True)
        self.assertIsNotNone(route)
        self.assertTrue(any(
            abs(p[0] - L.STAIRS_BLUE["x"]) < 0.12
            and abs(p[1] - L.STAIRS_BLUE["top_y"]) < 0.20
            for p in route))

    def test_all_blue_legal_towers_are_reachable(self):
        transfer = (L.BLUE_BR_TRANSFER_STAND["x"],
                    L.BLUE_BR_TRANSFER_STAND["y"], "L1")
        for target in L.TOWERS:
            if not (target["level"] == "L2"
                    or target["owner"] == "public"
                    or target["x"] > 0.0):
                continue
            x, y, level, _yaw = L.tower_stand_pose(target, team="blue")
            for stairs in (False, True):
                with self.subTest(tower=target["id"], stairs=stairs):
                    self.assertIsNotNone(M.plan_route(
                        transfer, (x, y, level), team="blue",
                        stairs=stairs))

    def test_red_and_blue_use_separate_transfer_ramps(self):
        self.assertLess(L.RAMP["x"], 0.0)
        self.assertGreater(L.BLUE_RAMP["x"], 0.0)
        self.assertAlmostEqual(
            L.BLUE_TR_RELEASE_Y, L.BLUE_TRANSFER["y"], places=6)
        self.assertAlmostEqual(
            L.STAIRS_BLUE["top_y"], L.BLUE_TRANSFER["y"], places=6)
        self.assertGreater(L.STAIRS_BLUE["x"], L.L1_SIZE / 2.0)
        self.assertLess(L.STAIRS_RED["x"], -L.L1_SIZE / 2.0)
        self.assertAlmostEqual(L.BLUE_TRANSFER["y"], L.TRANSFER["y"], places=6)
        self.assertEqual(L.STAIRS_RED["steps"], 3)
        self.assertEqual(L.STAIRS_BLUE["steps"], 3)
        self.assertEqual(L.STAIRS_RED["step_heights"], (0.45, 0.30, 0.15))
        self.assertAlmostEqual(
            L.TRANSFER["y"] - L.TRANSFER_RECT[1], 0.50)
        self.assertAlmostEqual(
            L.RAMP["y0"] - L.RAMP["y1"], 3.5, places=3)
        self.assertAlmostEqual(L.TOWERS[0]["x"], -2.75)
        self.assertAlmostEqual(L.GROUND_FIRST_PUBLIC["y"], -4.20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
