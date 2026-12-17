"""Offline contract tests. No simulator, network, or benchmark outcomes required."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cup import clean, randomized
from cup.controller import policy
from cup.evaluate import ActionPort
from cup.recovery import enter_transfer, install
from cup.training import Outcome, compare


class Recovery(unittest.TestCase):
    def test_both_grasp_entries(self):
        for module in (clean, randomized):
            for arm in (0, 1):
                home = np.arange(16, dtype=float)
                instance = policy()

                class StopAtMemory(Exception):
                    pass

                with (
                    patch.object(module, "segment"),
                    patch.object(module, "obs", return_value=(None, home)),
                    patch.object(module, "policy", return_value=instance),
                    patch.object(instance.p.memory, "update", side_effect=StopAtMemory),
                ):
                    with self.assertRaises(StopAtMemory):
                        module.grasp(
                            None,
                            {"height": 1.0},
                            {"dz": 0},
                            (arm, [0.2, 0.01], home),
                            None,
                            home,
                        )
                self.assertEqual(instance.p.arm, arm)
                self.assertEqual(instance.p.stage, 2)
                np.testing.assert_array_equal(instance.p.recovery_home, home)
                self.assertFalse(np.shares_memory(instance.p.recovery_home, home))

    def test_delayed_progress(self):
        for arm in (0, 1):
            for direct in (True, False):
                state = np.zeros(16)
                b = 8 * arm
                state[b + 3 : b + 7] = [2**-0.5, 0, 2**-0.5, 0]
                goal = state.copy()
                goal[b] = 0.2
                ctrl = SimpleNamespace(
                    arm=arm,
                    issued=[],
                    aborted=False,
                    config={
                        "gripper": {"closed_threshold": 0.2},
                        "attainment": {"2": {"position_m": 0.01}},
                    },
                    _make_plan=lambda *a: None,
                    _continuation=lambda *a: None,
                )
                install(ctrl)
                if direct:
                    enter_transfer(ctrl, arm, state)
                else:
                    ctrl._make_plan(0, state, state)
                ctrl.plan = {"stage": 2, "values": np.stack([goal, goal])}
                ctrl.issued = [goal] * 32
                ctrl._continuation(state)
                self.assertFalse(ctrl.recovery_events)
                ctrl._continuation(state)
                self.assertEqual(len(ctrl.recovery_events), 1)
                self.assertTrue(np.isfinite(ctrl.plan["values"]).all())

    def test_bad_pose(self):
        for q in (np.zeros(15), np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                enter_transfer(SimpleNamespace(), 0, q)

    def test_observation_boundary(self):
        frame = {"rgb": 1, "depth": 2}
        env = SimpleNamespace(
            get_obs=lambda: {
                "seed": 8,
                "endpose": dict.fromkeys(
                    [
                        "left_endpose",
                        "right_endpose",
                        "left_gripper",
                        "right_gripper",
                        "privileged",
                    ]
                ),
                "observation": {"head_camera": frame, "secret": frame},
            }
        )
        view = ActionPort(env, None).get_obs()
        self.assertEqual(view["observation"], {"head_camera": {"rgb": 1}})
        self.assertNotIn("privileged", view["endpose"])
        self.assertNotIn("seed", view)

    def test_veto(self):
        good = Outcome(True, (0, 0))
        bad = Outcome(False, (0, 0))
        self.assertEqual(compare([good], [good], [bad]), "veto")

    def test_visual_gain(self):
        from cup.training import solve

        base = [Outcome(False, (1, 1))] * 2
        log = []
        winner = solve(
            base,
            lambda k: ([True, True], True),
            lambda k: [Outcome(True, (0, 0))] * 2,
            lambda: 2,
            log,
        )
        self.assertIsNotNone(winner)
        self.assertEqual(log[-1]["stop"], "covered")

    def test_reuse_requires_gain(self):
        from cup.routing import ZERO
        from cup.training import build_scope

        starts = list(range(6))
        raw = [{"vessel": {"xy": [i, 1]}, "target": {"xy": [2, 3]}} for i in starts]
        good = Outcome(True, (0, 0))
        bad = Outcome(False, (0, 0))
        params = [ZERO, ZERO[:-1] + [0.2]]
        for k in [1, 2]:
            cols = [[bad] * k + [good] * (6 - k), [good] * 6]
            book = build_scope("arm0", "test", starts, raw, cols, params)
            self.assertEqual(len(book), int(k == 2))

    def test_recovery_rejects_horizontal_wrist(self):
        from cup.recovery import tilt

        np.testing.assert_array_equal(
            tilt(np.zeros(3), np.array([0.2, 0, 0, 0, 1, 0, 0]), 0.05), np.zeros(3)
        )
