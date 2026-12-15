import unittest
from types import SimpleNamespace
from pathlib import Path
import runpy
from unittest.mock import patch

import torch
from bilnd_depth_lab.walking import command_bounds, swing_score, select_terrain


class Walking(unittest.TestCase):
    def test_clearance(self):
        support = torch.tensor([[1,1],[0,0],[1,0],[0,1],[1,0],[0,1],[0,1]], dtype=torch.bool)
        speed = torch.ones(7,2)
        speed[2,1] = 0
        heights = torch.full_like(speed, 0.1)
        heights[6,0] = 0
        cmd = torch.tensor([.5,.5,.5,0.,.5,.5,.5])
        scores = swing_score(heights, speed, support, cmd, .1, .05)
        torch.testing.assert_close(scores[:4], torch.zeros(4))
        self.assertTrue(0 < scores[6] < scores[5] == scores[4] <= 1)

    def test_velocity(self):
        limits = ((-.5,1.),(-.3,.3))
        self.assertEqual(command_bounds(12000,*limits), ((.3,.8),(-.15,.15)))
        self.assertAlmostEqual(command_bounds(24000,*limits)[0][0], -.1)
        self.assertEqual(command_bounds(36000,*limits), limits)
        self.assertEqual(command_bounds(120000,*limits), limits)

    def test_stages(self):
        keys = 'flat boxes slope downslope stairs downstairs gaps stepping_stones random_stairs'.split()
        for name, count in [('flat',1), ('rough',4), ('stair_mix',6), ('mixed',9)]:
            cfg = SimpleNamespace(sub_terrains={k:SimpleNamespace() for k in keys})
            select_terrain(cfg, name)
            self.assertEqual(set(cfg.sub_terrains),set(keys[:count]))

    def test_handoff(self):
        script = Path(__file__).resolve().parents[1]/'scripts/rsl_rl/train_staged.py'
        calls = []
        def simulate(cmd,check):
            self.assertTrue(check)
            output = Path(cmd[cmd.index('--checkpoint_out')+1])
            if calls:
                self.assertEqual(cmd[cmd.index('--resume')+1], str(calls[-1]))
            else:
                self.assertNotIn('--resume', cmd)
            calls.append(output.with_suffix('.pt'))
            calls[-1].touch()
            output.write_text(str(calls[-1]))
        with patch('sys.argv',[str(script)]), patch('subprocess.run',simulate):
            runpy.run_path(str(script),run_name='__main__')
        self.assertEqual(len(calls),4)
