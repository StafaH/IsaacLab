* Added the experimental MDP2 task ``Isaac-Reorient-Cube-Allegro-MDP2``, the MDP of ``Isaac-Reorient-Cube-Allegro``
  with its ``physics=newton_mjwarp_nerd`` preset, which predicts the free motion of the hand with a neural model.
* Added the ``physics=newton_nerd`` preset to ``IsaacContrib-Velocity-Flat-AnymalC-MDP2``, with the changes of the
  MDP1 task's preset: a neural model of the robot steps it once per 20 ms control step, on pass-through actuators
  and joint targets clipped to the recorded range, without startup randomization of the robot.
* Added the ``physics=newton_nerd`` preset to ``Isaac-Reach-Franka-MDP2``, with the changes of the MDP1 task's preset:
  a neural model of the arm steps it once per control step.
