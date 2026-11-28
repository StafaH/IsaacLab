* Added the MDP2 humanoid motion tracking tasks ``Isaac-Tracking-Humanoid-{Walk,Run,Dance,Backflip,Cartwheel,Hop,All,LiveEval}-MDP2``
  and ``Isaac-Tracking-G1-MDP2`` in :mod:`isaaclab_tasks_experimental.mdp2.tracking_humanoid`, which follow motion
  clips frame by frame and start where episodes fail on request.
* Added ``Isaac-Recovery-Humanoid-Dance-MDP2``, which pushes the robot in half of the worlds of the dance tracking
  task, so one policy learns to track and to recover.
* Added ``Isaac-Motion-Tracking-G1-MDP2``, the MDP1 task ``Isaac-Motion-Tracking-G1`` written with MDP2 on the same
  scene, physics, clip, and agent.
