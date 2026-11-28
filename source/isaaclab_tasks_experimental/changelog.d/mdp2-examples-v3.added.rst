* Added the MDP2 humanoid motion tracking tasks ``Isaac-Tracking-Humanoid-{Walk,Run,Dance,Backflip,Cartwheel,Hop,All,LiveEval}-MDP2``
  and ``Isaac-Tracking-G1-MDP2`` in :mod:`isaaclab_tasks_experimental.mdp2.tracking_humanoid`, which follow motion
  clips frame by frame and start where episodes fail on request.
* Added ``Isaac-Recovery-Humanoid-Dance-MDP2``, which pushes the robot in half of the worlds of the dance tracking
  task, so one policy learns to track and to recover.
* Added ``Isaac-Motion-Tracking-G1-MDP2``, the MDP1 task ``Isaac-Motion-Tracking-G1`` written with MDP2 on the same
  scene, physics, clip, and agent.
* Added ``Isaac-Lift-KukaAllegro-Camera-MDP2``, the Kuka Allegro lift with MDP1's base camera, whose 64x64 image the
  policy reads, rendered again after resets as MDP1 does.
* Added ``Isaac-Lift-Franka-MDP2``, a port of MDP1's ``Isaac-Lift-Franka`` that resets through
  ``isaaclab_experimental.mdp2.mdp.reset_to_states`` with 1024 reset states per object, most of them pre-grasps.
* Added ``Isaac-HIL-Humanoid-Walk-MDP2``, hybrid imitation learning of the 28-DoF humanoid: its worlds split between
  tracking clips and reaching goals in their style, with one policy.
* Added ``Isaac-Velocity-Flat-G1-Style-MDP2`` and ``Isaac-Velocity-Flat-UnitreeGo2-Style-MDP2``, where half of the
  worlds of the G1 and Go2 flat velocity tasks follow their commands in the style of motion clips.
* Added ``Isaac-RewardSearch-Humanoid-Walk-MDP2``, whose worlds split between weightings of the rewards of the
  humanoid tracking task.
* Added ``Isaac-Interfaces-G1-MDP2``, G1 motion tracking told to the policy through one of several target
  interfaces.
* Added ``Isaac-Distillation-Flat-UnitreeGo2-MDP2``, a privileged teacher and a student of the Go2 velocity task
  in one simulation.
* Added ``Isaac-Skills-UnitreeGo2-MDP2``, whose worlds split between Go2 skills that one policy learns.
* Added ``Isaac-Manipulation-KukaAllegro-MDP2``, lifting and placing with the Kuka Allegro in split worlds.
* Added ``Isaac-PickPlace-Franka-MDP2``, a Franka pick-and-place with DROID's cameras and actions, composed from a
  scene, an embodiment, and a task, to evaluate vision-language-action policies with an episode budget.
