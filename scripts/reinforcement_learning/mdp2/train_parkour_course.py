# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the G1 to climb boxes with worlds that track a clip and worlds that reach a goal, in one simulation.

A task is a clip on boxes of one height and a goal on it: ``up`` is to stand on the box from the first frame of the
clip, ``down`` to stand where the clip ends from its last frame on the box. A reference world starts on a frame of a
clip and tracks it. A goal world starts on a frame before the goal of a task and is rewarded once, at the end of its
episode, if the robot stands at the goal. ``--eval_envs`` worlds evaluate: each keeps one task and one start, acts
without exploration noise, and gives no data to the learner. Their starts are the rungs of a ladder: the first frame
of the task, and frames a quarter, a half, and three quarters of the way to the goal.

``--share`` is the probability of tracking at a reset. With ``--full_courses`` it instead reserves a fixed
fraction of training worlds for tracking. A quarter of all worlds run the specified training courses
from the beginning. The rest practice from intermediate states.

With paired practice, the eval budget beyond one complete ladder instead runs
training-only experiments. Their outcomes never enter evaluation or PPO.
"""

import argparse
import json
import math
import os
import re
import time
from dataclasses import replace

import course_practice as practice
import gymnasium as gym
import numpy as np
import torch
import warp as wp
from course_matching import HeightMatching, MotionSupport, pelvis_motion
from course_outcomes import (
    DropHistory,
    FinishClock,
    FinishHistory,
    FinishMotion,
    completed_goal,
    course_with_finish_clock,
    link_linear_velocity,
    set_drop_targets,
    stillness,
)
from course_relay import LedgeRelay
from course_support import (
    CONTACT_LINKS,
    ApproachMatch,
    ClimbSupport,
    SupportedClearance,
    SupportHistory,
    TrackingSupport,
    TrialSupport,
    course_ledges,
    support_termination,
)
from course_transfer import (
    CourseLadder,
    CourseTransfer,
    preserve_walk_share,
    shuffle_allocation,
    tournament,
    vary_landings,
    vary_walk_distance,
)
from hybrid_ppo import HybridPPO
from isaaclab_experimental import mdp2
from parkour_clips import standing_windows
from ppo import Agent

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.mdp2.parkour.config.g1.g1_env_cfg import (
    CLIPS,
    EFFORT,
    MOTIONS_DIR,
    ROBOT_USD,
    STIFFNESS,
    TILE_SIZE,
    g1_task,
    g1_terrain,
)
from isaaclab_tasks.mdp2.parkour.parkour_env_cfg import UNSAFE, contact_forces
from isaaclab_tasks.utils import load_cfg_from_registry
from isaaclab_tasks.utils.hydra import resolve_presets

parser = argparse.ArgumentParser()
parser.add_argument("--clips", default="26", help="Numbers of the clips, as 0,6,26, or all")
parser.add_argument("--levels", default="0.8,0.9,1.0,1.1,1.2")
parser.add_argument("--goals", default="up", help="Goals of the tasks: up, down, updown (the whole clip), as up,down")
parser.add_argument("--courses", default="", help="Numbers of the course clips, as 40,41, from make_courses.py")
parser.add_argument("--segment", type=float, default=4.0, help="Time for each waypoint of a course [s]")
parser.add_argument(
    "--randomize",
    nargs="?",
    const="friction,torso_com,push",
    default="",
    help="Randomize these, comma separated, of friction, torso_com and push; all three when given alone",
)
parser.add_argument(
    "--actor", default="full", choices=["full", "lean", "history", "deployable"], help="What the policy observes"
)
parser.add_argument(
    "--root_height",
    default="terrain",
    choices=["world", "terrain"],
    help="Root height over the ground plane or over the surface under it",
)
parser.add_argument(
    "--course_credit", default="waypoints", choices=["waypoints", "success"], help="What a course's worlds follow"
)
parser.add_argument("--num_envs", type=int, default=4096, help="Training worlds")
parser.add_argument("--triangle_pairs", type=int, default=None, help="Contact triangle pairs; raise for 64k worlds")
parser.add_argument("--solid_boxes", action="store_true", help="Use solid obstacle and floor colliders in Newton")
parser.add_argument("--eval_envs", type=int, default=320)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--iterations", type=int, default=4000)
parser.add_argument("--share", type=float, default=0.5, help="Share of the training worlds that track a clip")
parser.add_argument("--schedule", default="fixed", choices=["fixed", "two_stage", "progress", "credit", "deficit"])
parser.add_argument("--replay_allocation", help="Replay another seed's task sampling probabilities")
parser.add_argument("--switch", type=int, default=500, help="Iteration at which two_stage starts the goal worlds")
parser.add_argument("--interval", type=int, default=100, help="Iterations between changes of the share")
parser.add_argument("--delta", type=float, default=0.15, help="Distance of the shares of the two trial learners")
parser.add_argument("--move", type=float, default=0.1, help="Change of the share after a trial")
parser.add_argument("--margin", type=float, default=0.01, help="Lead in success that decides a trial")
parser.add_argument("--floor", type=float, default=0.05, help="Smallest share of the deficit schedule")
parser.add_argument(
    "--allocation",
    default="uniform",
    choices=["uniform", "deficit", "progress", "transfer", "height"],
    help="Sampling rule for practice tasks. Height uses deficit for goal practice and matches clips to failed steps",
)
parser.add_argument(
    "--fixed_walk",
    action="store_true",
    help="After the common first interval keep height matching at its flat-step tracking probabilities",
)
parser.add_argument(
    "--preserve_walk_share",
    action="store_true",
    help="With uniform goal practice, retain the uniform reset share for walks while adapting clips within each group",
)
parser.add_argument(
    "--allocation_role",
    choices=["both", "clips", "practice"],
    default="both",
    help="Adapt task sampling in these training worlds and keep the other role uniform",
)
parser.add_argument(
    "--shuffle_tracking_only",
    action="store_true",
    help="Keep adaptive goal practice intact when shuffling failure-based tracking probabilities",
)
parser.add_argument(
    "--shuffle_allocation",
    action="store_true",
    help="Randomly reassign adaptive probabilities each interval. With height, shuffle only the tracking probabilities",
)
parser.add_argument("--full_courses", default="", help="Training course IDs for fixed full runs from waypoint zero")
parser.add_argument("--course_offsets", default="", help="Route ID offsets from flat to full height, ending in 0")
parser.add_argument(
    "--vary_walk_distance", action="store_true", help="Vary the first walking distance of flat practice episodes"
)
parser.add_argument("--vary_landings", action="store_true", help="Vary how far the landing targets lie beyond each box")
parser.add_argument("--smooth", type=float, default=0.5, help="Weight of the last trial in the success of a task")
parser.add_argument("--gate", action="store_true", help="Give a kind of world to a task only when it can teach it")
parser.add_argument(
    "--starts",
    default="uniform",
    choices=["uniform", "loss", "sgs", "frontier"],
    help="Frames and waypoints that worlds start on",
)
parser.add_argument(
    "--transition_weight",
    type=float,
    default=0.0,
    help="With frontier starts, prioritize transitions that succeed from rest but fail on arrival",
)
parser.add_argument("--sgs_history", type=int, default=100, help="Outcomes that a start of a course keeps")
parser.add_argument("--sgs_target", type=float, default=0.66, help="Success at which SGS draws a start most")
parser.add_argument("--sgs_kappa", type=float, default=5.0, help="Concentration of the kernel of SGS")
parser.add_argument("--sgs_temperature", type=float, default=2.0)
parser.add_argument("--sgs_floor", type=float, default=1.0e-4, help="Least weight of a start, so every one is drawn")
parser.add_argument(
    "--deadline", default="total", choices=["total", "segment"], help="Time of a course: in all, or per waypoint"
)
parser.add_argument(
    "--finish_clock",
    action="store_true",
    help="Give the last leg of full-height whole training runs the remaining course budget",
)
parser.add_argument("--teacher_log", default=None, help="Path of the log of the teacher, for its success per task")
parser.add_argument("--holdout_levels", default="", help="Levels that no training world gets, as 0.9,1.1")
parser.add_argument("--holdout_clips", default="", help="Numbers of the clips that no training world gets")
parser.add_argument("--late_clips", default="", help="Numbers of the clips that training worlds get only later on")
parser.add_argument(
    "--late_from", type=float, default=0.3, help="Share of the iterations before the late clips come in"
)
parser.add_argument("--late_share", type=float, default=0.5, help="Share of the worlds that the late clips then get")
parser.add_argument(
    "--max_step", type=float, default=0.0, help="Leave out tasks with a climb taller than this [m]; 0 keeps all"
)
parser.add_argument("--goal_only_levels", default="", help="Levels without a clip: goal worlds from the first frame")
parser.add_argument("--ladder", default="0,1,2,3,4,4,4,4", help="Rungs of the evaluation worlds of a task")
parser.add_argument(
    "--first_extra", type=float, default=0.0, help="Probability of replacing a uniform waypoint with the course start"
)
parser.add_argument("--away", type=float, default=0.5, help="Share of the goal worlds that start away from the clip")
parser.add_argument("--offset", type=float, default=0.5, help="Largest distance of such a start along x and y [m]")
parser.add_argument("--turn", type=float, default=0.5, help="Largest turn of such a start [rad]")
parser.add_argument("--lost", type=float, default=0.3, help="RMS body distance that ends a tracking episode [m]")
parser.add_argument("--lookahead", type=float, default=1.0e6, help="Steps that a tracking goal runs ahead")
parser.add_argument("--extra", type=float, default=2.0, help="Time of a goal episode beyond that of the clip [s]")
parser.add_argument("--radius", type=float, default=0.3, help="Distance to the goal that counts as reaching it [m]")
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--lr", type=float, default=1.0e-3)
parser.add_argument("--kl", type=float, default=0.15)
parser.add_argument(
    "--kl_final", type=float, default=None, help="KL target that --kl decays to, geometrically, over --kl_decay"
)
parser.add_argument("--kl_decay", default="0.5,0.75", help="Fractions of the iterations where the KL target decays")
parser.add_argument("--minibatches", type=int, default=4)
parser.add_argument("--clip", type=float, default=0.3)
parser.add_argument("--value_coef", type=float, default=4.0)
parser.add_argument("--max_lr", type=float, default=2.0e-3, help="Largest learning rate of the KL controller")
parser.add_argument(
    "--reward_clip", type=float, default=30.0, help="Bound of the reward of a step, which a goal (20) stays within"
)
parser.add_argument("--lam", type=float, default=0.97)
parser.add_argument("--action_scale", type=float, default=0.5, help="Scale of the policy's actions [rad]")
parser.add_argument("--failed", type=float, default=1.0, help="Factor on the penalty of a failed episode")
parser.add_argument("--ema", type=float, default=1.0, help="Weight of the new action in the low-pass of the actions")
parser.add_argument("--damping", type=float, default=0.04, help="Damping of the stiff gains over their stiffness")
parser.add_argument("--gains", default="soft", choices=["soft", "stiff"], help="Gains of the joints")
parser.add_argument(
    "--residual_rad",
    type=float,
    default=0.0,
    help="The same scale of a tracker's corrections for all joints [rad], in place of the factor",
)
parser.add_argument("--residual", type=float, default=0.5, help="Factor on the scale of a tracker's corrections")
parser.add_argument("--action_rate", type=float, default=1.0, help="Factor on the cost of the rate of the actions")
parser.add_argument("--power", type=float, default=1.0, help="Factor on the cost of the power of the joints")
parser.add_argument(
    "--joint_limits", type=float, default=0.0, help="Factor on the cost of joints past their soft limits"
)
parser.add_argument(
    "--unsafe", type=float, default=0.0, help="Factor on the cost of force on links that must not carry the robot"
)
parser.add_argument(
    "--unsafe_limit", type=float, default=1.0e9, help="Force on such a link that ends the episode as a failure [N]"
)
parser.add_argument("--impact", type=float, default=0.0, help="Factor on the cost of foot forces past twice the weight")
parser.add_argument(
    "--unsafe_after",
    type=int,
    default=0,
    help="Iteration from which the unsafe limit ends goal episodes (before: cost only)",
)
parser.add_argument(
    "--unsafe_track", action="store_true", help="Let the unsafe limit end tracking episodes too (default: cost only)"
)
parser.add_argument("--impact_limit", type=float, default=1.0e9, help="Foot force that ends the episode [N]")
parser.add_argument(
    "--clean_starts", action="store_true", help="Goal worlds do not start on frames that rest an unsafe link on a box"
)
parser.add_argument(
    "--contact_grace", type=int, default=0, help="First steps of an episode in which contact forces end none"
)
parser.add_argument(
    "--deadline_cost",
    type=float,
    default=0.0,
    help="Cost of a goal episode that runs out of time, as an early end costs 10 (0: free, so waiting pays)",
)
parser.add_argument("--hard", type=float, default=0.0, help="Factor on the exponential cost of forces past 500 N")
parser.add_argument("--hands", type=float, default=0.0, help="Weight of the hand contact reward of tracking worlds")
parser.add_argument(
    "--support_climbs", action="store_true", help="Require loaded wrist support before foot clearance on high ledges"
)
parser.add_argument(
    "--support_starts", action="store_true", help="Initialize some short practices from aligned training approaches"
)
parser.add_argument(
    "--require_support", action="store_true", help="Terminate a training climb if a foot lands before wrist support"
)
parser.add_argument(
    "--match_approach", action="store_true", help="Match the reach and loaded push to an edge-relative motion sequence"
)
parser.add_argument("--lift_starts", action="store_true", help="Include in-progress lifts in short climb practice")
parser.add_argument(
    "--supported_clearance", action="store_true", help="Accept loaded hand support for delayed foot lift credit"
)
parser.add_argument(
    "--foot_transfer",
    action="store_true",
    help="Score ankle lift and upper foot load during one hand press",
)
parser.add_argument(
    "--ee_lost", type=float, default=0.0, help="Hand or foot height error that ends a tracking episode [m] (0: none)"
)
parser.add_argument("--tracker", action="store_true", help="Train a tracker: the policy observes the clip")
parser.add_argument("--up_clips", default="", help="Clips that get an up task (default: all)")
parser.add_argument("--down_clips", default="", help="Clips that get a down task, as 0,5 (default: all)")
parser.add_argument(
    "--uniform_down_starts", action="store_true", help="Sample descent tracking resets uniformly in time"
)
parser.add_argument(
    "--down_start", default="last", choices=["last", "mid", "first", "top"], help="Frame a down task starts on"
)
parser.add_argument(
    "--bank", type=float, default=0.0, help="Share of course goal worlds restarted from a saved arrival before the goal"
)
parser.add_argument("--clip_report", action="store_true", help="Print each clip's hand and unsafe contact frames")
parser.add_argument(
    "--progress", type=float, default=0.0, help="Reward per metre a goal world's root comes closer to its goal"
)
parser.add_argument(
    "--hold", type=float, default=0.0, help="Reward per second of staying upright at the final course target"
)
parser.add_argument("--quiet_finish", action="store_true", help="Discount the hold reward for root and ankle motion")
parser.add_argument("--landing", type=float, default=0.0, help="Credit per foot for a controlled landing after a drop")
parser.add_argument(
    "--foot_clearance", type=float, default=0.0, help="Credit per foot for clearing the edge of an ascending segment"
)
parser.add_argument(
    "--recovery_steps",
    type=int,
    default=0,
    help="Pay the selected course rewards only if upright this many steps later",
)
parser.add_argument(
    "--recovery_credit",
    choices=["all", "placement", "waypoint"],
    default="all",
    help="Defer waypoint bonuses plus all positive shaping, foot placement only, or no shaping, respectively",
)
parser.add_argument(
    "--teacher_world_height",
    action="store_true",
    help="Use world height for a pretrained tracker with a terrain-relative student",
)
parser.add_argument("--teacher", default=None, help="Path of a tracker whose actions the tracking worlds imitate")
parser.add_argument("--imitation", type=float, default=1.0, help="Weight of the distance to the teacher's actions")
parser.add_argument(
    "--tower_expert", help="With --distill, use this second expert on ascending courses and retain tracking labels"
)
parser.add_argument("--distill", default=None, help="Path of a full policy whose actions every training world imitates")
parser.add_argument(
    "--distill_half", type=float, default=0.5, help="Share of the iterations over which imitation gives way to PPO"
)
parser.add_argument("--kind_norm", action="store_true", help="Normalize the advantages of each kind of world")
parser.add_argument("--upright", type=float, default=1.0, help="Weight of the upright posture in goal worlds")
parser.add_argument(
    "--style",
    type=float,
    default=0.0,
    help="Weight of the style reward of goal worlds, from a discriminator of the clips",
)
parser.add_argument(
    "--motion_cost",
    type=float,
    default=0.0,
    help="Cost per second per rad² from the closest training motion in goal worlds",
)
parser.add_argument("--motion_root", action="store_true", help="Match pelvis tilt and velocity with the joint motion")
parser.add_argument(
    "--motion_ladder", action="store_true", help="Raise the goal-world motion cost with the height curriculum"
)
parser.add_argument(
    "--motion_envelope", action="store_true", help="Charge the worst posture deviation beyond the training clip ranges"
)
parser.add_argument("--route_preview", action="store_true", help="Show the actor the leg after its current target")
parser.add_argument(
    "--motion_feedback", action="store_true", help="Guide PPO tracking means with bounded model-based corrections"
)
parser.add_argument(
    "--joint_tracker",
    choices=("learned", "reference", "disabled"),
    help="Train a residual tracker alongside the course actor and select the source of its tracking labels",
)
parser.add_argument("--stop_practice", action="store_true", help="End half of short course practice at the next goal")
parser.add_argument("--practice_support", action="store_true", help="Enforce hand support in paired trial scoring")
parser.add_argument("--toward_edge", action="store_true", help="Require simultaneous lift and approach by one foot")
parser.add_argument(
    "--practice_rule",
    choices=["verified", "shuffled", "uniform", "deficit", *practice.GAP_RULES],
    help="Test motion updates in training worlds and select tracking probabilities with this rule",
)
parser.add_argument("--probe_dynamics", choices=["smoke", "full"], help="Run a paired dynamics audit instead of PPO")
parser.add_argument("--exit_actor", help="Frozen course actor to audit after fitting the short-horizon dynamics model")
parser.add_argument("--exit_distance", type=float, default=0.9, help="Target distance past the first box for the audit")
parser.add_argument(
    "--exit_match", choices=["pose", "descent"], default="pose", help="Descent window selection in the audit"
)
parser.add_argument("--style_lr", type=float, default=1.0e-4, help="Learning rate of the style discriminator")
parser.add_argument(
    "--style_scene",
    type=float,
    default=0.0,
    help="Range [m] of the scene the style discriminator sees from each key body (0: it sees the pose only)",
)
parser.add_argument("--body_scale", type=float, default=100.0, help="Sharpness of the body position reward [1/m^2]")
parser.add_argument("--init_std", type=float, default=0.3)
parser.add_argument("--entropy", type=float, default=0.0)
parser.add_argument("--gamma_track", type=float, default=0.97)
parser.add_argument("--gamma_goal", type=float, default=0.997)
parser.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 128])
parser.add_argument("--log_interval", type=int, default=200)
parser.add_argument("--out", default=None, help="Path of a JSON file with the log")
parser.add_argument("--save", default=None, help="Path of a file for the final policy")
parser.add_argument("--snapshot_interval", type=int, default=0, help="Also save numbered policies every N updates")
parser.add_argument("--load", default=None, help="Path of a policy to start from")
parser.add_argument("--frozen", action="store_true", help="Evaluate the loaded policy without training it")
parser.add_argument("--contact_regions", action="store_true", help="Separate unsafe contact flags by body region")
parser.add_argument(
    "--drop_audit", action="store_true", help="Record ankle crossings and lower support on one-box drops"
)
parser.add_argument("--drop_distance", type=float, help="Place the one-box goal this far beyond the far edge [m]")
parser.add_argument(
    "--drop_probe",
    choices=("matched", "clear"),
    help="Use a per-leg drop clock and optionally clear action memory once on top",
)
parser.add_argument(
    "--first_episode", action="store_true", help="Count only the first episode of each evaluation world"
)
parser.add_argument("--video", default=None, help="Path of an MP4 of the final policy in the evaluation worlds")
parser.add_argument("--video_steps", type=int, default=750)
parser.add_argument("--drive", action="store_true", help="Trace the teacher's actions through the policy's action path")
parser.add_argument("--playback", action="store_true", help="Show the clips themselves in the video, without physics")
parser.add_argument(
    "--trace", default=None, help="Path of an NPZ of the joints of the evaluation worlds under the final policy"
)
parser.add_argument("--course_trace", help="Record trajectories during a frozen first-episode course evaluation")
parser.add_argument("--trace_replicas", type=int, default=1, help="Number of full task and start grids to record")
parser.add_argument("--support_audit", action="store_true", help="Record loaded climbs from all course replicas")
parser.add_argument(
    "--lead_in", type=float, default=0.0, help="Signed approach offset along the reverse goal heading [m]"
)
parser.add_argument("--climber", help="Frozen full policy used after the approach waypoint")
parser.add_argument("--landing_clips", default="", help="Practice exits from aligned top poses of these training clips")
parser.add_argument("--ledge_actor", help="Frozen single-obstacle policy for a privileged two-controller audit")
parser.add_argument("--ledge_command", choices=("course", "forward", "turn"), default="course")
parser.add_argument("--ledge_brake", action="store_true", help="Request a slower entry before a tall climb")
parser.add_argument(
    "--ledge_arrival", action="store_true", help="Also switch after six slow frames at the approach goal"
)
parser.add_argument("--ledge_stand", action="store_true", help="Keep the climber until six upright frames")
parser.add_argument("--ledge_mask", action="store_true", help="Diagnostic only. Hide terrain beyond the source depth")
parser.add_argument("--finisher", help="Frozen balance policy to blend in after upright arrival at the final target")
args = parser.parse_args()
if args.route_preview and (args.actor != "full" or args.tracker or args.distill or args.teacher or args.probe_dynamics):
    parser.error("Route preview uses the full actor without reference inputs or a teacher")
if args.stop_practice and not args.full_courses:
    parser.error("Stop practice needs separate full and practice worlds")
if args.landing_clips and not args.support_starts:
    parser.error("Landing practice requires aligned support starts")
if args.practice_support and not (args.practice_rule and args.require_support):
    parser.error("Hand-aware trial scores require paired practice and mandatory hand support")
if args.practice_rule in practice.GAP_RULES and not (
    args.joint_tracker and args.support_starts and args.practice_support
):
    parser.error("Support gap allocation requires joint tracking, source hand geometry and paired support checks")
if args.motion_feedback and (not args.practice_rule or args.distill or args.tracker or args.action_scale <= 0):
    parser.error("Motion feedback requires paired practice with a positive action scale and no external targets")
if args.joint_tracker and (
    (not args.practice_rule and (args.actor != "full" or args.allocation != "uniform"))
    or args.load
    or args.teacher
    or args.replay_allocation
    or args.probe_dynamics
    or args.motion_feedback
    or args.tracker
    or args.distill
    or args.teacher_log
    or args.action_scale <= 0
    or args.frozen
    or args.schedule != "fixed"
    or round(args.num_envs * args.share) % 2
    or (round(args.num_envs * args.share) // 2 * args.steps) % args.minibatches
    or (args.num_envs * args.steps) % args.minibatches
):
    parser.error(
        "Use fixed from-scratch paired practice or single-obstacle training with divisible tracking minibatches"
    )
if args.practice_rule and (
    not args.full_courses
    or not args.course_offsets
    or not args.motion_root
    or args.allocation != "deficit"
    or args.allocation_role != "both"
    or args.shuffle_allocation
    or args.share != 0.25
    or args.actor != "full"
    or args.steps != 10
    or args.interval % practice.BLOCK
    or args.log_interval != args.interval
    or args.radius != 0.3
    or args.load
    or args.teacher
    or args.replay_allocation
    or args.randomize
    or args.probe_dynamics
):
    parser.error("Paired practice requires the from-scratch G1 course recipe, with matching log and trial intervals")
if args.exit_match != "pose" and not args.exit_actor:
    parser.error("Descent window selection requires --exit_actor")
if args.exit_actor and (not args.probe_dynamics or args.contact_grace or not 0.0 < args.exit_distance <= 0.9):
    parser.error("Exit audit requires a dynamics probe, no grace period and a distance in (0, 0.9]")
if args.probe_dynamics and (not args.out or args.frozen or args.load or args.randomize or args.style_scene <= 0):
    parser.error("A dynamics audit needs --out, positive --style_scene, no randomization and no checkpoint")
if args.motion_root and not args.motion_cost:
    parser.error("--motion_root requires --motion_cost")
if args.motion_envelope and not args.motion_root:
    parser.error("--motion_envelope requires --motion_root")
if not 0.0 <= args.joint_limits < math.inf:
    parser.error("--joint_limits must be finite and nonnegative")
if not 0.0 <= args.motion_cost < math.inf or (args.motion_cost and args.frozen):
    parser.error("Motion cost must be finite, nonnegative and used only during training")
if args.contact_regions and not (args.frozen and args.first_episode):
    parser.error("Contact diagnostics require a frozen first-episode evaluation")
if args.course_trace and not (args.frozen and args.first_episode):
    parser.error("Course traces require a frozen first-episode evaluation")
if args.trace_replicas < 1 or (args.trace_replicas != 1 and not args.course_trace):
    parser.error("--trace_replicas requires a positive count and --course_trace")
if args.drop_audit and not (args.frozen and args.first_episode and args.ladder == "0,1"):
    parser.error("A drop audit requires frozen first episodes from the floor and the box")
if args.drop_distance is not None and not (
    args.drop_audit and args.deadline == "total" and 0 < args.drop_distance < math.inf and not args.lead_in
):
    parser.error("Varying the landing distance requires a positive distance and the original total-clock drop audit")
if args.drop_probe and not (
    args.drop_audit and args.deadline == "segment" and args.actor == "full" and not args.lead_in
):
    parser.error("A drop probe requires a full actor, --drop_audit and --deadline segment without a lead-in")
if args.uniform_down_starts and (args.starts not in ("loss", "frontier") or "down" not in args.goals.split(",")):
    parser.error("Uniform descent tracking resets require down tasks and a loss or frontier sampler")
if args.course_offsets and (
    not args.full_courses or args.load or args.teacher or args.teacher_log or args.distill or args.replay_allocation
):
    parser.error("The terrain curriculum trains a random policy from demonstrations with no pretrained weights or logs")
if args.allocation == "transfer" and not args.full_courses:
    parser.error("Transfer allocation requires --full_courses")
if args.allocation == "height" and (not args.course_offsets or args.allocation_role != "both" or not args.share):
    parser.error("Height matching requires a course ladder, both allocation roles and tracking worlds")
if args.fixed_walk and (args.allocation != "height" or args.shuffle_allocation):
    parser.error("Fixed walking probabilities require height matching without shuffling")
if args.shuffle_tracking_only and not (
    args.allocation == "deficit" and args.allocation_role == "both" and args.shuffle_allocation and args.share
):
    parser.error("Shuffling tracking alone requires --shuffle_allocation with failure sampling in both roles")
if args.preserve_walk_share and (
    args.allocation != "deficit" or args.allocation_role != "clips" or args.shuffle_allocation or not args.share
):
    parser.error("Preserving the walk share requires unshuffled clip failure allocation with uniform practice")
if args.finish_clock and not (
    args.course_offsets and args.deadline == "segment" and args.hold > 0 and args.progress and not args.frozen
):
    parser.error("The finish clock requires segment deadlines, a training ladder, progress and hold rewards")
if args.vary_walk_distance and not (args.full_courses and args.course_offsets):
    parser.error("Varying walking distances requires a course ladder starting on flat terrain")
if args.vary_landings and (not args.course_offsets or args.frozen):
    parser.error("Varying landing distances requires a training ladder starting on flat terrain")
if (args.allocation_role != "both" or args.shuffle_allocation) and (
    not args.full_courses or args.allocation == "uniform"
):
    parser.error("Allocation controls require full courses and an adaptive sampler")
if args.full_courses and (
    args.schedule != "fixed"
    or args.late_clips
    or args.tracker
    or args.distill
    or args.frozen
    or args.starts == "sgs"
    or not 0 <= args.share < 0.75
):
    parser.error("Full runs require fixed roles, no course expert, and tracking share below 0.75")
if args.ledge_actor:
    if not (args.frozen and args.load and args.support_audit and args.route_preview and args.root_height == "world"):
        parser.error("Ledge relay requires a frozen world-height route policy with support auditing")
    if args.climber or args.finisher or args.lead_in or args.drop_probe or args.schedule == "credit":
        parser.error("Use the ledge relay without other controller switches or probes")
elif args.ledge_brake or args.ledge_stand or args.ledge_mask or args.ledge_command != "course":
    parser.error("Ledge command interventions require --ledge_actor")
if args.ledge_arrival and not (args.ledge_brake and args.radius > 0):
    parser.error("--ledge_arrival requires --ledge_brake and a positive goal radius")
if args.finisher and args.climber:
    parser.error("Select one handoff mode")
if (args.climber or args.finisher) and (
    not args.frozen or args.actor != "full" or args.tracker or args.schedule == "credit"
):
    parser.error("A handoff requires a single frozen full goal policy")
if args.lead_in and (not args.frozen or args.actor != "full" or args.tracker):
    parser.error("--lead_in requires frozen evaluation of a full goal policy")
if not 0 <= args.first_extra <= 1 or (args.first_extra and args.starts in ("sgs", "frontier")):
    parser.error("--first_extra requires a probability in [0, 1] and uniform course waypoints")

TASK, DEVICE = "Isaac-Parkour-G1-MDP2", "cuda:0"
START = "events.start_episode"
T, E = args.num_envs, args.eval_envs
N = T + E
RUNGS = 5
TAIL = 0.667  # [s]
# With the credit schedule, two learners with a share of the worlds each try shares on either side of the current one.
A = 2 if args.schedule == "credit" else 1
if T % A or E % A:
    parser.error("Training and evaluation world counts must each be divisible by the learner count.")
TA, EA = T // A, E // A
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True

clips = CLIPS if args.clips == "all" else tuple(f"climb_{int(clip):02d}" for clip in args.clips.split(","))
clips += tuple(f"climb_{int(clip):02d}" for clip in args.courses.split(",") if clip)
levels = tuple(args.levels.split(","))
cfg = resolve_presets(load_cfg_from_registry(TASK, "env_cfg_entry_point"), selected=("newton_mjwarp",))
cfg.sim.device, cfg.scene.num_envs, cfg.seed = DEVICE, N, args.seed
if args.triangle_pairs:
    cfg.sim.physics.collision_cfg.max_triangle_pairs = args.triangle_pairs
cfg.scene.terrain.terrain_generator = g1_terrain(clips, levels)
if args.solid_boxes:
    from course_boxes import SolidCourseTerrain

    cfg.scene.terrain.class_type = SolidCourseTerrain
cfg.task = g1_task(
    clips,
    levels,
    reference_input=args.tracker,
    root_height=args.root_height,
    actor=args.actor,
    randomize=tuple(filter(None, args.randomize.split(","))),
)
if args.finish_clock:
    quantity = cfg.task.quantities["course"]
    quantity.term = replace(quantity.term, torch=course_with_finish_clock(quantity.term.torch.compute))
cfg.task.rewards["body_pos"].params["scale"] = args.body_scale
cfg.task.terminations["foot_impact"].params["threshold"] = args.impact_limit
for name in ("unsafe_contact", "foot_impact"):
    cfg.task.terminations[name].params["grace"] = args.contact_grace
if args.contact_regions:
    # Reuse the exact threshold, sensor history and grace period before automatic reset.
    # Every additional flag must be a subset of the original unsafe-contact termination.
    regions = {
        "unsafe_trunk": "pelvis|torso_link|waist_.*",
        "unsafe_hip": ".*_hip_.*",
        "unsafe_knee": ".*_knee_link",
        "unsafe_shoulder": ".*_shoulder_.*",
    }
    if "|".join(regions.values()) != UNSAFE:
        raise ValueError("The contact diagnostic must cover exactly the unsafe links")
    unsafe_term = cfg.task.terminations["unsafe_contact"]
    for name, bodies in regions.items():
        inputs = dict(unsafe_term.inputs, body_ids=contact_forces.bodies(bodies))
        cfg.task.terminations[name] = replace(unsafe_term, inputs=inputs)
# The stiffer gains of the flat tracking task, to compare with those derived from the inertia of the motors.
STIFF = {".*_hip_.*": 100.0, ".*_knee_joint": 150.0, ".*_ankle_.*": 40.0, "waist_.*": 150.0, ".*_shoulder_.*": 40.0,
         ".*_elbow_joint": 40.0, ".*_wrist_.*": 20.0, ".*_hand_.*": 20.0}  # fmt: skip
if ROBOT_USD:
    del STIFF[".*_hand_.*"]
if args.gains == "stiff":
    cfg.scene.robot.actuators["body"].stiffness = STIFF
    cfg.scene.robot.actuators["body"].damping = {joint: args.damping * gain for joint, gain in STIFF.items()}
if args.video:
    from video import add_camera, record

    import isaaclab.sim as sim_utils

    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.6, 0.68))
    add_camera(cfg, eye=(3.0, -3.0, 1.2))
if args.probe_dynamics:
    reset = cfg.task.events["start_episode"]
    cfg.task.events["start_episode"] = replace(reset, params={**reset.params, "noise": 0.0})
if (args.match_approach or args.lift_starts) and not (args.support_starts and args.require_support):
    parser.error("Matching and lift resets need aligned practice and required support")
if args.support_starts:
    if not args.support_climbs or not args.practice_rule or args.frozen:
        parser.error("--support_starts requires paired hand-support training")
    import course_starts

    cfg.task.events["approach"] = course_starts.practice_event(cfg.task.events["start_episode"])
if args.require_support:
    if not args.support_climbs or args.frozen or args.recovery_steps < 2:
        parser.error("--require_support needs hand-support training with delayed placement credit")
    cfg.task.terminations["missed_support"] = support_termination()
env = gym.make(TASK, cfg=cfg).unwrapped
arrays = env.state.arrays
pending = arrays[mdp2.term_state(START, "pending")].torch
episode = arrays[mdp2.term_state(START, "episode")].torch
origin = arrays[mdp2.term_state("events.terrain_origin", "origin")].torch
weights = env.state.reward_weights.torch
clip_range = arrays[mdp2.term_state(START, "clip_range")].torch.long()
root_pose = arrays[mdp2.term_state(START, "clip_root_pose")].torch


def near_boxes(links, margin):
    """Return, per frame of the clip table and link of ``links``, whether the clip has the link within ``margin`` of a
    box, not the floor slab [m]; the clips are stored a level after the other."""
    bodies = arrays[mdp2.term_state(START, "clip_body_pos")].torch
    near = torch.zeros(bodies.shape[0], len(links), dtype=torch.bool, device=DEVICE)
    for index, (clip, level) in enumerate((clip, level) for clip in clips for level in levels):
        with open(os.path.join(MOTIONS_DIR, f"{clip}_z{level}.json")) as file:
            boxes = [box for box in json.load(file)["boxes"] if max(box["size"][:2]) < 10.0]
        begin, end = clip_range[index].tolist()
        points = bodies[begin:end][:, links]  # (frames, links, 3), in the tile
        for box in boxes:
            yaw = box["yaw"]
            turn = torch.tensor(
                [[math.cos(yaw), math.sin(yaw), 0.0], [-math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]],
                device=DEVICE,
            )
            local = (points - torch.tensor(box["centre"], device=DEVICE)) @ turn.T
            outside = (local.abs() - 0.5 * torch.tensor(box["size"], device=DEVICE)).clamp(min=0.0)
            near[begin:end] |= outside.norm(dim=-1) < margin
    return near


body_names = env.scene["robot"].body_names
# The frames where a clip has a hand on a box, whose hand contact reward of tracking worlds asks for the hand there.
labels = arrays[mdp2.term_state(START, "clip_hand_contact")].torch
labels.copy_(near_boxes([body_names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")], 0.08).float())
HAND_SHARE = float(labels.mean())
# The frames where a clip rests a link that must not carry the robot on a box, which goal worlds do not start on with
# --clean_starts: the unsafe limit would end them as soon as it may.
unsafe_links = [i for i, name in enumerate(body_names) if re.fullmatch(UNSAFE, name)]
UNSAFE_NEAR = near_boxes(unsafe_links, 0.05)
UNSAFE_FRAME = UNSAFE_NEAR.any(-1)
if args.clip_report:
    # Per clip and level: the share of frames with a hand on a box, and with each unsafe link on one.
    for index, (clip, level) in enumerate((clip, level) for clip in clips for level in levels):
        begin, end = clip_range[index].tolist()
        links = {
            body_names[unsafe_links[k]]: round(float(v), 2)
            for k, v in enumerate(UNSAFE_NEAR[begin:end].float().mean(0))
            if v > 0
        }
        hands = float(labels[begin:end].any(-1).float().mean())
        unsafe = float(UNSAFE_FRAME[begin:end].float().mean())
        print(f"CLIP {clip} z{level} hands {hands:.2f} unsafe {unsafe:.2f} {links}")
rewards = [op.name.removeprefix("rewards.") for op in env.mdp.term_ops if op.name.startswith("rewards.")]
# The rewards of a world that tracks a clip, of one that reaches a goal, and of both.
TRACKING = ("joint_pos", "joint_vel", "body_pos", "root_vel", "hand_contact")
tracking_rewards = torch.tensor([float(name in TRACKING) for name in rewards], device=DEVICE)
GOAL = ("goal_reached", "waypoint_reached", "failed", "is_alive", "upright")
goal_rewards = torch.tensor([float(name in GOAL) for name in rewards], device=DEVICE)
shared_rewards = 1.0 - tracking_rewards - goal_rewards
default_weights = weights[0].clone()
default_weights[rewards.index("upright")] *= args.upright
default_weights[rewards.index("action_rate_l2")] *= args.action_rate
default_weights[rewards.index("failed")] *= args.failed
default_weights[rewards.index("joint_power")] *= args.power
default_weights[rewards.index("joint_limits")] *= args.joint_limits
default_weights[rewards.index("unsafe_contact")] *= args.unsafe
default_weights[rewards.index("impact")] *= args.impact
default_weights[rewards.index("hard_contact")] *= args.hard
default_weights[rewards.index("hand_contact")] *= args.hands


def steps(seconds):
    """Return the steps of the controller in ``seconds``."""
    return round(seconds / env.step_dt)


def zeros(*shape):
    return torch.zeros(*shape, device=DEVICE)


# The clips of a column of the terrain follow each other in the clip table, a level after the other.
origins = env.scene.terrain.terrain_origins
tile_origin = torch.stack([origins[level, clip] for clip in range(len(clips)) for level in range(len(levels))])
first, last = clip_range[:, 0], clip_range[:, 1]

# A task is a clip, the frame it starts on, the frame whose root pose is its goal, and the frame after the last that
# a world tracks. The robot stands on a box in the frames where its root is upright, slow, and as high over its
# first frame as the box, less a margin: the goal is a third of a second into the longest such stretch, and a world
# tracks the clip to two thirds of a second after the goal, or to the end of the stretch. The levels of a clip have
# the same frames, so the middle level gives those of all of them.
tasks, names = [], []
# A course gives its waypoints instead: a task starts on its first and has its last for the goal.
strides = []


def climbable(clip, level):
    """Return whether no climb of the clip at the level, between surfaces one after the other, exceeds ``max_step``."""
    with open(os.path.join(MOTIONS_DIR, f"{clip}_z{level}.json")) as file:
        boxes = json.load(file)["boxes"]
    # The robot stands on the slab under the boxes, which spans the tile.
    slab = max([box["size"][2] for box in boxes if min(box["size"][:2]) >= 3.0], default=0.0)
    heights = sorted(box["size"][2] for box in boxes if min(box["size"][:2]) < 3.0)
    return not args.max_step or max(b - a for a, b in zip([slab] + heights, heights)) <= args.max_step


up_clips = {int(c) for c in args.up_clips.split(",") if c}
down_clips = {int(c) for c in args.down_clips.split(",") if c}
for c, clip in enumerate(clips):
    with open(os.path.join(MOTIONS_DIR, f"{clip}_z{levels[len(levels) // 2]}.json")) as file:
        layout = json.load(file)
    if "walking" in layout:
        if len(levels) != 1:
            parser.error("Use a single terrain level with walking references")
        tasks.append((c, first[c].item(), last[c].item() - 1, last[c].item()))
        names.append(f"{clip} z{levels[0]} walk")
        strides.append(0)
        continue
    course = layout.get("course")
    if course is not None:
        # Every level of a course has its own waypoints: a tower turns where its own boxes do.
        for row, level in enumerate(levels):
            k = c * len(levels) + row
            if not climbable(clip, level):
                continue
            with open(os.path.join(MOTIONS_DIR, f"{clip}_z{level}.json")) as file:
                course = json.load(file)["course"]
            begin = course["first"]
            goal = begin + course["stride"] * (course["waypoints"] - 1)
            assert first[k].item() + goal < last[k].item(), f"{clip} z{level}: the goal is past the clip's end"
            tasks.append((k, first[k].item() + begin, first[k].item() + goal, last[k].item()))
            names.append(f"{clip} z{level} course")
            strides.append(course["stride"])
        continue
    k = c * len(levels) + len(levels) // 2
    with open(os.path.join(MOTIONS_DIR, f"{clip}_z{levels[len(levels) // 2]}.json")) as file:
        top = max(box["size"][2] for box in json.load(file)["boxes"] if box["size"][0] < 3.0)
    pose = root_pose[first[k] : last[k]]
    stretches = standing_windows(pose, top, env.step_dt)
    if not stretches or max(stop - begin for begin, stop in stretches) < steps(0.2):
        continue
    begin, stop = max(stretches, key=lambda stretch: stretch[1] - stretch[0])
    goal = begin + min(steps(0.333), (stop - begin) // 2)
    for row, level in enumerate(levels):
        k = c * len(levels) + row
        if not climbable(clip, level):
            continue
        end = min(goal + steps(TAIL), stop - 1, last[k].item() - first[k].item() - 2) + 1
        number = int(clip.split("_")[1])
        if "up" in args.goals.split(",") and (not up_clips or number in up_clips):
            tasks.append((k, first[k].item(), first[k].item() + goal, first[k].item() + end))
            names.append(f"{clip} z{level} up")
            strides.append(0)
        down_ok = not down_clips or number in down_clips
        if "down" in args.goals.split(",") and down_ok and root_pose[last[k] - 1, 2] - root_pose[first[k], 2] < 0.2:
            # The way down starts on the last frame that stands on the box, with --down_start mid halfway through that
            # stretch, where the robot stands still rather than leaning off the edge, with first at its start, or with
            # top where the stand of the up task begins, so that turning and crouching on the box are part of it.
            down = {
                "last": stretches[-1][1] - 1,
                "mid": (stretches[-1][0] + stretches[-1][1]) // 2,
                "first": stretches[-1][0],
                "top": begin,
            }[args.down_start]
            tasks.append((k, first[k].item() + down, last[k].item() - 1, last[k].item()))
            names.append(f"{clip} z{level} down")
            strides.append(0)
        if "updown" in args.goals.split(",") and down_ok and root_pose[last[k] - 1, 2] - root_pose[first[k], 2] < 0.2:
            # The whole clip in one episode: on the box and back down to where the clip ends.
            tasks.append((k, first[k].item(), last[k].item() - 1, last[k].item()))
            names.append(f"{clip} z{level} updown")
            strides.append(0)
tasks = torch.tensor(tasks, device=DEVICE)
walking = torch.tensor([name.endswith(" walk") for name in names], device=DEVICE)
descent = torch.tensor([name.endswith(" down") for name in names], device=DEVICE)
if args.uniform_down_starts and not descent.any():
    parser.error("No descent tasks available at these clip IDs and levels")
# Count actual tracking resets by frame. Task probabilities alone cannot distinguish
# a reset before a step down from one that starts with both feet already on the floor.
down_windows = {
    name: (begin, goal) for name, (_, begin, goal, _) in zip(names, tasks.tolist()) if name.endswith(" down")
}
tracking_starts = torch.zeros(len(root_pose), device=DEVICE, dtype=torch.long)
stride = torch.tensor(strides, device=DEVICE)
WAYPOINTS = ((tasks[:, 2] - tasks[:, 1]) // stride.clamp(min=1)).clamp(min=1)
if args.joint_tracker and not args.practice_rule and ((stride > 0) & (WAYPOINTS > 1)).any():
    parser.error("Standalone joint tracking accepts only single-obstacle goals")
# The waypoints a world on a course heads for from each rung: rung r starts on waypoint r, the last on the first.
first_waypoint = torch.arange(RUNGS, device=DEVICE) % (RUNGS - 1)
SEGMENTS = (WAYPOINTS[:, None] - torch.minimum(first_waypoint[None], WAYPOINTS[:, None] - 1)).float()
TASKS = len(tasks)
# The tasks that the training worlds get, and the share of them that each has: of the goal worlds, then of the
# tracking worlds.
held_levels = [f" z{level} " for level in args.holdout_levels.split(",") if level]
held_clips = [f"climb_{int(clip):02d} " for clip in args.holdout_clips.split(",") if clip]
seen = torch.tensor([not any(part in name for part in held_levels + held_clips) for name in names], device=DEVICE)
# Tasks on levels without a clip of their own have a first frame and a goal only: no tracking worlds, and every world
# starts on the first frame.
goal_only = torch.tensor([any(f" z{level} " in name for level in args.goal_only_levels.split(",") if level)
                          for name in names], dtype=torch.bool, device=DEVICE)  # fmt: skip
goal_only |= stride > 0
# A curriculum of tasks: the late clips (say, courses that add a leg) join once the others are learned in part.
late = torch.tensor([any(f"climb_{int(c):02d} " in name for c in args.late_clips.split(",") if c) for name in names],
                    device=DEVICE)  # fmt: skip
kind_seen = torch.stack([seen & ~late, seen & ~goal_only & ~late])
if args.preserve_walk_share and not ((walking & kind_seen[1]).any() and (~walking & kind_seen[1]).any()):
    parser.error("Preserving the walk share requires both walking and non-walking training clips")
task_shares = kind_seen.float() / kind_seen.sum(1, keepdim=True)
# The share of the worlds of a task that start on each stretch of the way to its goal, between two rungs.
stretch_shares = torch.full((TASKS, RUNGS - 1), 1.0 / (RUNGS - 1), device=DEVICE)
# How often the teacher stands at the goal of every task from its first frame.
teachable = torch.ones(TASKS, device=DEVICE)
if args.teacher_log:
    with open(args.teacher_log) as file:
        teacher_log = json.load(file)
    by_task = {name: rungs[0] for name, rungs in zip(teacher_log["tasks"], teacher_log["history"][-1]["eval/tasks"])}
    teachable = torch.tensor([by_task.get(name, 0.0) for name in names], device=DEVICE)

# Success Guided Sampling (arXiv 2610.12465) of the starts of the goal worlds on courses. A start is a course, the
# waypoint the world starts on, and whether it starts there displaced, which only the first waypoint does: its slot
# is the waypoint, or WMAX for the displaced first. Each keeps its last outcomes, whether the world finished the
# course; a start without any counts as one at the target success, so that each is tried early on.
course_tasks = (stride > 0).nonzero().flatten()
if args.drop_audit:
    # Geometry in tile coordinates. The forward axis of each drop box points toward its landing.
    geometry = zeros(TASKS, 5)
    for i in course_tasks.tolist():
        clip, level, _ = names[i].split()
        with open(os.path.join(MOTIONS_DIR, f"{clip}_{level}.json")) as file:
            layout = json.load(file)
        if layout["course"]["waypoints"] != 3 or len(layout["boxes"]) != 2:
            parser.error("A drop audit requires a single box on a slab")
        slab, box = layout["boxes"]
        direction = torch.tensor([math.cos(box["yaw"]), math.sin(box["yaw"])], device=DEVICE)
        geometry[i, :2] = torch.tensor(box["centre"][:2], device=DEVICE) + 0.5 * box["size"][0] * direction
        geometry[i, 2] = slab["centre"][2] + 0.5 * slab["size"][2]
        geometry[i, 3:] = direction
    if args.drop_distance is not None:
        # Change only the commanded final XY before reset and before building the hold observer.
        set_drop_targets(root_pose, tasks[course_tasks, 2], geometry[course_tasks], args.drop_distance)
WMAX = int(WAYPOINTS[course_tasks].max().item()) if len(course_tasks) else 1
slots = torch.arange(WMAX + 1, device=DEVICE)
sgs_valid = ((slots[None] < WAYPOINTS[course_tasks, None]) | (slots[None] == WMAX)) & seen[course_tasks, None]
sgs_outcomes = torch.zeros(len(course_tasks), WMAX + 1, args.sgs_history, device=DEVICE)
sgs_count = torch.zeros(len(course_tasks), WMAX + 1, device=DEVICE)
# The start of every world's running and next episode on a course, as an index into the flat starts, or -1.
sgs_next, sgs_running = (torch.full((T,), -1, dtype=torch.long, device=DEVICE) for _ in range(2))


# Conditional on a course, prioritize starts where reaching the next waypoint is uncertain.
# A prior of one pass and one failure keeps unvisited starts eligible.
if args.transition_weight < 0 or (args.transition_weight and args.starts != "frontier"):
    parser.error("--transition_weight must be nonnegative and requires --starts frontier")
if args.starts == "frontier":
    valid_start = torch.arange(WMAX, device=DEVICE)[None] < WAYPOINTS[:, None]
    start_weights = valid_start.float()
    start_counts = zeros(3, TASKS * WMAX)
    transition_gap = zeros(TASKS, WMAX)
    initial_slot = torch.zeros(T, dtype=torch.long, device=DEVICE)
    pending_slot = torch.zeros_like(initial_slot)
    if args.stop_practice:
        pending_stop = torch.zeros(T, device=DEVICE, dtype=torch.bool)
        running_stop = torch.zeros_like(pending_stop)


def sgs_weights():
    """Return the probabilities of the starts: the Beta kernel of SGS, floored, through a softmax at a temperature."""
    filled = sgs_count.clamp(max=args.sgs_history)
    p = torch.where(filled > 0, sgs_outcomes.sum(-1) / filled.clamp(min=1.0), torch.full_like(filled, args.sgs_target))
    t, kappa, eps = args.sgs_target, args.sgs_kappa, args.sgs_floor
    w = ((p + eps) ** (kappa * t) * (1.0 - p + eps) ** (kappa * (1.0 - t))).clamp(min=eps)
    logits = torch.log(w + eps) / max(args.sgs_temperature, 1.0)
    return torch.softmax(torch.where(sgs_valid, logits, -torch.inf).flatten(), 0)


def sgs_record(worlds, success):
    """Keep the outcome of the episodes of the training worlds in ``worlds`` that ran from a start of a course."""
    index = sgs_running[worlds]
    index, success = index[index >= 0], success[worlds][index >= 0]
    if len(index):
        slot = (sgs_count.view(-1)[index] % args.sgs_history).long()
        sgs_outcomes.view(-1, args.sgs_history)[index, slot] = success
        sgs_count.view(-1).index_add_(0, index, torch.ones_like(success))


# Of every world: the kind of its running episode and of its next one. Kind 1 tracks a clip, kind 0 reaches a goal.
# The training worlds come first, a block per learner, then the evaluation worlds, a block per learner.
meta = {
    name: torch.zeros(N, dtype=torch.long, device=DEVICE)
    for name in ("kind", "next_kind", "tile", "next_tile", "task", "next_task")
}
arm = torch.cat([torch.arange(T, device=DEVICE) // TA, torch.arange(E, device=DEVICE) // EA])
train = [slice(a * TA, (a + 1) * TA) for a in range(A)]
evals = [slice(T + a * EA, T + (a + 1) * EA) for a in range(A)]
# Every learner evaluates the same tasks from the same rungs.
ladder = torch.tensor([int(value) for value in args.ladder.split(",")], device=DEVICE)
if TASKS * len(ladder) > EA:
    parser.error(f"Use at least --eval_envs {A * TASKS * len(ladder)} to cover every task and ladder entry.")
if args.frozen and EA % (TASKS * len(ladder)):
    parser.error(f"Balanced frozen evaluation requires --eval_envs in multiples of {A * TASKS * len(ladder)}.")
if args.course_trace and args.trace_replicas * TASKS * len(ladder) > EA:
    parser.error("--trace_replicas exceeds the number of complete evaluation grids")
slot = torch.arange(E, device=DEVICE) % EA
rung, eval_task = ladder[slot % len(ladder)], (slot // len(ladder)) % TASKS
paired = None
if args.practice_rule:
    observers = TASKS * len(ladder)
    if observers >= E or (E - observers) % practice.COPIES:
        parser.error("Reserve one evaluation ladder followed by complete six-world training groups")
    paired_rows = slice(T + observers, N)
    observer_mask = slot < observers
base = {"credit": 1.0 - args.delta, "fixed": args.share, "deficit": args.share}.get(args.schedule, 1.0)
shares = torch.full((A,), base, device=DEVICE)
if args.schedule == "credit":
    shares[0], shares[1] = base + args.delta, base - args.delta
# A reset probability and the resulting fraction of transitions differ when episode lengths vary.
full_count = 0
finish_clock = None
terrain_ladder = None
matching = None
transfer = None
allocation_score = torch.zeros_like(task_shares)
if args.shuffle_allocation:
    shuffle_rng = torch.Generator(device=DEVICE).manual_seed(args.seed + 1_000_000)
if args.full_courses:
    # Keep all methods on identical budgets. Whole-course worlds use the same goal
    # objective as practice worlds, but always start on the ground at waypoint zero.
    ids = [int(c) for c in args.full_courses.split(",")]
    targets = [i for i, name in enumerate(names) if int(name.split()[0].split("_")[1]) in ids]
    full_count = T // 4
    if len(targets) != len(ids) or len(set(ids)) != len(ids) or not full_count or full_count % len(ids):
        parser.error("Use unique full course IDs at one level, evenly dividing a quarter of the training worlds")
    if not (seen[targets] & (stride[targets] > 0)).all():
        parser.error("Only training courses can supply full runs")
    full_tasks = torch.tensor(targets, device=DEVICE).repeat(full_count // len(targets))
    if args.finish_clock:
        legs = torch.zeros_like(WAYPOINTS)
        legs[targets] = WAYPOINTS[targets]
        finish_clock = FinishClock(legs, steps(args.segment), full_count)
    is_tower = root_pose[tasks[:, 2], 2] > root_pose[tasks[:, 1], 2] + 0.2
    if is_tower[full_tasks].sum() * 2 != full_count:
        parser.error("Provide equal numbers of lines and towers for full runs")
    full_stats = zeros(3, 2)
    full_family = is_tower[full_tasks].long()
    if args.course_offsets:
        offsets = [int(x) for x in args.course_offsets.split(",")]
        if offsets[-1] != 0 or len(set(offsets)) != len(offsets):
            parser.error("Use distinct offsets ending in zero")
        indices = {int(name.split()[0].split("_")[1]): i for i, name in enumerate(names) if name.endswith(" course")}
        numbers = [int(names[i].split()[0].split("_")[1]) for i in targets]
        variants = [[indices[number + offset] for number in numbers] for offset in offsets]
        stages = torch.tensor(variants, device=DEVICE)
        if not seen[stages].all() or stages.unique().numel() != stages.numel():
            parser.error("The terrain curriculum needs disjoint training courses at every level")
        terrain_ladder = CourseLadder(stages.repeat(1, full_count // len(ids)), is_tower, kind_seen)
        if args.vary_landings:
            lines = stages[1:, ~is_tower[stages[-1]]]
            vary_landings(root_pose, tasks[lines, 1], stride[lines], WAYPOINTS[lines], args.radius)
        if args.allocation == "height":
            if args.fixed_walk and not (walking & kind_seen[1]).any():
                parser.error("The static control requires walking references")
            matching = HeightMatching.from_layouts(MOTIONS_DIR, names, stages, kind_seen[1], WMAX)
        if args.vary_walk_distance:
            flat_tasks = torch.zeros_like(seen)
            for index in stages[0].tolist():
                clip, level, _ = names[index].split()
                with open(os.path.join(MOTIONS_DIR, f"{clip}_{level}.json")) as file:
                    if len(json.load(file)["boxes"]) != 1:
                        parser.error("Varying walking distances requires a first level with only a floor slab")
            flat_tasks[stages[0]] = True
            walk_radius = max(args.radius, cfg.task.quantities["course"].params["radius"])
        kind_seen = terrain_ladder.mask()
        task_shares.copy_(kind_seen.float() / kind_seen.sum(1, keepdim=True))
        full_tasks.copy_(terrain_ladder.routes())
transition_counts = torch.zeros((2, TASKS), dtype=torch.long, device=DEVICE)
replay = {}
if args.replay_allocation:
    with open(args.replay_allocation) as file:
        donor = json.load(file)
    config = donor["args"]
    if (args.schedule, args.allocation) != ("fixed", "uniform") or args.late_clips:
        parser.error("Replay requires fixed, uniform sampling without a late curriculum")
    if config["seed"] == args.seed or donor["tasks"] != names or donor["seen"] != seen.tolist():
        parser.error("Replay requires another seed with identical tasks and train split")
    keys = ["num_envs", "steps", "iterations", "interval", "log_interval", "starts"]
    if full_count:
        # Replay task selection only. All methods still adapt their own waypoint starts.
        if config["schedule"] != "fixed" or config["allocation"] not in ("transfer", "deficit", "progress"):
            parser.error("Full-course replay requires a donor with adaptive task probabilities and fixed roles")
        if config.get("allocation_role", "both") != "both" or config.get("shuffle_allocation"):
            parser.error("Replay requires a donor that adapted both roles")
        keys.extend(["full_courses", "share", "transition_weight", "recovery_credit", "load", "teacher"])
    elif args.starts != "uniform" or config["schedule"] != "deficit" or config["allocation"] != "deficit":
        parser.error("Replay requires a joint deficit run with uniform starts")
    for key in keys:
        if config[key] != getattr(args, key):
            parser.error(f"Mismatched replay setting {key}")
    if args.interval != args.log_interval or args.iterations % args.interval:
        parser.error("Replay needs one complete log row per allocation interval")
    for row in donor["history"]:
        if full_count and not math.isclose(row["share"], args.share, abs_tol=1e-6):
            parser.error("A replay donor changed the fixed tracking share")
        replay_weights = torch.tensor(row["task_shares"], device=DEVICE)
        if (
            replay_weights.shape != task_shares.shape
            or not (replay_weights >= 0).all()
            or replay_weights[~kind_seen].any()
        ):
            parser.error("Invalid replay task weights")
        if not torch.allclose(replay_weights.sum(1), torch.ones(2, device=DEVICE)) or not 0 <= row["share"] <= 1:
            parser.error("Invalid replay probabilities")
        replay[row["iteration"] - args.interval] = (row["share"], replay_weights)
    if len(replay) != len(donor["history"]) or sorted(replay) != list(range(0, args.iterations, args.interval)):
        parser.error("Incomplete replay history")
    shares.fill_(replay[0][0])
    task_shares.copy_(replay[0][1])
gamma = zeros(T)
offset_range = torch.tensor([args.offset, args.offset, args.turn], device=DEVICE)


def write_episodes(task, frame, tracks, offset, index):
    """Return the episodes of worlds that start on ``frame`` of ``task``, tracking the clip where ``tracks`` is one."""
    goal = task[:, 2]
    values = zeros(len(frame), pending.shape[1])
    # The clip of a task ends a little after its goal: a world that tracks it then holds its last frame.
    values[:, 0], values[:, 1], values[:, 2] = frame, task[:, 3], goal
    values[:, 3] = tracks * args.lookahead + (1.0 - tracks) * 1.0e6
    values[:, 4] = tracks * args.lost**2 + (1.0 - tracks) * 1.0e9
    values[:, 5] = (1.0 - tracks) * args.radius
    # A goal world has the time that the clip takes to its goal and some, and a tracking world as much: it holds the
    # last frame of its clip for as long as a goal world may stand at the goal.
    # A walking window can end mid-stride. Avoid asking the tracker to hold that moving pose.
    tail = (~walking[index]) * steps(args.extra)
    values[:, 6] = tracks * (goal - frame + tail) + (1.0 - tracks) * 1.0e9
    values[:, 7] = tracks * 1.0e9 + (1.0 - tracks) * (goal - frame + steps(args.extra))
    values[:, 8:11] = offset
    # On a course, the goal steps through the waypoints after the one it starts on, with time for each.
    gap = stride[index]
    on_course = gap > 0
    left = (goal - frame) // gap.clamp(min=1)
    values[:, 7] = torch.where(on_course, steps(args.segment) * left.float(), values[:, 7])
    values[:, 11] = gap
    if args.deadline == "segment":
        # A world on a course has the time of a waypoint for each: reaching one gives it the time of the next.
        values[:, 7] = torch.where(on_course, float(steps(args.segment)), values[:, 7])
        values[:, 12] = on_course * float(steps(args.segment))
        if finish_clock is not None and index is not eval_task:
            # Only full starts at the top of the ladder use the extended last leg.
            renewal = values[:full_count, 12]
            renewal.masked_fill_(finish_clock.legs[index[:full_count]] > 0, -float(steps(args.segment)))
    # A course spans its tile: a world leaves it near the edge, and other tasks 3.5 m from the middle.
    values[:, 13] = torch.where(on_course, 0.5 * TILE_SIZE - 0.3, 3.5)
    # Links that must not carry the robot end a goal world's episode past the unsafe limit once the schedule allows
    # (an evaluation world always), a tracking world's only with --unsafe_track; a tracking world's hands and feet
    # end it when they lose the clip's height.
    limit = args.unsafe_limit if args.unsafe_limit < 1.0e8 else 0.0
    goal_limit = limit if (index is eval_task or k >= args.unsafe_after) else 0.0
    values[:, 14] = tracks * (limit if args.unsafe_track else 0.0) + (1.0 - tracks) * goal_limit
    values[:, 15] = tracks * args.ee_lost
    return values


def course_start(index, waypoint):
    """Return the frame of ``waypoint`` of the course tasks in ``index``, the first frame of the others."""
    task = tasks[index]
    last = (task[:, 2] - task[:, 1]) // stride[index].clamp(min=1)
    return task[:, 1] + stride[index] * torch.minimum(waypoint, (last - 1).clamp(min=0))


approaches = None
if args.support_climbs:
    ledge_table = course_ledges(MOTIONS_DIR, names, tasks, stride, root_pose)
if args.support_starts:
    examples, paths = course_starts.library(
        MOTIONS_DIR, ROBOT_USD, names, tasks.tolist(), seen.tolist(), match=args.match_approach, lift=args.lift_starts
    )
    placement = arrays[mdp2.term_state("events.approach", "placement")].torch
    exits = None
    if args.landing_clips:
        wanted = {f"climb_{int(clip):02d}" for clip in args.landing_clips.split(",")}
        exits = torch.full_like(tasks[:, 2], -1)
        for task_id, *_ in examples:
            clip = names[task_id].split()[0]
            if clip in wanted:
                exits[task_id] = tasks[task_id, 2]
        if not (exits >= 0).any():
            parser.error("No training ascents matched the requested landing clips")
    approaches = course_starts.PracticeStarts(placement, examples, ledge_table, T, full_count, args.seed, exits=exits)


if full_count or args.joint_tracker:
    fixed_kind = (torch.arange(T, device=DEVICE) >= T - round(T * args.share)).long()


def draw():
    """Write the next episode of every world.

    A training world tracks a clip with the share of its learner, and starts on a frame of its task before the goal.
    A goal world may start on the first frame instead, away from where the clip starts. The evaluation worlds of a
    task start on the first frame of the task and on frames a quarter, a half, and three quarters of the way to the
    goal, and, on the last rung, on the first frame, away from where the clip starts.
    """
    if full_count or args.joint_tracker:
        kind = fixed_kind
    else:
        kind = (torch.rand(T, device=DEVICE) < shares[arm[:T]]).long()
    drawn = torch.multinomial(task_shares, T, replacement=True)
    drawn = torch.where(kind == 1, drawn[1], drawn[0])
    if full_count:
        drawn[:full_count] = full_tasks
    task = tasks[drawn]
    begin, goal = task[:, 1], task[:, 2]
    way = torch.rand(T, device=DEVICE)
    if args.starts in ("loss", "frontier"):
        # A stretch of the way to the goal, drawn by the episodes that it loses, and a frame in it.
        stretch = torch.multinomial(stretch_shares[drawn], 1).squeeze(1)
        adaptive = (stretch + way) / (RUNGS - 1)
        if args.uniform_down_starts:
            way = torch.where((kind == 1) & descent[drawn], way, adaptive)
        else:
            way = adaptive
    frame = begin + (way * (goal - begin - steps(0.167))).long()
    if args.clean_starts:
        # A goal world draws again, up to four times, a frame that rests an unsafe link on a box; then starts at the
        # first frame of its task.
        for _ in range(4):
            bad = (kind == 0) & UNSAFE_FRAME[frame]
            way = torch.rand(T, device=DEVICE)
            frame = torch.where(bad, begin + (way * (goal - begin - steps(0.167))).long(), frame)
        frame = torch.where((kind == 0) & UNSAFE_FRAME[frame], begin, frame)
    away = (kind == 0) & (torch.rand(T, device=DEVICE) < args.away)
    frame = torch.where(away | goal_only[drawn], begin, frame)
    # A world on a course starts on any waypoint but the last, displaced only on the floor at the first.
    waypoint = (torch.rand(T, device=DEVICE) * WAYPOINTS[drawn]).long()
    if args.starts == "frontier":
        waypoint = torch.multinomial(start_weights[drawn], 1).squeeze(1)
    if args.first_extra:
        waypoint = torch.where(torch.rand(T, device=DEVICE) < args.first_extra, 0, waypoint)
    waypoint[:full_count] = 0
    if args.starts == "frontier":
        pending_slot.copy_(drawn * WMAX + waypoint)
    on_course = stride[drawn] > 0
    frame = torch.where(on_course, course_start(drawn, waypoint), frame)
    away &= ~on_course | (waypoint == 0)
    if args.starts == "sgs":
        # Goal worlds on a course take their course, waypoint and displacement from SGS instead.
        sgs = (kind == 0) & on_course
        start_index = torch.multinomial(sgs_weights(), T, replacement=True)
        course, slot = start_index // (WMAX + 1), start_index % (WMAX + 1)
        drawn = torch.where(sgs, course_tasks[course], drawn)
        task = tasks[drawn]
        waypoint = torch.where(slot == WMAX, 0, slot)
        frame = torch.where(sgs, course_start(drawn, waypoint), frame)
        away = torch.where(sgs, slot == WMAX, away)
        sgs_next.copy_(torch.where(sgs, start_index, -1))
    sample = torch.rand(T, 3, device=DEVICE)
    offset = away[:, None] * (2.0 * sample - 1.0) * offset_range
    if args.vary_walk_distance:
        # Reuse the unused x draw of a non-displaced start. The other worlds retain
        # the same random stream, training layout and start distribution.
        eligible = flat_tasks[drawn] & ~away & (kind == 0)
        eligible[:full_count] = False
        target = torch.minimum(frame + stride[drawn], task[:, 2])
        segment = root_pose[target, :2] - root_pose[frame, :2]
        offset = vary_walk_distance(offset, eligible, segment, sample[:, 0], walk_radius)
    if args.stop_practice:
        stop = on_course & (frame + stride[drawn] < task[:, 2]) & (torch.rand(T, device=DEVICE) < 0.5)
        stop[:full_count] = False
        if args.starts == "frontier":
            pending_stop.copy_(stop)
        task[:, 2] = torch.where(stop, frame + stride[drawn], task[:, 2])
    pending[:T] = write_episodes(task, frame, kind.float(), offset, drawn)
    if approaches is not None:
        approaches.draw(
            torch.minimum(frame + stride[drawn], task[:, 2]), on_course & (kind == 0), task_shares[1], departure=frame
        )
    origin[:T] = tile_origin[task[:, 0]]
    meta["next_task"][:T] = drawn
    meta["next_kind"][:T] = kind
    meta["next_tile"][:T] = task[:, 0]

    task = tasks[eval_task]
    begin, goal = task[:, 1], task[:, 2]
    frame = begin + (rung % (RUNGS - 1)) * (goal - begin - steps(0.167)) // (RUNGS - 1)
    frame = torch.where((rung == RUNGS - 1) | goal_only[eval_task], begin, frame)
    # On a course, rung r starts on waypoint r, and the last rung on the first, displaced.
    on_course = stride[eval_task] > 0
    frame = torch.where(on_course, course_start(eval_task, rung % (RUNGS - 1)), frame)
    offset = (rung == RUNGS - 1)[:, None] * (2.0 * torch.rand(E, 3, device=DEVICE) - 1.0) * offset_range
    offset *= (~on_course | (rung % (RUNGS - 1) == 0))[:, None]
    pending[T:] = write_episodes(task, frame, zeros(E), offset, eval_task)
    origin[T:] = tile_origin[task[:, 0]]
    meta["next_tile"][T:] = task[:, 0]


def start(worlds):
    """Give the worlds in the mask ``worlds``, which just reset, the rewards of the kind of their new episode."""
    if approaches is not None:
        approaches.start(worlds[:T])
    meta["task"].copy_(torch.where(worlds, meta["next_task"], meta["task"]))
    meta["kind"].copy_(torch.where(worlds, meta["next_kind"], meta["kind"]))
    meta["tile"].copy_(torch.where(worlds, meta["next_tile"], meta["tile"]))
    if args.starts == "frontier":
        initial_slot.copy_(torch.where(worlds[:T], pending_slot, initial_slot))
        if args.stop_practice:
            running_stop.copy_(torch.where(worlds[:T], pending_stop, running_stop))
    sgs_running.copy_(torch.where(worlds[:T], sgs_next, sgs_running))
    tracks = (meta["kind"] == 1).float()[:, None]
    if down_windows:
        starts_down = worlds[:T] & descent[meta["task"][:T]] & (meta["kind"][:T] == 1)
        tracking_starts.index_add_(0, episode[:T, 0].long(), starts_down.long())
    kind_weights = default_weights * (tracks * tracking_rewards + (1.0 - tracks) * goal_rewards + shared_rewards)
    weights.copy_(torch.where(worlds[:, None], kind_weights, weights))
    gamma.copy_(tracks[:T, 0] * args.gamma_track + (1.0 - tracks[:T, 0]) * args.gamma_goal)


stage = arrays[mdp2.term_state("quantities.course", "stage")].torch


def attach_preview(observations):
    """Give both networks the same route command. The current goal remains unchanged."""
    if not args.route_preview:
        return observations
    preview = practice.route_preview(root_pose, episode, stage)
    return {name: torch.cat((values, preview), dim=1) for name, values in observations.items()}


k = 0  # The iteration, which the training loop advances; the unsafe schedule reads it.
draw()
obs = attach_preview(env.reset()[0])
start(torch.ones(N, dtype=torch.bool, device=DEVICE))


def make_learner(rows, width, imitation=False):
    """Keep actions, returns and running statistics local to the policy that controlled each row."""
    ppo = HybridPPO(
        width,
        env.mdp.action_dim,
        rows.stop - rows.start,
        DEVICE,
        args.hidden,
        args.steps,
        epochs=args.epochs,
        minibatches=args.minibatches,
        lr=args.lr,
        max_lr=args.max_lr,
        kl=args.kl,
        lam=args.lam,
        clip=args.clip,
        value_coef=args.value_coef,
        entropy=args.entropy,
        init_std=args.init_std,
        critic_dim=obs["critic"].shape[1],
        kinds=meta["kind"][rows],
        kind_norm=args.kind_norm,
        imitation=imitation,
    )
    ppo.gamma = gamma[rows]
    ppo.imitation_coef.fill_(args.imitation)
    return ppo


split = None
if args.joint_tracker:
    body = env.scene["robot"]
    split = practice.TrackingSplit(
        T,
        obs["policy"].shape[1],
        obs["critic"].shape[1],
        len(body.joint_names) + 3 * body.num_bodies,
        env.mdp.action_dim,
        3 if args.route_preview else 0,
        tracking_worlds=round(T * args.share),
    )
    train[0] = split.student
imitate = args.teacher is not None or args.distill is not None or args.motion_feedback or split is not None
learners = [make_learner(rows, obs["policy"].shape[1], imitate) for rows in train]
if split is not None:
    guide = make_learner(split.tracker, split.width)
    guide_stats = zeros(2, 3)
    guide_targets = zeros(train[0].stop, env.mdp.action_dim)
    guide_weights = zeros(train[0].stop)
    if args.joint_tracker != "disabled":
        guide_weights[split.labels] = 1.0
if args.allocation == "transfer":
    reference = full_family if terrain_ladder is not None else is_tower[full_tasks]
    transfer = CourseTransfer(learners[0], torch.arange(full_count, device=DEVICE), reference, TASKS)
if args.load:
    for ppo in learners:
        ppo.agent.load_state_dict(torch.load(args.load))
# The learners start from the same policy.
for ppo in learners[1:]:
    ppo.agent.load_state_dict(learners[0].agent.state_dict())

# A tracker observes the frame that its world tracks, which ends the critic's observations, in place of the last
# action, which ends the policy's, and corrects the joint positions of that frame, which start the frame.
ACTIONS = env.mdp.action_dim
robot = env.scene["robot"]
moved = [joint for joint, name in enumerate(robot.joint_names) if "_hand_" not in name]
default_joint_pos = robot.data.default_joint_pos.torch[0, moved]


def per_joint(table):
    """Return the value of ``table``, which maps expressions of joint names to values, for each moved joint."""
    names = [robot.joint_names[joint] for joint in moved]
    return torch.tensor([next(v for k, v in table.items() if re.fullmatch(k, name)) for name in names], device=DEVICE)


# A unit of action moves the target of a joint by a quarter of the angle at which its gain gives its largest
# torque. A tracker corrects the frame it tracks by a part of that.
UNIT = 0.25 * per_joint(EFFORT) / per_joint(STIFF if args.gains == "stiff" else STIFFNESS)
RESIDUAL = torch.full_like(UNIT, args.residual_rad) if args.residual_rad else args.residual * UNIT
SCALE = RESIDUAL if args.tracker else torch.full_like(UNIT, args.action_scale)
teacher = None
if args.teacher:
    tracker = torch.load(args.teacher)
    # The critic holds the observations of a full policy, the episode, and the frame that a tracker observes.
    REFERENCE = len(robot.joint_names) + 3 * robot.num_bodies
    FULL = obs["critic"].shape[1] - 3 - REFERENCE
    assert tracker["obs.mean"].numel() == FULL - ACTIONS + REFERENCE
    hidden = [layer.shape[0] for name, layer in tracker.items() if name.startswith("actor.") and layer.dim() == 2][:-1]
    teacher = Agent(tracker["obs.mean"].numel(), ACTIONS, hidden, args.init_std, obs["critic"].shape[1])
    teacher.to(DEVICE).load_state_dict(tracker)


expert = tower_expert = None
if args.tower_expert and not args.distill:
    parser.error("--tower_expert requires --distill for the horizontal courses")
if args.distill:
    # As PHP distills its experts: the policy acts, a full policy that the critic's observations start with labels
    # every world, and the weight of its labels falls from one to a tenth over the first ``distill_half`` of the
    # iterations while that of PPO rises. The student starts from the expert's critic, which reads the same.
    state = torch.load(args.distill)
    REFERENCE = len(robot.joint_names) + 3 * robot.num_bodies
    FULL = obs["critic"].shape[1] - 3 - REFERENCE
    assert state["obs.mean"].numel() == FULL
    hidden = [layer.shape[0] for name, layer in state.items() if name.startswith("actor.") and layer.dim() == 2][:-1]
    expert = Agent(FULL, ACTIONS, hidden, args.init_std, obs["critic"].shape[1]).to(DEVICE)
    expert.load_state_dict(state)
    if args.tower_expert:
        # Only the training label depends on the complete path. Neither task IDs nor future waypoints enter the actor.
        tower = (stride > 0) & (root_pose[tasks[:, 2], 2] > root_pose[tasks[:, 1], 2] + 0.2)
        tower_expert = Agent(FULL, ACTIONS, hidden, args.init_std, obs["critic"].shape[1]).to(DEVICE)
        tower_expert.load_state_dict(torch.load(args.tower_expert, map_location=DEVICE, weights_only=True))
    if not args.load:
        for ppo in learners:
            for name in ("critic", "critic_obs", "returns"):
                getattr(ppo.agent, name).load_state_dict(getattr(expert, name).state_dict())


# The style of goal worlds (Adversarial Motion Priors, arXiv 2104.02180): a discriminator tells the transitions of the
# clips from those of the goal worlds, and a goal world is rewarded by how much its transition looks like a clip's.
# A transition is two successive poses at the control rate, which is the rate of the clips. A pose is the moved joints
# and the positions of the hands, elbows, knees, feet and torso from the pelvis, in the frame of the pelvis's heading
# (from the line between the hips), so that it reads the same in the simulation and in the clips. With --style_scene,
# a pose also holds where the scene is from each key body and the pelvis: the vector to the nearest surface of a box
# or of the floor, cut at the range, in the same frame: the relations of body and scene that the clips' retargeting
# keeps. The discriminator then judges a pose in its place, such as a hand on a box. InterPhys (arXiv 2302.00883) and
# PhysHSI (arXiv 2510.11072) give theirs the pose of one object instead; here nothing names an object, a body's
# contact or a task, and any number of surfaces, an object to carry among them, read the same.
STYLE_BODIES = [robot.body_names.index(name) for name in (
    "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_elbow_link", "right_elbow_link",
    "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")]  # fmt: skip
HIPS = [robot.body_names.index("left_hip_roll_link"), robot.body_names.index("right_hip_roll_link")]


def tile_boxes():
    """The boxes of every tile, padded: centres (tiles, boxes, 3), half sizes (empty for padding), and yaws."""
    tiles = [[] for _ in range(len(clips) * len(levels))]
    for c, clip in enumerate(clips):
        for row, level in enumerate(levels):
            with open(os.path.join(MOTIONS_DIR, f"{clip}_z{level}.json")) as file:
                tiles[c * len(levels) + row] = json.load(file)["boxes"]
    most = max(len(boxes) for boxes in tiles)
    centre, half, yaw = zeros(len(tiles), most, 3), zeros(len(tiles), most, 3), zeros(len(tiles), most)
    centre[..., 2] = -100.0
    for k, boxes in enumerate(tiles):
        for b, box in enumerate(boxes):
            centre[k, b] = torch.tensor(box["centre"], device=DEVICE)
            half[k, b] = 0.5 * torch.tensor(box["size"], device=DEVICE)
            yaw[k, b] = box["yaw"]
    return centre, half, yaw


def scene_vectors(points, tile):
    """The vectors from ``points`` (n, p, 3), from the origin of their ``tile`` (n), to the nearest surface, cut at
    the range of --style_scene: the nearest point of a box (the point itself inside one) or of the floor."""
    centre, half, yaw = (value[tile][:, None] for value in SCENE)
    rel = points[:, :, None] - centre
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y = c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]
    local = torch.stack([x, y, rel[..., 2]], -1)
    step = torch.maximum(torch.minimum(local, half), -half) - local
    step = torch.stack([c * step[..., 0] - s * step[..., 1], s * step[..., 0] + c * step[..., 1], step[..., 2]], -1)
    floor = torch.cat([torch.zeros_like(points[..., :2]), -points[..., 2:].clamp(min=0.0)], -1)
    step = torch.cat([step, floor[:, :, None]], dim=2)
    nearest = step.norm(dim=-1).argmin(dim=-1)
    step = step.gather(2, nearest[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    return step * (args.style_scene / step.norm(dim=-1, keepdim=True).clamp(min=args.style_scene))


@torch.no_grad()
def audit_exits(model, state, tile, reference):
    """Use an actor only for frozen evaluation. The dynamics model never trains on its actions."""
    import probe_course_exits as exits
    from probe_motion_dynamics import STEPS

    ppo = learners[0]
    ppo.agent.load_state_dict(torch.load(args.exit_actor, map_location=DEVICE, weights_only=True))
    ppo.agent.eval()
    course_stage = arrays[mdp2.term_state("quantities.course", "stage")].torch
    layouts = torch.tensor([names.index(f"climb_{i} z0.8 course") for i in range(8200, 8224)], device=DEVICE)
    if seen[layouts].any():
        raise ValueError("Expected the 24 development layouts to be excluded from training")
    landing = tasks[layouts, 1] + 2 * stride[layouts]
    heading = torch.nn.functional.normalize(root_pose[landing, :2] - root_pose[landing - stride[layouts], :2], dim=1)
    edge = root_pose[landing, :2] - 0.9 * heading + tile_origin[tasks[layouts, 0], :2]
    root_pose[landing, :2] += (args.exit_distance - 0.9) * heading

    def schedule(layout, start_offset, stop):
        index = layouts[layout]
        task = tasks[index].clone()
        task[:, 2] = torch.where(stop, task[:, 1] + 2 * stride[index], task[:, 2])
        tile.copy_(task[:, 0])
        pending.copy_(write_episodes(task, task[:, 1] + start_offset * stride[index], zeros(N), zeros(N, 3), index))
        origin.copy_(tile_origin[tile])

    layout = torch.arange(N, device=DEVICE) % len(layouts)
    schedule(layout, 0, torch.zeros_like(layout, dtype=torch.bool))
    start, valid, snapshots, controls = exits.capture(
        env, ppo.policy, robot, course_stage, state, edge[layout], heading[layout], SCALE, args.ema
    )
    copies = 2 * len(exits.BRANCHES)
    if N % copies:
        raise ValueError(f"Exit probe needs a multiple of {copies} worlds, got {N}")
    chosen, used = exits.balanced_indices(valid, len(layouts), N // copies)
    nominal = controls[start[chosen, None] + torch.arange(STEPS, device=DEVICE), chosen[:, None]] + default_joint_pos
    height = root_pose[:, 2] if args.exit_match == "descent" else None
    frames, candidates = exits.descent_windows(tasks, seen & descent, reference, height)
    commands, future, match = exits.corrections(model, snapshots["state"][chosen], nominal, candidates)
    repeated = layout[chosen].repeat_interleave(copies)
    schedule(repeated, 1, torch.arange(N, device=DEVICE) % copies < len(exits.BRANCHES))
    exits.restore(env, robot, snapshots, chosen, copies)
    target = root_pose[landing[repeated], :3] + tile_origin[tile]
    order, inverse = exits.branch_order(N, DEVICE)
    result = exits.outcomes(
        env,
        ppo.policy,
        robot,
        course_stage,
        state,
        commands[order],
        future.repeat_interleave(copies, 0),
        target,
        default_joint_pos,
        SCALE,
        args.ema,
    )
    result = {
        key: value[inverse].reshape(N // copies, 2, len(exits.BRANCHES), -1)[:used] for key, value in result.items()
    }
    terminal = result.pop("terminal")
    result["terminal_error"] = (terminal - terminal[:, :, :1]).square().mean(-1, keepdim=True)
    return {
        "branches": exits.BRANCHES,
        "layouts": (layout[chosen[:used]] + 8200).tolist(),
        "eligible": int(valid.sum()),
        "approaches": N,
        "frames": frames[match[:used]].tolist(),
        **{key: value.squeeze(-1).tolist() for key, value in result.items()},
    }


def probe_dynamics():
    """Measure local action gradients under matched open-loop simulator interventions."""
    from probe_motion_dynamics import run_probe

    from isaaclab.utils.math import quat_apply_inverse

    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    if tuple(robot.joint_names[i] for i in moved) != tuple(CSV_JOINTS):
        raise ValueError("The dynamics probe expects G1 joint targets in CSV order")
    sensor = env.scene["contact_forces"]
    feet = [sensor.sensor_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    tile = torch.zeros(N, dtype=torch.long, device=DEVICE)
    data = robot.data

    def state():
        pose = data.root_link_pose_w.torch
        body = data.body_link_pose_w.torch[:, STYLE_BODIES, :3] - tile_origin[tile, None]
        local = quat_apply_inverse(pose[:, None, 3:7], scene_vectors(body, tile))
        root = pelvis_motion(pose, data.root_link_vel_w.torch, 0.1)
        return torch.cat(
            (data.joint_pos.torch[:, moved], 0.1 * data.joint_vel.torch[:, moved], root, local.flatten(1)), 1
        )

    def initialize(sample):
        index, frame = sample.T
        task = tasks[index]
        tile.copy_(task[:, 0])
        pending.copy_(write_episodes(task, frame, zeros(N), zeros(N, 3), index))
        origin.copy_(tile_origin[tile])
        env.reset()
        return state()

    def simulate(commands):
        states, forces = [], []
        done = torch.zeros(N, device=DEVICE, dtype=torch.bool)
        for target in commands.unbind(1):
            _, _, terminated, truncated, _ = env.step(target - default_joint_pos)
            done |= terminated | truncated
            states.append(state())
            forces.append(sensor.data.net_normal_forces_w_history.torch[:, :, feet, 2].abs().amax(1))
        return torch.stack(states, dim=1), torch.stack(forces, dim=1), done

    q, v, twist = [
        arrays[mdp2.term_state(START, key)].torch for key in ("clip_joint_pos", "clip_joint_vel", "clip_root_vel")
    ]
    reference = torch.cat((q[:, moved], 0.1 * v[:, moved], pelvis_motion(root_pose, twist, 0.1)), dim=1)
    report, model = run_probe(
        tasks, names, seen & ~goal_only, N, initialize, simulate, reference, smoke=args.probe_dynamics == "smoke"
    )
    if args.exit_actor:
        report["exits"] = audit_exits(model, state, tile, reference)
    return report


if args.probe_dynamics:
    SCENE = tile_boxes()
    report = probe_dynamics()
    with open(args.out, "w") as file:
        json.dump({"args": vars(args), **report}, file, allow_nan=False)
    env.close()
    raise SystemExit


def pose_features(joint_pos, body_pos, tile=None, tile_at=None):
    """The pose of ``joint_pos`` (n, joints) and ``body_pos`` (n, bodies, 3): joints and bodies from the pelvis and,
    with --style_scene, the scene from the bodies, the bodies' positions taken from ``tile_at`` (n, 3) of ``tile``."""
    side = body_pos[:, HIPS[0], :2] - body_pos[:, HIPS[1], :2]
    side = side / side.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
    # The heading is the left of the hips turned a quarter to the right.
    c, s = side[:, 1], -side[:, 0]

    def heading(v):
        x = c[:, None] * v[..., 0] + s[:, None] * v[..., 1]
        y = -s[:, None] * v[..., 0] + c[:, None] * v[..., 1]
        return torch.stack([x, y, v[..., 2]], -1).flatten(1)

    parts = [joint_pos, heading(body_pos[:, STYLE_BODIES] - body_pos[:, :1])]
    if args.style_scene > 0.0:
        keys = body_pos[:, [0, *STYLE_BODIES]] - tile_at[:, None]
        parts.append(heading(scene_vectors(keys, tile)))
    return torch.cat(parts, dim=-1)


class Style(torch.nn.Module):
    """A least-squares discriminator of transitions, with a gradient penalty on the clips', and its reward."""

    def __init__(self, reference):
        super().__init__()
        self.reference = reference
        size = reference.shape[1]
        self.net = torch.nn.Sequential(
            torch.nn.Linear(size, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, 1),
        )  # fmt: skip
        self.register_buffer("mean", reference.mean(0))
        self.register_buffer("std", reference.std(0).clamp(min=1.0e-3))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=args.style_lr, betas=(0.5, 0.999))
        self.log = {"real": 0.0, "fake": 0.0}

    def forward(self, transitions):
        return self.net((transitions - self.mean) / self.std).squeeze(-1)

    def reward(self, transitions):
        return (1.0 - 0.25 * (self(transitions) - 1.0).square()).clamp(min=0.0)

    def update(self, fake, batches=4, size=4096):
        for _ in range(batches):
            f = fake[torch.randint(len(fake), (size,), device=DEVICE)]
            r = self.reference[torch.randint(len(self.reference), (size,), device=DEVICE)].requires_grad_(True)
            d_real, d_fake = self(r), self(f)
            (grad,) = torch.autograd.grad(d_real.sum(), r, create_graph=True)
            loss = (d_real - 1.0).square().mean() + (d_fake + 1.0).square().mean() + 2.5 * grad.square().sum(-1).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        self.log = {"real": d_real.mean().item(), "fake": d_fake.mean().item()}


motion = None
if args.motion_cost:
    horizon = 3 * env.step_dt
    pelvis = None
    if args.motion_envelope:
        from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

        if tuple(robot.joint_names[i] for i in moved) != tuple(CSV_JOINTS):
            parser.error("The posture envelope requires G1 CSV joint order")
    if args.motion_root:
        pelvis = pelvis_motion(root_pose, arrays[mdp2.term_state(START, "clip_root_vel")].torch, horizon)
    motion = MotionSupport(
        tasks[seen & ~goal_only],
        arrays[mdp2.term_state(START, "clip_joint_pos")].torch[:, moved],
        arrays[mdp2.term_state(START, "clip_joint_vel")].torch[:, moved],
        horizon=horizon,
        pelvis=pelvis,
        envelope=args.motion_envelope,
    )
    motion_totals = zeros(2)
    print(f"MOTION {motion.reference.shape[1]} frames, horizon {motion.horizon} s, cost {args.motion_cost}")
if args.motion_ladder and (motion is None or terrain_ladder is None):
    parser.error("--motion_ladder requires --motion_cost and a course height curriculum")

if args.practice_rule:
    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    if tuple(robot.joint_names[i] for i in moved) != tuple(CSV_JOINTS):
        raise ValueError("The dynamics model uses CSV joint order")
    eligible = kind_seen[1].nonzero().flatten()
    families = torch.where(walking, 0, torch.where(descent, -1, 1))
    q, v = [arrays[mdp2.term_state(START, key)].torch for key in ("clip_joint_pos", "clip_joint_vel")]
    reference = torch.cat((q[:, moved], motion.horizon * v[:, moved], pelvis), dim=1)
    # Only the on-policy course actor's tracking states can propose updates to its head.
    student_rows = train[0]
    updates = practice.MotionUpdates(
        learners[0],
        reference,
        eligible,
        student_rows.stop - 3 * T // 4,
        args.ema,
        feedback_scale=SCALE if args.motion_feedback else None,
    )
    paired = practice.PairedPractice(
        paired_rows, args.seed, updates, tasks, stride, root_pose, families[eligible], SCALE
    )

style = None
if args.style > 0.0:
    # The transitions of the clips: every frame and the next of a clip that a task tracks, not courses' waypoints.
    tracked = sorted({int(t[0]) for t, course, only in zip(tasks, (stride > 0).tolist(), goal_only.tolist())
                      if not course and not only})  # fmt: skip
    clip_joints = arrays[mdp2.term_state(START, "clip_joint_pos")].torch[:, moved]
    clip_bodies = arrays[mdp2.term_state(START, "clip_body_pos")].torch
    frames = torch.cat([torch.arange(first[k].item(), last[k].item() - 1, device=DEVICE) for k in tracked])
    if args.style_scene > 0.0:
        SCENE = tile_boxes()
    # The tile of each frame of the clip table (the clips' body positions are from their tile's origin).
    frame_tile = torch.zeros(len(clip_joints), dtype=torch.long, device=DEVICE)
    for k in range(len(first)):
        frame_tile[first[k] : last[k]] = k
    # The retargeted clips float: a planted foot's ankle stands 2.5 cm higher over its surface than the simulated
    # robot's (the 5th percentiles are 3.4 and 0.9 cm), so the clips see the scene from 2.5 cm lower.
    float_up = torch.tensor([0.0, 0.0, 0.025], device=DEVICE).expand(len(clip_joints), 3)
    poses = pose_features(clip_joints, clip_bodies, frame_tile, float_up)
    style = Style(torch.cat([poses[frames], poses[frames + 1]], dim=-1)).to(DEVICE)
    style_seen = torch.zeros(2, device=DEVICE)

    def world_poses(tile):
        """The poses of the training worlds, each on ``tile``."""
        return pose_features(
            robot.data.joint_pos.torch[:T, moved], robot.data.body_link_pose_w.torch[:T, :, :3], tile, tile_origin[tile]
        )

    style_fake, style_pose = [], world_poses(meta["tile"][:T])
    print(
        f"STYLE {len(frames)} transitions of {len(tracked)} clips, weight {args.style}, scene {args.style_scene} m",
        flush=True,
    )


def distill_weights(k):
    """Set the weights of imitation and of PPO for iteration ``k``."""
    share = max(0.1, 1.0 - k / (args.distill_half * args.iterations))
    for ppo in learners:
        ppo.imitation_coef.fill_(args.imitation * share)
        # Multi-teacher supervision supplements PPO, including on tasks without a course expert.
        ppo.rl_coef.fill_(1.0 if tower_expert is not None else 1.0 - share)


def teacher_actions(obs, rows=slice(0, T)):
    """Return the actions with which the policy sets the joint targets of the teacher, in the training worlds."""
    reference = obs["critic"][rows, -REFERENCE:]
    inputs = torch.cat([obs["critic"][rows, : FULL - ACTIONS], reference], dim=-1)
    if args.teacher_world_height:
        # The first full observation is root height. Preserve the student's terrain-relative observations.
        inputs[:, 0] = robot.data.root_link_pose_w.torch[rows, 2]
    correction = teacher.actor(teacher.obs(inputs))
    return (reference[:, moved] + RESIDUAL * correction - default_joint_pos) / SCALE


# Of the episodes that ended since the last log row: per learner and kind of training world, and per learner, task
# and rung of the evaluation worlds. And of the evaluation episodes that ended since the last trial, per learner.
stats = {name: zeros(A, 2) for name in ("episodes", "success", "steps", "lost")}
# Per kind of training world, the episodes that each termination ended, and those that ended in their first steps.
terminations = [op.name.split(".", 1)[1] for op in env.mdp.ops[mdp2.Phase.TERMINATIONS]]
# "Early" ends within 2 steps (a reset transient), 10, and the grace of the contact limits plus 20 steps.
EARLY = (2, 10, args.contact_grace + 20)
causes = {"terms": zeros(2, len(terminations)), "early": zeros(2, len(EARLY)), "expired": zeros(2)}
# The steps of training worlds whose reward was clipped, and the largest reward magnitude, since the last log row.
wild = zeros(2)
evaluation = {name: zeros(A, TASKS, RUNGS) for name in ("episodes", "success", "waypoints")}
waypoint_index = rewards.index("waypoint_reached")
goal_index = rewards.index("goal_reached")
deadline_index = terminations.index("episode_ended")
reached = zeros(N)
trial = {name: zeros(A, TASKS, RUNGS) for name in ("episodes", "success", "waypoints")}
success_rate = zeros(TASKS, RUNGS)
length = zeros(N)
actions = zeros(N, ACTIONS)
smooth = zeros(N, ACTIONS)
fresh = torch.ones(N, 1, dtype=torch.bool, device=DEVICE)
# Ends of the frozen evaluation episodes on courses, per task, segment and cause (at the goal, out of time, early).
opening = torch.ones(N, dtype=torch.bool, device=DEVICE)
ends = zeros(TASKS, WMAX + 1, 3)
if args.frozen:
    failure_terms = zeros(TASKS, RUNGS, WMAX + 1, len(terminations))
    if args.contact_regions:
        unsafe_index = terminations.index("unsafe_contact")
        region_indices = torch.tensor([terminations.index(name) for name in regions], device=DEVICE)
        mismatches = zeros(1)
        after_hold_terms = torch.zeros_like(failure_terms)
    evaluation["stable"] = zeros(A, TASKS, RUNGS)
    evaluation["settled"] = zeros(A, TASKS, RUNGS)
    evaluation["lost_finish"] = zeros(A, TASKS, RUNGS)
    evaluation["speed"] = zeros(A, TASKS, RUNGS, 2)
    finish_motion = FinishMotion(E, steps(1.0), DEVICE)
    final_target = root_pose[tasks[eval_task, 2], :3] + tile_origin[tasks[eval_task, 0]]
    finish_history = FinishHistory(final_target, steps(1.0), **cfg.task.quantities["at_goal"].params)
if args.course_trace:
    # Pick the first replicas before any outcomes are known. Keep only the poses and contacts from
    # the very same episodes used for the score, including the initial pose and excluding any reset.
    replicas = TASKS * len(ladder) * args.trace_replicas
    recorded = slice(T, T + replicas)
    trace_origin = tile_origin[tasks[eval_task[:replicas], 0]]
    trace_sensor = env.scene["contact_forces"]
    trace_contact_ids = [trace_sensor.sensor_names.index(link) for link in CONTACT_LINKS]
    trace_vertical = []
    trace_length = torch.zeros(replicas, dtype=torch.long, device=DEVICE)
    trace_success = torch.zeros(E, dtype=torch.bool, device=DEVICE)
    trace_stable = torch.zeros_like(trace_success)
    trace_flags = torch.zeros(replicas, len(terminations), dtype=torch.bool, device=DEVICE)
    trace_frames = []
if args.support_audit:
    if not args.course_trace or not np.isclose(env.step_dt, 1 / 30):
        parser.error("--support_audit requires --course_trace at 30 Hz")
    support_history = SupportHistory(E, WMAX, DEVICE)
    audit_links = [body_names.index(link) for link in CONTACT_LINKS]
    audit_table = course_ledges(MOTIONS_DIR, names, tasks, stride, root_pose)
    audit_origin = tile_origin[tasks[eval_task, 0]]
if args.drop_audit:
    boundary = geometry[eval_task, :3] + tile_origin[tasks[eval_task, 0]]
    drops = DropHistory(boundary[:, :2], geometry[eval_task, 3:], boundary[:, 2])
    drop_counts = zeros(TASKS, RUNGS, 2)
    drop_sensor = env.scene["contact_forces"]
    foot_names = [f"{side}_ankle_roll_link" for side in ("left", "right")]
    foot_links = [body_names.index(name) for name in foot_names]
    foot_sensors = [drop_sensor.sensor_names.index(name) for name in foot_names]
    if args.drop_probe:
        action_columns = next(item.columns for item in env.mdp.spec().observations["policy"] if item.name == "actions")


def command(done=None):
    """Return the joint targets of the actions after a low-pass that starts anew with an episode."""
    if done is not None:
        fresh.copy_(done.unsqueeze(1))
        return None
    smooth.copy_(torch.where(fresh, actions, torch.lerp(smooth, actions, args.ema)))
    fresh.fill_(False)
    return smooth * SCALE


goal_distance = torch.full((T,), torch.nan, device=DEVICE)
goal_stage = torch.zeros(T, device=DEVICE)
if args.hold and not args.progress:
    parser.error("--hold requires --progress")
if args.quiet_finish and (not args.hold or args.radius <= 0):
    parser.error("--quiet_finish requires --hold and a positive goal radius")
if args.quiet_finish or args.frozen:
    finish_links = [body_names.index(name) for name in ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")]
if args.foot_clearance or args.landing:
    if not args.progress:
        parser.error("Foot placement rewards require --progress")
    ankles = [body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    best_clearance = zeros(T, 2)
    best_landing = zeros(T, 2)
support = None
supported_clearance = None
if args.toward_edge and not args.foot_transfer:
    parser.error("--toward_edge requires hand-supported foot transfer")
if args.foot_transfer and (not args.require_support or args.supported_clearance):
    parser.error("Foot transfer requires hand order and replaces the standard clearance score on tall ascents")
if args.supported_clearance:
    if not args.require_support or args.recovery_credit != "placement":
        parser.error("Supported clearance needs required support and delayed placement credit")
    supported_clearance = SupportedClearance(args.recovery_steps, T, DEVICE)
if args.support_climbs:
    if not args.foot_clearance or not args.full_courses or args.frozen:
        parser.error("--support_climbs requires course training with foot clearance")
    support_sensor = env.scene["contact_forces"]
    support_ids = [support_sensor.sensor_names.index(link) for link in CONTACT_LINKS]
    support_links = [body_names.index(link) for link in CONTACT_LINKS]
    missed = (
        arrays[mdp2.term_state("terminations.missed_support", "missed")].torch[:T] if args.require_support else None
    )
    match = ApproachMatch(paths.to(DEVICE), T) if args.match_approach else None
    support = ClimbSupport(
        ledge_table, T, args.recovery_steps, missed, match, transfer=args.foot_transfer, toward_edge=args.toward_edge
    )
    if args.practice_support:
        paired.support = TrialSupport(ledge_table, paired_rows.stop - paired_rows.start)
    if split is not None and approaches is not None:
        source_rows = slice(split.labels.start, T)
        source_support = TrackingSupport(approaches.library, TASKS, T // 4)
if args.recovery_steps:
    if args.recovery_steps < 0 or not args.progress:
        parser.error("--recovery_steps requires a positive delay and --progress")
    pending_credit = zeros(args.recovery_steps, T)
# A bank of states that course goal worlds reached on arriving at the waypoint before their goal (on top of a box),
# and the worlds that start their next step from one: the intermediate states of Success Guided Sampling
# (arXiv 2610.12465) taken from the policy's own arrivals rather than from clip frames.
BANK = 4096
bank_joint = torch.zeros(BANK, robot.data.joint_pos.torch.shape[1], device=DEVICE)
bank_joint_vel = torch.zeros_like(bank_joint)
bank_pose = torch.zeros(BANK, 7, device=DEVICE)
bank_vel = torch.zeros(BANK, 6, device=DEVICE)
bank_count = [0]
bank_pending = torch.zeros(T, dtype=torch.bool, device=DEVICE)


if args.lead_in:
    goal_columns = next(item.columns for item in env.mdp.spec().observations["policy"] if item.name == "goal")
    approach = WAYPOINTS[eval_task] == 4


relay = None
if args.ledge_actor:
    state = torch.load(args.ledge_actor, map_location=DEVICE, weights_only=True)
    inputs = state["obs.mean"].numel()
    if inputs != obs["policy"].shape[1] - 3:
        parser.error("The ledge actor must take the full goal observation without route preview")
    hidden = [v.shape[0] for key, v in state.items() if key.startswith("actor.") and v.ndim == 2][:-1]
    ledge_actor = Agent(inputs, ACTIONS, hidden, args.init_std, state["critic_obs.mean"].numel()).to(DEVICE)
    ledge_actor.load_state_dict(state)
    ledge_actor.eval()
    relay = LedgeRelay(
        E,
        DEVICE,
        {item.name: item.columns for item in env.mdp.spec().observations["policy"]},
        command=args.ledge_command,
        brake=args.ledge_brake,
        arrival_radius=args.radius if args.ledge_arrival else None,
        stand=args.ledge_stand,
        mask=args.ledge_mask,
    )

climber = None
if args.finisher:
    balance_mix = zeros(N)
    goal_columns = next(item.columns for item in env.mdp.spec().observations["policy"] if item.name == "goal")
if args.climber or args.finisher:
    climber = Agent(obs["policy"].shape[1], ACTIONS, args.hidden, args.init_std, obs["critic"].shape[1]).to(DEVICE)
    climber.load_state_dict(torch.load(args.climber or args.finisher, map_location=DEVICE, weights_only=True))
    climber.eval()


def evaluation_actions(learner, policy_obs, rows):
    """Hand off at the entry waypoint, retaining pose, velocity, action history and the original deadline."""
    action = learner.policy(policy_obs[rows])
    if relay is not None:
        frame = torch.minimum(episode[rows, 0] + episode[rows, 11] * (stage[rows] + 1), episode[rows, 2])
        edge = audit_table[frame.long()]
        edge[:, :3] += audit_origin
        use, climb, slow, walk = relay.inputs(
            policy_obs[rows],
            robot.data.root_link_pose_w.torch[rows],
            robot.data.root_link_vel_w.torch[rows],
            frame,
            edge,
            fresh[rows, 0],
        )
        if args.ledge_brake:
            action = torch.where(slow[:, None], learner.policy(walk), action)
        return torch.where(use[:, None], ledge_actor.actor(ledge_actor.obs(climb)), action)
    if climber is None:
        return action
    remaining = episode[rows, 2] - episode[rows, 0]
    if args.finisher:
        # Switch only after an upright arrival on the last leg. Keep simulating with the same action history,
        # contact limits and deadline. A reset clears the handoff even if the last episode ended mid-blend.
        stride = episode[rows, 11]
        final = (stride > 0) & (stride * (stage[rows] + 1) >= remaining)
        goal = policy_obs[rows, goal_columns]
        upright = robot.data.root_link_pose_w.torch[rows, 3:5].square().sum(-1) < 0.05
        arrived = (goal[:, :2].norm(dim=-1) < args.radius) & (goal[:, 2].abs() < 0.15) & upright
        mix = torch.where(fresh[rows, 0], 0.0, balance_mix[rows])
        mix = torch.where(final & (arrived | (mix > 0)), (mix + env.step_dt / 0.5).clamp_max(1.0), 0.0)
        balance_mix[rows] = mix
        return torch.lerp(action, climber.actor(climber.obs(policy_obs[rows])), mix[:, None])
    entering = (episode[rows, 11] > 0) & (remaining == 4 * episode[rows, 11]) & (stage[rows] == 0)
    return torch.where(entering[:, None], action, climber.actor(climber.obs(policy_obs[rows])))


def evaluation_input(policy_obs):
    """Apply any requested approach or action-history diagnostic to evaluation observations."""
    if args.drop_probe:
        entered = drops.enter(opening[T:] & (rung == 0) & (stride[eval_task] > 0) & (stage[T:] == 1))
        if args.drop_probe == "clear":
            # Preserve the arriving pose, velocity, contacts, terrain and deadline. Only the
            # previous command in the policy input and its low-pass filter start afresh.
            result = policy_obs.clone()
            result[T:, action_columns] = policy_obs[T:, action_columns].masked_fill(entered[:, None], 0.0)
            fresh[T:, 0].logical_or_(entered)
            return result
    if not args.lead_in:
        return policy_obs
    result = policy_obs.clone()
    goal = result[T:, goal_columns]
    # Only the first leg of the four-leg approach courses. Fade to the actual target at the acceptance radius.
    distance = goal[:, :2].norm(dim=1)
    weight = ((distance - args.radius) / 0.8).clamp(0, 1) * approach * (stage[T:] == 0)
    goal[:, :2].sub_(args.lead_in * weight[:, None] * goal[:, 3:5])
    return result


def prepare_finish():
    """Renew training clocks or record evaluation poses before a step can reset a world."""
    if split is not None and approaches is not None:
        source_support.observe(
            meta["task"][source_rows],
            episode[source_rows, 0],
            tile_origin[meta["tile"][source_rows]],
            robot.data.body_link_pose_w.torch[source_rows, support_links, :7],
            support_sensor.data.net_normal_forces_w_history.torch[source_rows, 0, support_ids, 2],
            robot.data.root_link_pose_w.torch[source_rows, 2],
        )
    if finish_clock is not None:
        full = slice(full_count)
        finish_clock.check(episode[full], meta["task"][full], stage[full])
    if not args.frozen:
        return
    last_leg = episode[T:, 0] + episode[T:, 11] * (stage[T:] + 1) >= episode[T:, 2]
    finish_history.observe(robot.data.root_link_pose_w.torch[T:], last_leg, episode[T:, 5])
    finish_motion.observe(link_linear_velocity(robot.data, slice(T, None), finish_links))
    if args.course_trace:
        pose = robot.data.root_link_pose_w.torch[recorded, :7].clone()
        pose[:, :3] -= trace_origin
        joints = robot.data.joint_pos.torch[recorded, moved]
        loads = trace_sensor.data.net_normal_forces_w_history.torch[recorded].norm(dim=-1).amax(1)
        frame = torch.cat((pose, joints, stage[recorded, None], loads), dim=1)
        trace_frames.append(frame.masked_fill(~opening[recorded, None], torch.nan))
        vertical = trace_sensor.data.net_normal_forces_w_history.torch[recorded, 0, trace_contact_ids, 2]
        trace_vertical.append(vertical.masked_fill(~opening[recorded, None], torch.nan))
        trace_length.add_(opening[recorded])
    if args.support_audit:
        frame = torch.minimum(episode[T:, 0] + episode[T:, 11] * (stage[T:] + 1), episode[T:, 2])
        edge = audit_table[frame.long()]
        edge[:, :3] += audit_origin
        support_history.observe(
            opening[T:],
            stage[T:],
            edge,
            robot.data.body_link_pose_w.torch[T:, audit_links, :7],
            trace_sensor.data.net_normal_forces_w_history.torch[T:, 0, trace_contact_ids, 2],
            robot.data.root_link_pose_w.torch[T:, 2],
        )
    if args.drop_audit:
        feet = robot.data.body_link_pose_w.torch[T:, foot_links, :3]
        loads = drop_sensor.data.net_normal_forces_w_history.torch[T:, :, foot_sensors, 2].abs().amax(dim=1)
        drops.observe(feet, loads, opening[T:] & last_leg & (stride[eval_task] > 0))


def hold_reward(final, delta, upright):
    """Keep the original goal tolerances, upper bound and cost of a missed goal."""
    near = (delta[:, :2].norm(dim=-1) < args.radius) & (delta[:, 2].abs() < 0.15)
    reward = args.hold * env.step_dt * (final & upright & near).float()
    if finish_clock is not None:
        finish_clock.observe(reward[:full_count] > 0)
    if args.quiet_finish:
        reward *= stillness(link_linear_velocity(robot.data, slice(T), finish_links), args.radius)
    return reward


def record_failures(segment, failure, held, end_flags):
    """Count overlapping termination flags by course, start rung and leg before automatic reset."""
    slot = (eval_task * RUNGS + rung) * (WMAX + 1) + segment
    flags = end_flags[T:].float() * failure[:, None]
    failure_terms.view(-1, len(terminations)).index_add_(0, slot, flags)
    if args.contact_regions:
        regional = end_flags[:, region_indices].any(dim=1)
        mismatches.add_((regional != end_flags[:, unsafe_index]).sum())
        after_hold_terms.view(-1, len(terminations)).index_add_(0, slot, flags * held[:, None])


def charge_motion_cost(learned, reset):
    """Use post-step states of ongoing goal episodes. A reset pose belongs to the next episode."""
    valid = (meta["kind"][:T] == 0) & ~reset[:T]
    pelvis = None
    if args.motion_root:
        data = robot.data
        pelvis = pelvis_motion(data.root_link_pose_w.torch[:T], data.root_link_vel_w.torch[:T], motion.horizon)
    error = motion.error(robot.data.joint_pos.torch[:T, moved], robot.data.joint_vel.torch[:T, moved], valid, pelvis)
    weight = terrain_ladder.height_fraction() if args.motion_ladder else 1.0
    learned[:T] -= args.motion_cost * env.step_dt * weight * error
    motion_totals.add_(torch.stack((error.sum(), valid.sum())))


def dynamics_state(rows):
    """Use the same local coordinates as the training clips."""
    data = robot.data
    twist = pelvis_motion(data.root_link_pose_w.torch[rows], data.root_link_vel_w.torch[rows], motion.horizon)
    q = data.joint_pos.torch[rows][:, moved]
    v = data.joint_vel.torch[rows][:, moved]
    return torch.cat((q, motion.horizon * v, twist), dim=1)


def reset_trials():
    """Reset only the trial rows on this step. Use the preceding completed rollouts for the proposal."""
    if paired.running:
        paired.finish()
    proposal = updates.propose(learners[0].head_inputs[0, :full_count])
    index, task, frame = paired.prepare(full_tasks, proposal, tile_origin)
    n = len(index)
    pending[paired_rows] = write_episodes(task, frame, zeros(n), zeros(n, 3), index)
    origin[paired_rows] = tile_origin[task[:, 0]]
    meta["next_tile"][paired_rows] = task[:, 0]
    episode[paired_rows, 6] = 0


def take_step(obs, step):
    """Act in every role and advance the paired experiments on their synchronized clock."""
    with torch.no_grad():
        eval_input = evaluation_input(obs["policy"])
        targets = teacher_actions(obs) if teacher else None
        tracks = (meta["kind"][:T] == 1).float()
        if split is not None:
            critic = obs["critic"]
            residual = guide.act(split.inputs(critic, split.tracker), critic[split.tracker])
            actions[split.tracker] = split.actions(
                critic, split.tracker, moved, residual, RESIDUAL, default_joint_pos, SCALE
            )
            # Query the current guide on the student's states. The sampled action on the
            # independent tracker trajectory is never a label or a student PPO sample.
            correction = guide.agent.actor(guide.agent.obs(split.inputs(critic, split.labels)))
            if args.joint_tracker == "reference":
                correction.zero_()
            guide_targets[split.labels] = split.actions(
                critic, split.labels, moved, correction, RESIDUAL, default_joint_pos, SCALE
            )
            targets, tracks = guide_targets, guide_weights
        if expert is not None:
            full_obs = obs["critic"][:T, :FULL]
            labels = expert.actor(expert.obs(full_obs))
            if tower_expert is None:
                targets, tracks = labels, torch.ones_like(tracks)
            else:
                task = meta["task"][:T]
                ascent = tower_expert.actor(tower_expert.obs(full_obs))
                labels = torch.where(tower[task, None], ascent, labels)
                course = stride[task] > 0
                if targets is not None:
                    targets = torch.where(course[:, None], labels, targets)
                    tracks = torch.where(course, 1.0, tracks)
                else:
                    targets, tracks = labels, course.float()
        for a, ppo in enumerate(learners):
            imitation = (targets[train[a]], tracks[train[a]]) if targets is not None else (None, None)
            actions[train[a]] = ppo.act(
                obs["policy"][train[a]], obs["critic"][train[a]], *imitation, update_stats=not args.frozen
            )
            actions[evals[a]] = evaluation_actions(ppo, eval_input, evals[a])
        if paired is not None:
            if paired.running:
                if paired.support is not None:
                    # Observe before reset_trials can score and replace the outgoing block.
                    paired.support.observe(
                        paired.live,
                        stage[paired_rows],
                        robot.data.body_link_pose_w.torch[paired_rows, support_links, :7],
                        support_sensor.data.net_normal_forces_w_history.torch[paired_rows, 0, support_ids, 2],
                        robot.data.root_link_pose_w.torch[paired_rows, 2],
                    )
                paired.intervene(learners[0], obs["policy"], actions)
            boundary = k % practice.BLOCK == 0 and step == args.steps - 1
            if boundary:
                reset_trials()
    prepare_finish()
    control = command()
    obs, reward, terminated, truncated, _ = env.step(control)
    if paired is not None:
        if step < practice.STEPS:
            updates.observe(step, dynamics_state(student_rows), control[student_rows] + default_joint_pos)
        if boundary:
            paired.start(robot, obs["policy"], terminated | truncated)
        elif paired.running:
            tick = (k - 1) % practice.BLOCK * args.steps + step
            body = dynamics_state(paired_rows) if tick % 3 == 0 else None
            paired.record(
                robot.data.root_link_pose_w.torch[paired_rows],
                stage[paired_rows],
                (terminated | truncated)[paired_rows],
                body,
            )
    return attach_preview(obs), reward, terminated, truncated


def delay_course_credit(shaping, gain, waypoint, gap, reset, swing):
    """Keep the reward for a course transition pending until recovery or confirmed support."""
    # A dive can cross a waypoint just before a fall. Defer its credit until the robot recovers.
    # Keep negative progress immediate and clear all unpaid rewards across episode boundaries.
    course = (gap > 0) & (meta["kind"][:T] == 0) & ~reset
    if args.recovery_credit == "all":
        progress_credit = torch.where(course, shaping.clamp_min(0), 0.0)
    elif args.recovery_credit == "placement":
        # Keep signed distance feedback immediate. Only foot clearance and landing remain.
        progress_credit = torch.where(course, (shaping - args.progress * gain).clamp_min(0), 0.0)
    else:
        progress_credit = torch.zeros_like(shaping)
    credit = torch.where(course, progress_credit + waypoint, 0.0)
    pose = robot.data.root_link_pose_w.torch[:T]
    up = 1.0 - 2.0 * pose[:, 3:5].square().sum(-1)
    pending_credit.masked_fill_(reset[None], 0.0)
    # Remove the paid bonus even on a terminal step, when no credit can be carried forward.
    shaping = shaping - progress_credit - waypoint + pending_credit[0] * (up > 0.8)
    if supported_clearance is not None:
        shaping += supported_clearance.restore(swing, course & support.pressing, reset, up > 0.8)
    pending_credit.copy_(pending_credit.roll(-1, dims=0))
    pending_credit[-1].copy_(credit)
    return shaping


def record_guide(learned, terminated, truncated, done):
    """Record the guide rollout and diagnostics for each of the two tracking cohorts."""
    rows = split.tracker
    guide.record(learned[rows], terminated[rows], truncated[rows])
    if approaches is not None:
        source_support.record(done[source_rows])
    for stats_row, rows in zip(guide_stats, (split.labels, split.tracker)):
        stats_row.add_(torch.stack((done[rows].sum(), terminated[rows].sum(), (length[rows] * done[rows]).sum())))


def rollout(obs):
    """Collect a rollout: the training worlds explore and feed their learner, the evaluation worlds do neither."""
    if paired is not None:
        updates.begin(
            meta["task"][student_rows], episode[student_rows], length[student_rows], dynamics_state(student_rows)
        )
    for step in range(args.steps):
        obs, reward, terminated, truncated = take_step(obs, step)
        # Observation refresh can recompute the course and clear its one-step "advanced" state.
        # The transition retains the exact waypoint bonus that the environment paid for this action.
        waypoint = env.transition.reward_terms.torch[:T, waypoint_index]
        goal_reward = env.transition.reward_terms.torch[:, goal_index]
        end_flags = env.transition.termination_terms.torch
        completed = completed_goal(goal_reward, end_flags, deadline_index, truncated)
        # A world whose simulation diverged ends: keep what it held out of the learners.
        obs = {name: torch.nan_to_num(value, posinf=0.0, neginf=0.0) for name, value in obs.items()}
        learned = torch.nan_to_num(reward, posinf=0.0, neginf=0.0)
        if motion is not None:
            charge_motion_cost(learned, terminated | truncated)
        if style is not None:
            # A goal world's transition since its last step, unless it reset in between, is rewarded by its style.
            with torch.no_grad():
                # A world that just reset stands on the tile of the episode it starts, not yet its own.
                reset = (terminated | truncated)[:T]
                pose = world_poses(torch.where(reset, meta["next_tile"][:T], meta["tile"][:T]))
                transition = torch.cat([style_pose, pose], dim=-1)
                valid = (meta["kind"][:T] == 0) & ~reset
                styled = style.reward(transition) * valid
                learned[:T] += args.style * env.step_dt * styled
                style_seen.add_(torch.stack([styled.sum(), valid.sum()]))
                style_fake.append(transition[valid])
                style_pose.copy_(pose)
        if args.progress:
            # A goal world is rewarded each step by how much closer its root came to the goal (potential shaping). The
            # goal is the clip's root at the goal frame on the world's own tile (``origin`` already holds the next
            # episode's), or on a course the next waypoint, as the goal quantity has it; a world that just reset or
            # reached a waypoint gets nothing this step, and measures from there.
            reset = (terminated | truncated)[:T]
            gap = episode[:T, 11]
            frame = torch.where(
                gap > 0, torch.minimum(episode[:T, 0] + gap * (stage[:T] + 1), episode[:T, 2]), episode[:T, 2]
            )
            goal = root_pose[frame.long(), :3] + tile_origin[meta["tile"][:T]]
            distance = (goal - robot.data.root_link_pose_w.torch[:T, :3]).norm(dim=-1)
            # A root moves at most about 0.1 m in a step; a larger change is a reset whose tile is not yet current.
            gain = torch.nan_to_num(goal_distance - distance, nan=0.0)
            gain = torch.where((gain.abs() > 0.15) | (stage[:T] != goal_stage), torch.zeros_like(gain), gain)
            goal_stage.copy_(stage[:T])
            shaping = args.progress * gain * (meta["kind"][:T] == 0).float()
            swing = None
            if args.foot_clearance or args.landing:
                # Long courses place a standing target 45-50 cm inside each leading edge. Reward the swing
                # towards its surface once per foot and ascent. Repeated kicks cannot accumulate credit.
                prior = root_pose[(frame - gap).long(), :3] + tile_origin[meta["tile"][:T]]
                ascent = (gap > 0) & (goal[:, 2] - prior[:, 2] > 0.06) & ~reset
                feet = robot.data.body_link_pose_w.torch[:T, ankles, :3]
                horizontal = (feet[..., :2] - goal[:, None, :2]).norm(dim=-1)
                # The ankle must rise above the lip before the foot can move over the platform.
                deficit = (goal[:, None, 2] - 0.69 - feet[..., 2]).clamp_min(0)
                score = torch.exp(-((horizontal / 0.65).square() + 6.0 * deficit))
                score = torch.where(ascent[:, None], score.nan_to_num(), 0.0)
                if support is not None:
                    multiplier, placement = support.step(
                        frame.long(),
                        tile_origin[meta["tile"][:T]],
                        robot.data.body_link_pose_w.torch[:T, support_links, :7],
                        support_sensor.data.net_normal_forces_w_history.torch[:T, 0, support_ids, 2],
                        reset,
                        waypoint > 0,
                        approaches.running if approaches is not None else None,
                        robot.data.root_link_pose_w.torch[:T, :3] if args.match_approach else None,
                        robot.data.root_link_vel_w.torch[:T, :3] if args.match_approach else None,
                    )
                    score = score * multiplier[:, None]
                    learned[:T] += args.foot_clearance * placement
                best_clearance.masked_fill_((reset | (waypoint > 0))[:, None], 0.0)
                swing = args.foot_clearance * (score - best_clearance).clamp_min(0).sum(1)
                shaping += swing
                best_clearance.copy_(torch.maximum(best_clearance, score))
                if args.landing:
                    # The floor waypoint is 0.9 m beyond the drop. Reward lowering one foot at a time
                    # toward the landing, with a level pelvis and low vertical speed on arrival.
                    descent = (gap > 0) & (prior[:, 2] - goal[:, 2] > 0.06) & ~reset
                    pose = robot.data.root_link_pose_w.torch[:T]
                    tilt = 2.0 * pose[:, 3:5].square().sum(-1)
                    speed = robot.data.root_com_vel_w.torch[:T, 2]
                    balance = torch.exp(-4.0 * tilt - 0.5 * speed.square())
                    # On the floor the standing root is approximately 0.73 m above the ankle.
                    height = feet[..., 2] - (goal[:, None, 2] - 0.73)
                    distance_cost = (horizontal - 0.7).clamp_min(0.0).square()
                    landing = balance[:, None] * torch.exp(-4.0 * height.abs() - 3.0 * distance_cost)
                    landing = torch.where(descent[:, None], landing.nan_to_num(), 0.0)
                    best_landing.masked_fill_((reset | (waypoint > 0))[:, None], 0.0)
                    shaping += args.landing * (landing - best_landing).clamp_min(0).sum(1)
                    best_landing.copy_(torch.maximum(best_landing, landing))
            if args.recovery_steps:
                shaping = delay_course_credit(shaping, gain, waypoint, gap, reset, swing)
            if args.hold:
                # Train stationary balance after the last transition. Leave sparse evaluation rewards unchanged.
                final = (gap > 0) & (frame == episode[:T, 2]) & ~reset
                pose = robot.data.root_link_pose_w.torch[:T]
                delta = pose[:, :3] - goal
                upright = pose[:, 3:5].square().sum(-1) < 0.05
                shaping += hold_reward(final, delta, upright)
            learned[:T] += shaping
            goal_distance.copy_(torch.where(reset, torch.nan, distance))
        if args.bank:
            data = robot.data
            # Restore: a course goal world marked on its reset continues, one step into its episode, from a banked
            # arrival on the waypoint before its goal; its course then heads for the goal.
            ready = bank_pending & (meta["kind"][:T] == 0) & (episode[:T, 11] > 0) & (stage[:T] == 0)
            if ready.any() and bank_count[0] >= 64:
                worlds = ready.nonzero().flatten()
                pick = torch.randint(0, min(bank_count[0], BANK), (len(worlds),), device=DEVICE)
                pose = bank_pose[pick].clone()
                pose[:, :3] += tile_origin[meta["tile"][worlds]]
                robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=worlds)
                robot.write_root_velocity_to_sim_index(root_velocity=bank_vel[pick], env_ids=worlds)
                robot.write_joint_state_to_sim_index(
                    position=bank_joint[pick], velocity=bank_joint_vel[pick], env_ids=worlds
                )
                episode[worlds, 0] = episode[worlds, 2] - episode[worlds, 11]
                goal_distance[worlds] = torch.nan
            bank_pending.copy_((terminated | truncated)[:T] & (torch.rand(T, device=DEVICE) < args.bank))
            # Record: course goal worlds that have just reached the waypoint before their goal (counted from their own
            # start), on top of the box before the way down.
            last = episode[:T, 0] + episode[:T, 11] * stage[:T] == episode[:T, 2] - episode[:T, 11]
            arrived = last & (waypoint > 0) & ~(terminated | truncated)[:T]
            if arrived.any():
                worlds = arrived.nonzero().flatten()[:256]
                slots = (bank_count[0] + torch.arange(len(worlds), device=DEVICE)) % BANK
                bank_joint[slots] = data.joint_pos.torch[worlds]
                bank_joint_vel[slots] = data.joint_vel.torch[worlds]
                bank_pose[slots] = data.root_link_pose_w.torch[worlds, :7]
                bank_pose[slots, :3] -= tile_origin[meta["tile"][worlds]]
                bank_vel[slots] = data.root_com_vel_w.torch[worlds, :6]
                bank_count[0] += len(worlds)
        # A world out of time on its goal or waypoint; with --deadline_cost, a goal world's costs as an early end would.
        expired = (end_flags[:T, deadline_index] & ~completed[:T]).float()
        # A terminal safety failure must not earn the goal bonus on the same transition.
        learned[:T] -= torch.where(completed[:T], 0.0, goal_reward[:T])
        if args.deadline_cost:
            learned[:T] -= args.deadline_cost * expired * (meta["kind"][:T] == 0).float()
        size = learned[:T].abs()
        wild[0].add_((size > args.reward_clip).sum())
        wild[1].copy_(torch.maximum(wild[1], size.max()))
        learned = learned.clamp(-args.reward_clip, args.reward_clip)
        for a, ppo in enumerate(learners):
            ppo.record(learned[train[a]], terminated[train[a]], truncated[train[a]])

        done = terminated | truncated
        length.add_(1.0)
        if split is not None:
            record_guide(learned, terminated, truncated, done)
        success = completed.float()
        task_index = meta["kind"][:T] * TASKS + meta["task"][:T]
        if transfer is not None:
            transfer.sources[learners[0].t - 1].copy_(task_index[full_count:])
        if full_count:
            ended = done[:full_count].float()
            running_tasks = meta["task"][:full_count]
            distance = (reached[:full_count] + success[:full_count]) / WAYPOINTS[running_tasks]
            if terrain_ladder is not None:
                terrain_ladder.record(running_tasks, ended, distance)
            if matching is not None:
                matching.record(running_tasks, reached[:full_count], ended * (1 - success[:full_count]))
            full_stats.index_add_(1, full_family, torch.stack([ended, success[:full_count], ended * distance]))
        transition_counts.view(-1).index_add_(0, task_index, torch.ones_like(task_index))
        index = arm[:T] * 2 + meta["kind"][:T]
        stats["episodes"].view(-1).index_add_(0, index, done[:T].float())
        stats["success"].view(-1).index_add_(0, index, success[:T])
        stats["steps"].view(-1).index_add_(0, index, done[:T] * length[:T])
        stats["lost"].view(-1).index_add_(0, index, terminated[:T].float())
        kind = meta["kind"][:T]
        flags = end_flags[:T].float() * done[:T, None].float()
        causes["terms"].index_add_(0, kind, flags)
        within = torch.stack([length[:T] + 1.0 <= steps_ for steps_ in EARLY], dim=-1)
        causes["early"].index_add_(0, kind, (terminated[:T, None] & within).float())
        causes["expired"].index_add_(0, kind, expired)
        index = (arm[T:] * TASKS + eval_task) * RUNGS + rung
        # With --first_episode, an evaluation world counts its first episode only: later ones would favour the short.
        counted = done[T:] & opening[T:] if args.first_episode else done[T:]
        if paired is not None:
            counted = counted & observer_mask
        evaluation["episodes"].view(-1).index_add_(0, index, counted.float())
        evaluation["success"].view(-1).index_add_(0, index, success[T:] * counted)
        evaluation["waypoints"].view(-1).index_add_(0, index, counted * (reached[T:] + success[T:]))
        observed = done[T:] if paired is None else counted
        trial["episodes"].view(-1).index_add_(0, index, observed.float())
        trial["success"].view(-1).index_add_(0, index, success[T:] * observed)
        trial["waypoints"].view(-1).index_add_(0, index, observed * (reached[T:] + success[T:]))
        if args.frozen:
            # A long total deadline can require waiting at the finish for more than a minute.
            # Keep a first one-second hold and any subsequent failure separate from terminal success.
            held = counted & finish_history.settled
            evaluation["settled"].view(-1).index_add_(0, index, held.float())
            evaluation["lost_finish"].view(-1).index_add_(0, index, (held & ~completed[T:]).float())
            stable = finish_history.finish(completed[T:], done[T:])
            evaluation["stable"].view(-1).index_add_(0, index, (counted & stable).float())
            evaluation["speed"].view(-1, 2).index_add_(0, index, finish_motion.finish(counted & stable))
            if args.course_trace:
                terminal = counted[:replicas]
                trace_success.logical_or_(counted & completed[T:])
                trace_stable.logical_or_(counted & stable)
                trace_flags.logical_or_(terminal[:, None] & end_flags[recorded])
            # Where and how the evaluation episodes on courses end: on the segment after the waypoint they last
            # reached, and at the goal, out of time, or early (a fall, or off the tile).
            ended = counted & (stride[eval_task] > 0)
            if args.drop_audit:
                drop_counts.view(-1, 2).index_add_(0, eval_task * RUNGS + rung, (drops.passed & ended[:, None]).float())
            segment = (rung % (RUNGS - 1) + reached[T:].long()).clamp(max=WMAX)
            timeout = truncated[T:] | end_flags[T:, deadline_index]
            cause = torch.where(success[T:] > 0, 0, torch.where(timeout, 1, 2))
            index = ((eval_task * (WMAX + 1) + segment) * 3 + cause)[ended]
            ends.view(-1).index_add_(0, index, torch.ones_like(index, dtype=ends.dtype))
            record_failures(segment, ended & ~completed[T:], held, end_flags)
        if args.starts == "frontier":
            passed = (reached[:T] + success[:T]) > 0
            # Stopping by instruction cannot be counted as a failed transition into the next leg.
            attempt = done[:T] & ~running_stop if args.stop_practice else done[:T]
            if approaches is not None:
                attempt = attempt & ~approaches.running
            start_counts[0].index_add_(0, initial_slot, attempt.float())
            start_counts[1].index_add_(0, initial_slot, (attempt & passed).float())
            if args.transition_weight:
                linked = (reached[:T] + success[:T]) >= 2
                start_counts[2].index_add_(0, initial_slot, (attempt & linked).float())
        if args.starts == "sgs":
            sgs_record(done[:T], success[:T])
        length.mul_(1.0 - done.float())
        opening.logical_and_(~done)
        reached.copy_(stage)
        command(done)
        start(done)
        draw()
    return obs


def schedule(k):
    """Set the shares of the worlds that track a clip for the next iteration."""
    global base, progress
    if replay:
        if k in replay:
            shares.fill_(replay[k][0])
            task_shares.copy_(replay[k][1])
        if not full_count:
            return
    if args.schedule == "two_stage":
        shares.fill_(1.0 if k < args.switch else args.share)
    if k % args.interval:
        return
    if terrain_ladder is not None:
        terrain_ladder.advance()
        full_tasks.copy_(terrain_ladder.routes())
        kind_seen.copy_(terrain_ladder.mask())
        if args.allocation == "uniform":
            task_shares.copy_(kind_seen.float() / kind_seen.sum(1, keepdim=True))
    # The success of every task from every rung, smoothed over the trials.
    ended = trial["episodes"].sum(0)
    rate = trial["success"].sum(0) / ended.clamp(min=1.0)
    # A course counts the share of its waypoints reached from each rung, so that its worlds follow its progress
    # before it succeeds as a whole.
    if args.course_credit == "waypoints":
        progress = trial["waypoints"].sum(0) / ended.clamp(min=1.0) / SEGMENTS
        rate = torch.where((stride > 0)[:, None], progress, rate)
    if args.allocation == "progress":
        # Absolute change includes forgetting. Clip imitation is assessed from
        # reference starts, course and goal practice from displaced starts.
        change = torch.where(ended > 0, (rate - success_rate).abs(), 0.0)
        signal = torch.stack([change[:, -1], change[:, :-1].mean(1)])
    elif transfer is not None:
        signal = transfer.read()
    if args.allocation in ("progress", "transfer"):
        allocation_score.lerp_(signal, args.smooth)
        task_shares.copy_(tournament(allocation_score, kind_seen))
    success_rate.copy_(torch.where(ended > 0.0, torch.lerp(success_rate, rate, args.smooth), success_rate))
    if args.starts in ("loss", "frontier"):
        # An episode that fails from a rung where one from the next rung succeeds is lost between the two: the
        # worlds that start on the clip start there, and a few everywhere.
        on_clip = success_rate[:, : RUNGS - 1]
        ahead = torch.cat([on_clip[:, 1:], torch.ones(TASKS, 1, device=DEVICE)], dim=1)
        lost = (ahead - on_clip).clamp(min=0.0) + 0.1
        stretch_shares.copy_(lost / lost.sum(1, keepdim=True))
    if args.starts == "frontier":
        p = ((start_counts[1] + 1) / (start_counts[0] + 2)).view(TASKS, WMAX)
        priority = 0.05 + 4 * p * (1 - p)
        if args.transition_weight:
            # Compare the next leg from its standing reset with the same leg after a real arrival.
            # Sample the preceding leg so the learner encounters its own incoming poses and velocities.
            # Weight by arrival probability and shrink differences with few observations.
            arrivals = start_counts[1].view(TASKS, WMAX)
            conditional = ((start_counts[2] + 1) / (start_counts[1] + 2)).view(TASKS, WMAX)
            confidence = arrivals / (arrivals + 16.0)
            gap = (p[:, 1:] - conditional[:, :-1]).clamp_min(0.0)
            transition_gap[:, :-1] = valid_start[:, 1:] * gap * confidence[:, :-1]
            priority += args.transition_weight * p * transition_gap
        start_weights.copy_(valid_start * priority)
        start_counts.mul_(1.0 - args.smooth)
    if args.schedule == "progress":
        # The share falls from one to its final value as the tracking worlds stop losing their clips.
        tracked = 1.0 - (stats["lost"][:, 1].sum() / stats["episodes"][:, 1].sum().clamp(min=1.0)).item()
        progress = min(max(progress + (args.move if tracked > 0.7 else -args.move), 0.0), 1.0)
        shares.fill_(1.0 + progress * (args.share - 1.0))
    if args.schedule == "credit":
        # The learner with the larger share of tracking worlds is the first. The one whose evaluation worlds succeed
        # more often gives the other its policy, and the share moves towards its own.
        score = trial["success"].sum((1, 2)) / trial["episodes"].sum((1, 2)).clamp(min=1.0)
        lead = (score[0] - score[1]).item()
        if abs(lead) > args.margin:
            winner, loser = (0, 1) if lead > 0.0 else (1, 0)
            learners[loser].agent.load_state_dict(learners[winner].agent.state_dict())
            for name in ("first", "second", "count", "lr"):
                getattr(learners[loser], name).copy_(getattr(learners[winner], name))
            base = min(max(base + (args.move if lead > 0.0 else -args.move), args.delta), 1.0 - args.delta)
        shares[0], shares[1] = base + args.delta, base - args.delta
        trials.append({"iteration": k, "score": score.tolist(), "base": base})
    if args.schedule == "deficit" or args.allocation in ("deficit", "height"):
        # Tracking worlds are for what the policy cannot do from the frames of the clip, goal worlds for what it
        # cannot do away from them: each kind gets worlds by the share of the evaluation worlds that still fail.
        on_clip, away = 1.0 - success_rate[:, : RUNGS - 1].mean(1), 1.0 - success_rate[:, RUNGS - 1]
        # What the goal worlds and the tracking worlds of a task are wanted for: what fails away from the clip, and
        # what fails on it. With the gate, a kind of world counts only where it can teach: tracking worlds where
        # the teacher succeeds, and goal worlds where the policy already succeeds from the frames of the clip. A
        # tracker has no teacher: its worlds count where it already succeeds in part.
        wanted = torch.stack([away, on_clip])
        if args.gate:
            wanted = torch.stack([(1.1 - on_clip) * away, (1.1 - on_clip if args.tracker else teachable) * on_clip])
        # On a task without a clip only goal worlds remove failures, from the clip start as from displaced starts:
        # they are wanted for both, where the policy succeeds in part.
        fails = 0.5 * (on_clip + away)
        wanted[0] = torch.where(goal_only, (1.1 - fails if args.gate else 1.0) * fails, wanted[0])
        if args.allocation in ("deficit", "height"):
            # A task gets the worlds of a kind by its share of what they are wanted for, and a few besides.
            # Exclude held-out and ineligible tasks before computing the exploration floor.
            wanted = wanted.masked_fill(~kind_seen, 0.0)
            floor = wanted + 0.05 * wanted.max(1, keepdim=True).values.clamp(min=1.0e-3)
            task_shares.copy_(kind_seen * floor / (kind_seen * floor).sum(1, keepdim=True))
    if args.schedule == "deficit":
        goal_want, track_want = (kind_seen * wanted).sum(1).tolist()
        base = max(track_want / (track_want + goal_want + 1.0e-6), args.floor)
        shares.fill_(base)
        count = seen.sum().item()
        trials.append(
            {
                "iteration": k,
                "on_clip": (seen * on_clip).sum().item() / count,
                "away": (seen * away).sum().item() / count,
                "base": base,
            }
        )
    if matching is not None:
        task_shares[1].copy_(matching.read(fixed_walk=args.fixed_walk))
    if paired is not None:
        paired.allocate(task_shares[1], args.practice_rule)
    if args.shuffle_allocation:
        first_role = 1 if matching is not None or args.shuffle_tracking_only else 0
        selected = task_shares[first_role:]
        selected.copy_(shuffle_allocation(selected, kind_seen[first_role:], shuffle_rng))
    elif args.preserve_walk_share:
        task_shares[1].copy_(preserve_walk_share(task_shares[1], kind_seen[1], walking))
    if args.allocation_role != "both":
        fixed = 0 if args.allocation_role == "clips" else 1
        task_shares[fixed].copy_(kind_seen[fixed].float() / kind_seen[fixed].sum())
    for value in trial.values():
        value.zero_()


print(
    f"SETUP obs {obs['policy'].shape[1]} critic {obs['critic'].shape[1]} training worlds {T} evaluation worlds {E}"
    f" clips {len(clips)}x{len(levels)} tasks {TASKS} learners {A} hand contact frames {HAND_SHARE:.2f}"
    f" unsafe start frames {float(UNSAFE_FRAME.float().mean()):.2f}",
    flush=True,
)
history, trials, progress = [], [], 0.0
wp.synchronize()
begin = time.perf_counter()
for k in range(1, args.iterations + 1):
    if late.any() and k == int(args.late_from * args.iterations) + 1:
        # The late clips then take ``late_share`` of the worlds of each kind that they can have, the others the rest.
        kind_seen = torch.stack([seen, seen & ~goal_only])
        early, joined = (kind_seen & ~late).float(), (kind_seen & late).float()
        has = (joined.sum(1, keepdim=True) > 0).float()
        task_shares.copy_(early / early.sum(1, keepdim=True).clamp(min=1.0) * (1.0 - args.late_share * has)
                          + joined / joined.sum(1, keepdim=True).clamp(min=1.0) * args.late_share)  # fmt: skip
        print(f"LATE clips join at iteration {k}")
    if expert is not None:
        distill_weights(k)
    obs = rollout(obs)
    if paired is not None:
        updates.fit(learners[0])
    for a, ppo in enumerate(learners):
        if args.frozen:
            ppo.t = 0
            continue
        if args.kl_final is not None:
            # Late updates move the policy less, so that its last checkpoints settle instead of swinging.
            kl_begin, kl_end = (float(x) for x in args.kl_decay.split(","))
            decayed = min(max((k / args.iterations - kl_begin) / (kl_end - kl_begin), 0.0), 1.0)
            ppo.kl.fill_(args.kl * (args.kl_final / args.kl) ** decayed)
        ppo.update(obs["policy"][train[a]], obs["critic"][train[a]], transfer=transfer)
    if split is not None:
        guide.kl.copy_(learners[0].kl)
        guide.update(split.inputs(obs["critic"], split.tracker), obs["critic"][split.tracker])
    if style is not None and not args.frozen:
        # Early on, every training world may track: the discriminator learns once goal worlds give transitions.
        fake = torch.cat(style_fake)
        style_fake.clear()
        if len(fake):
            style.update(fake)

    if k % args.log_interval == 0 or k == args.iterations:
        wp.synchronize()
        episodes = stats["episodes"].sum(0).clamp(min=1.0)
        # The evaluation of a run is that of the learner whose evaluation worlds succeed most often.
        rate = evaluation["success"].sum((1, 2)) / evaluation["episodes"].sum((1, 2)).clamp(min=1.0)
        leader = int(rate.argmax())
        by_rung = evaluation["success"][leader].sum(0) / evaluation["episodes"][leader].sum(0).clamp(min=1.0)
        unseen = evaluation["success"][leader][~seen].sum(0) / evaluation["episodes"][leader][~seen].sum(0).clamp(
            min=1.0
        )
        row = {
            "iteration": k,
            "samples_m": k * args.steps * T / 1.0e6,
            "time": time.perf_counter() - begin,
            "shares": shares.tolist(),
            "share": shares.mean().item(),
            "goal/success": (stats["success"][:, 0].sum() / episodes[0]).item(),
            "goal/steps": (stats["steps"][:, 0].sum() / episodes[0]).item(),
            "track/steps": (stats["steps"][:, 1].sum() / episodes[1]).item(),
            "track/lost": (stats["lost"][:, 1].sum() / episodes[1]).item(),
            "eval/rungs": by_rung.tolist(),
            "eval/episodes": evaluation["episodes"][leader].tolist(),
            "eval/tasks": (evaluation["success"][leader] / evaluation["episodes"][leader].clamp(min=1.0)).tolist(),
            "eval/learners": rate.tolist(),
            "eval/unseen": unseen.tolist(),
            "eval/waypoints": (
                evaluation["waypoints"][leader] / evaluation["episodes"][leader].clamp(min=1.0)
            ).tolist(),
            "task_shares": task_shares.tolist(),
            "transitions_by_task": transition_counts.tolist(),
            "transition_gap": transition_gap.tolist() if args.transition_weight else None,
            "start_weights": start_weights.tolist() if args.starts == "frontier" else None,
            "stretch_shares": stretch_shares.tolist() if args.starts in ("frontier", "loss") else None,
            "std": learners[leader].agent.log_std.exp().mean().item(),
            # The largest KL, learning rate and gradient norm of the updates since the last row, and the returns.
            "watch": learners[leader].watch.tolist(),
            "returns": [learners[leader].agent.returns.mean.item(), learners[leader].agent.returns.var.sqrt().item()],
            "wild": wild.tolist(),
            "kl_target": learners[leader].kl.item(),
        }
        if motion is not None:
            row["motion_error"] = (motion_totals[0] / motion_totals[1].clamp_min(1)).item()
            if args.motion_ladder:
                row["motion_weight"] = args.motion_cost * terrain_ladder.height_fraction().item()
            motion_totals.zero_()
        if paired is not None:
            if args.practice_rule in practice.GAP_RULES:
                paired.support_gap = source_support.gap(paired.updates.eligible)
            row["practice"] = paired.log()
        if split is not None:
            row["joint_tracker"] = {
                "fields": ["episodes", "terminated", "steps"],
                "student": guide_stats[0].tolist(),
                "tracker": guide_stats[1].tolist(),
                "worlds_each": split.tracker.stop - split.tracker.start,
                "std": guide.agent.log_std.exp().mean().item(),
            }
            guide_stats.zero_()
            if approaches is not None:
                row["tracking_support"] = source_support.log()
        if support is not None:
            row["climb_support"] = support.log()
        if supported_clearance is not None:
            row["swing_credit"] = supported_clearance.log()
        if approaches is not None:
            row["approach_resets"] = approaches.log()
            row["assisted_support"] = support.log(assisted=True)
        if style is not None:
            # The discriminator's mean output on the clips and on the goal worlds, and the goal worlds' style reward.
            row["style"] = {**style.log, "reward": (style_seen[0] / style_seen[1].clamp(min=1.0)).item()}
            style_seen.zero_()
        if full_count:
            if terrain_ladder is not None:
                row["terrain_levels"] = terrain_ladder.level.tolist()
            row["full/episodes"] = full_stats[0].tolist()
            row["full/completion"] = (full_stats[1] / full_stats[0].clamp_min(1)).tolist()
            row["full/progress"] = (full_stats[2] / full_stats[0].clamp_min(1)).tolist()
            if finish_clock is not None:
                row["full/finish_clock"] = finish_clock.read()
            row["tracking_fraction"] = (transition_counts[1].sum() / transition_counts.sum()).item()
            if matching is not None:
                row["full/failed_legs"] = matching.failures.long().tolist()
                if not history:
                    row["full/step_heights"] = matching.steps.tolist()
                    row["clip/step_heights"] = matching.clips.tolist()
            full_stats.zero_()
        if args.frozen:
            if args.contact_regions:
                if mismatches.item():
                    raise RuntimeError("Contact region flags disagree with the original termination")
                row["eval/after_hold_terms"] = after_hold_terms.tolist()
            row["eval/stable_finishes"] = evaluation["stable"][leader].tolist()
            row["eval/settled"] = evaluation["settled"][leader].tolist()
            row["eval/lost_finish"] = evaluation["lost_finish"][leader].tolist()
            row["eval/held_speed_sum"] = evaluation["speed"][leader].tolist()
            row["eval/held_speed_source"] = "com_projection"
        if args.drop_audit:
            row["eval/drop_milestones"] = drop_counts.tolist()
            if args.drop_probe:
                row["eval/drop_arrivals"] = zeros(TASKS).index_add_(0, eval_task, drops.arrived.float()).tolist()
        if down_windows:
            row["down_tracking_starts"] = {name: tracking_starts[i:j].tolist() for name, (i, j) in down_windows.items()}
            tracking_starts.zero_()
        if args.allocation in ("progress", "transfer"):
            row["allocation_scores"] = allocation_score.tolist()
        history.append(row)
        rungs = " ".join(f"{value:.2f}" for value in row["eval/rungs"])
        print(
            f"LOG {k} {row['samples_m']:.0f}M {row['time']:.0f}s share {row['share']:.2f} track steps"
            f" {row['track/steps']:.0f} lost {row['track/lost']:.2f} goal steps {row['goal/steps']:.0f} success"
            f" {row['goal/success']:.2f} eval by rung {rungs} std {row['std']:.2f}"
            + (
                f" style D {row['style']['real']:.2f}/{row['style']['fake']:.2f} r {row['style']['reward']:.2f}"
                if style
                else ""
            ),
            flush=True,
        )
        # The share of each kind's episodes that each termination ended.
        for kind_name, kind in (("goal", 0), ("track", 1)):
            count = stats["episodes"][:, kind].sum().clamp(min=1.0)
            shares_ = {name: (causes["terms"][kind, t] / count).item() for t, name in enumerate(terminations)}
            shares_["expired"] = (causes["expired"][kind] / count).item()
            for t, steps_ in enumerate(EARLY):
                shares_[f"in{steps_}"] = (causes["early"][kind, t] / count).item()
            row[f"{kind_name}/ends"] = shares_
            print(f"  ends {kind_name}: " + " ".join(f"{n} {v:.2f}" for n, v in shares_.items() if v >= 0.005))
        if args.starts == "sgs":
            probability = sgs_weights().view(len(course_tasks), WMAX + 1)
            row["sgs/by_slot"] = probability.sum(0).tolist()
            filled = sgs_count.clamp(max=args.sgs_history)
            row["sgs/success"] = (sgs_outcomes.sum(-1) / filled.clamp(min=1.0)).tolist()
        # Many courses: their success from the first waypoint and the share of waypoints reached, by level.
        if len(course_tasks) > 12:
            for level in levels:
                some = [t for t in course_tasks.tolist() if f" z{level} " in names[t]]
                done_ = sum(row["eval/tasks"][t][0] for t in some) / max(len(some), 1)
                part = sum(row["eval/waypoints"][t][0] / WAYPOINTS[t].item() for t in some) / max(len(some), 1)
                print(f"  courses z{level}: success {done_:.2f} waypoints {part:.2f}")
        for t in (stride > 0).nonzero().flatten().tolist() if len(course_tasks) <= 12 else []:
            print(
                f"  {names[t]}: success {row['eval/tasks'][t][0]:.2f} waypoints {row['eval/waypoints'][t][0]:.2f}"
                f" of {WAYPOINTS[t].item()}, by start {' '.join(f'{v:.2f}' for v in row['eval/tasks'][t])}"
            )
        if args.out:
            # Live monitors should see one complete interval even while a long history is being serialized.
            temporary = f"{args.out}.{os.getpid()}.tmp"
            with open(temporary, "w") as file:
                json.dump(
                    {
                        "args": vars(args),
                        "physics_dt": cfg.sim.dt,
                        "step_dt": env.step_dt,
                        "tasks": names,
                        "seen": seen.tolist(),
                        "history": history,
                        "trials": trials,
                    }
                    | (
                        {"ends": ends.tolist(), "terms": terminations, "failure_terms": failure_terms.tolist()}
                        if args.frozen
                        else {}
                    ),
                    file,
                )
            os.replace(temporary, args.out)
        if args.save:
            torch.save(learners[0].agent.state_dict(), args.save)
    if args.save and args.snapshot_interval and k % args.snapshot_interval == 0:
        stem, extension = os.path.splitext(args.save)
        torch.save(learners[0].agent.state_dict(), f"{stem}_{k}{extension}")
    # The schedule reads the statistics of the tracking worlds before a log row clears them.
    schedule(k)
    if k % args.log_interval == 0:
        transition_counts.zero_()
        for value in (*stats.values(), *evaluation.values(), *causes.values(), wild):
            value.zero_()
        for ppo in learners:
            ppo.watch.zero_()
print(f"TRAIN {time.perf_counter() - begin:.1f} s, graphs {env.num_graphs}")
if args.course_trace:
    if opening[slice(T, None) if args.support_audit else recorded].any():
        raise RuntimeError("Incomplete course trace. Increase evaluation iterations to cover every deadline.")
    np.savez_compressed(
        args.course_trace,
        frames=torch.stack(trace_frames).cpu().numpy(),
        vertical_forces=torch.stack(trace_vertical).cpu().numpy(),
        vertical_links=np.array(CONTACT_LINKS),
        length=trace_length.cpu().numpy(),
        success=trace_success[:replicas].cpu().numpy(),
        stable=trace_stable[:replicas].cpu().numpy(),
        terms=trace_flags.cpu().numpy(),
        term_names=np.array(terminations),
        joint_names=np.array([robot.joint_names[joint] for joint in moved]),
        joint_pos_limits=robot.data.joint_pos_limits.torch[0, moved].cpu().numpy(),
        contact_names=np.array(trace_sensor.sensor_names),
        task_names=np.array(names),
        eval_task=eval_task[:replicas].cpu().numpy(),
        rung=rung[:replicas].cpu().numpy(),
        step_dt=env.step_dt,
        **(support_history.export(eval_task, rung, trace_success, trace_stable) if args.support_audit else {}),
    )
if args.save:
    torch.save(learners[0].agent.state_dict(), args.save)
if args.video:
    # The camera of a world looks at the middle of its tile from a fixed place: the evaluation worlds only.
    def act(policy_obs):
        actions[:T] = 0.0
        actions[T:] = evaluation_actions(learners[0], evaluation_input(policy_obs), slice(T, N))
        if args.playback:
            # Put the robot on the frames of its clip, one per step and then the last in place of the simulation.
            task = tasks[eval_task]
            frame = (task[:, 1] + shown[0]).clamp(max=task[:, 3] - 1)
            shown[0] += 1
            pose = root_pose[frame].clone()
            pose[:, :3] += origin[T:]
            worlds = torch.arange(T, N, device=DEVICE)
            robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=worlds)
            robot.write_root_velocity_to_sim_index(root_velocity=zeros(E, 6), env_ids=worlds)
            joints = clip_joints[frame]
            robot.write_joint_state_to_sim_index(position=joints, velocity=torch.zeros_like(joints), env_ids=worlds)
            actions[T:] = 0.0
        return command()

    # The training worlds are not shown: they wait far from the tiles.
    origin[:T, 0] += 1000.0
    shown = [0]
    clip_joints = arrays[mdp2.term_state(START, "clip_joint_pos")].torch

    look_at = lambda: origin + torch.tensor([0.0, 0.0, 0.9], device=DEVICE)  # noqa: E731
    if os.environ.get("DECK_FOLLOW"):  # Follow the robot instead of the course.
        look_at = lambda: robot.data.root_link_pose_w.torch[:, :3]  # noqa: E731
    record(env, act, args.video, args.video_steps, int(np.ceil(np.sqrt(N))), eye=(2.8, -3.4, 1.5), roots=look_at)
if args.trace:
    # The joints of the evaluation worlds at every step, with the clip of their task, to measure how they move.
    data = robot.data
    rows = {
        name: []
        for name in (
            "joint_pos",
            "joint_vel",
            "target",
            "effort",
            "root",
            "body",
            "body_vel",
            "done",
            "stage",
            "episode",
            "contact",
            "normal_z",
            "goal_completed",
            "terms",
            "obs",
        )
    }
    contact_sensor = env.scene["contact_forces"]
    obs = attach_preview(env.reset()[0])
    # The explicit reset starts a new episode in every world, including those mid-stride in the last rollout.
    fresh.fill_(True)
    with torch.no_grad():
        for _ in range(args.video_steps):
            actions[:T] = 0.0
            actions[T:] = evaluation_actions(learners[0], evaluation_input(obs["policy"]), slice(T, N))
            if args.drive:
                actions[T:] = teacher_actions(obs, slice(T, N))
            obs, _, terminated, truncated, _ = env.step(command())
            obs = attach_preview(obs)
            command(terminated | truncated)
            rows["joint_pos"].append(data.joint_pos.torch[T:, moved].clone())
            rows["joint_vel"].append(data.joint_vel.torch[T:, moved].clone())
            rows["target"].append(data.joint_pos_target.torch[T:, moved].clone())
            rows["root"].append(data.root_link_pose_w.torch[T:, :7].clone())
            rows["body"].append(data.body_link_pose_w.torch[T:, :, :3].clone())
            rows["body_vel"].append(link_linear_velocity(data, slice(T, None), slice(None)))
            rows["effort"].append(robot.actuators.applied_effort.torch[T:, moved].clone())
            rows["done"].append((terminated | truncated)[T:].clone())
            reached = completed_goal(
                env.transition.reward_terms.torch[:, goal_index],
                env.transition.termination_terms.torch,
                deadline_index,
                truncated,
            )
            rows["goal_completed"].append(reached[T:].clone())
            rows["terms"].append(env.transition.termination_terms.torch[T:].clone())
            rows["obs"].append(obs["policy"][T:].clone())
            rows["stage"].append(stage[T:].clone())
            rows["episode"].append(episode[T:].clone())
            # The largest contact force on each link over the step [N].
            rows["contact"].append(contact_sensor.data.net_forces_w_history.torch[T:].norm(dim=-1).amax(1).clone())
            # Use the reaction at the sample time for comparisons with reconstructed pad positions.
            rows["normal_z"].append(contact_sensor.data.net_normal_forces_w_history.torch[T:, 0, :, 2].clone())
    table = arrays[mdp2.term_state(START, "clip_joint_pos")].torch
    np.savez(
        args.trace,
        **{name: torch.stack(values).cpu().numpy() for name, values in rows.items()},
        clip_joint_pos=table.cpu().numpy(),
        tasks=tasks.cpu().numpy(),
        rung=rung.cpu().numpy(),
        eval_task=eval_task.cpu().numpy(),
        origin=origin[T:].cpu().numpy(),
        clip_root_pose=root_pose.cpu().numpy(),
        moved=np.array(moved),
        body_names=np.array(robot.body_names),
        contact_names=np.array(contact_sensor.sensor_names),
        joint_names=np.array([robot.joint_names[joint] for joint in moved]),
        joint_pos_limits=data.joint_pos_limits.torch[0, moved].cpu().numpy(),
        joint_vel_limits=data.joint_vel_limits.torch[0, moved].cpu().numpy(),
        joint_effort_limits=data.joint_effort_limits.torch[0, moved].cpu().numpy(),
        task_names=np.array(names),
        term_names=np.array(terminations),
        clip_body_pos=arrays[mdp2.term_state(START, "clip_body_pos")].torch.cpu().numpy(),
        step_dt=env.step_dt,
    )
env.close()
