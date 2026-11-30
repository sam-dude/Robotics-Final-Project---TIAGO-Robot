"""arm_controller controller."""

import numpy as np
from ik_and_move_robot import IkandMOveRobot
from planning import Planning
from scipy.stats import chi
import py_trees
from controller import Robot, Supervisor
from move_robot import MoveRobot
from navigation import Navigation
from see_and_align import SeeAndAlignRobot
from move_robot_forward import MoveRobotStraightForward
from move_robot_backward import MoveRobotStraightBackward
from rotate_in_place import RotateRobotInPlace
from plan_to_degree import PlanToDegree
from plan_to_front import PlanToFrontByDegree
from navigation_rot import NavigationWithRotStop
from py_trees.composites import Sequence, Parallel, Selector



# create the Robot instance.
robot = Supervisor()

# get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(timestep)
camera.recognitionEnable(timestep)


# You should insert a getDevice-like function in order to get the
# instance of a device of the robot. Something like:
#  motor = robot.getDevice('motorname')
#  ds = robot.getDevice('dsname')
#  ds.enable(timestep)

robot_joints = {
       'torso_lift_joint' : 0.0,
       'arm_1_joint' : 0,
       'arm_2_joint' : 0,
       'arm_3_joint' : 0,
       'arm_4_joint' : 0,
       'arm_5_joint' : 0,
       'arm_6_joint' : 0,
       'arm_7_joint' : 0,
       'gripper_left_finger_joint' : 0,
       'gripper_right_finger_joint': 0,
       'head_1_joint': 0,
       'head_2_joint':0
}

robot_sensors = {
       'torso_lift_joint' : 'torso_lift_joint_sensor',
       'arm_1_joint' : 'arm_1_joint_sensor',
       'arm_2_joint' : 'arm_2_joint_sensor',
       'arm_3_joint' : 'arm_3_joint_sensor',
       'arm_4_joint' : 'arm_4_joint_sensor',
       'arm_5_joint' : 'arm_5_joint_sensor' ,
       'arm_6_joint' : 'arm_6_joint_sensor',
       'arm_7_joint' : 'arm_7_joint_sensor',
       'gripper_left_finger_joint': 'gripper_left_sensor_finger_joint',
       'gripper_right_finger_joint': 'gripper_right_sensor_finger_joint',
       'head_1_joint': 'head_1_joint_sensor',
       'head_2_joint': 'head_2_joint_sensor'
}

JC = { 
    'LiftTorso': {'torso_lift_joint' : 0.22},
    'LowerTorso': {'torso_lift_joint' : 0.1},
    'LowererTorso': {'torso_lift_joint' : 0.0},
    'positionArmToFront': {
        'arm_1_joint': 1.7,
        'arm_2_joint': 0.2,
        'arm_3_joint': 1.5,
        'arm_6_joint': 0.4,
    },
    'zeroArmConfig': {
        'arm_1_joint' : 0.7,
       'arm_2_joint' : 0,
       'arm_3_joint' : 0,
       'arm_4_joint' : 0,
       'arm_5_joint' : 0,
       'arm_6_joint' : 0,
       'arm_7_joint' : 0,
    },
    'openGripper' : {'gripper_left_finger_joint' : 0.045,
                        'gripper_right_finger_joint': 0.045},
    'closeGripper': {'gripper_left_finger_joint' : 0.0,
                        'gripper_right_finger_joint': 0.0},
    'moveArmUp': {
        'arm_1_joint' : 0.71,
       'arm_2_joint' : 1.02,
       'arm_3_joint' : -2.815,
       'arm_4_joint' : 1.011,
    },

}

# this is an IK config for robot to have the arm to self for second stage of pick and place
robot_arm_to_self = np.array([0,0,0,0,0.2,0.35,-1.0,0.8,-0.5,1.1,-1.4,0,0,0])

waypoints = [
    (0.46, -0.1),
    (0.48, 0.1)
]

class Blackboard:
    def __init__(self):
        self.data = {}
    def write(self, key, value):
        self.data[key] = value
    def read(self, key):
        return self.data.get(key)



blackboard = Blackboard()
blackboard.write('robot', robot)
blackboard.write("JC", JC)
blackboard.write("robot_joints", robot_joints)
blackboard.write("waypoints", waypoints)
blackboard.write("camera", camera)

# track number of object picked
objects_picked = 0
#track object last position
last_object_position = []
theta_at_reached = None
blackboard.write("objects_picked", objects_picked)
blackboard.write("theta_at_reached", theta_at_reached)
blackboard.write("last_object_position", last_object_position)

# while object is less than 3

# trying to fine tune the target coords for the pick ups
# it seems the world dynamics changes as the webots world reloads

class UpdateNumObjectsPicked(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, blackboard: object):
        super(UpdateNumObjectsPicked, self).__init__(name)
        self.blackboard = blackboard

    def update(self):
        self.objects_picked = self.blackboard.read("objects_picked")
        

        if (self.objects_picked < 3):
            self.objects_picked += 1
            self.blackboard.write("objects_picked", self.objects_picked)
            print(f"[UpdateNumObjectsPicked] object picked: {self.objects_picked}")
            return py_trees.common.Status.SUCCESS
        else:
            print("All Object Picked")
            return py_trees.common.Status.FAILURE

tree = Sequence("Main", children=[
    Sequence("Jar 1", children=[
        Parallel("Configure the robot to initial position", children=[
            MoveRobot("Move Torso", blackboard, JC["LiftTorso"]),
            MoveRobot("Open Gripper", blackboard, JC["openGripper"]),
            MoveRobot("Move Arm to up", blackboard, JC['moveArmUp']),
        ], policy=py_trees.common.ParallelPolicy.SuccessOnAll()),
        Planning("Plan to Sink", blackboard, (0.58, -0.27)),
        Navigation("Move to Sink", blackboard),
        # then retarget the robot to match the object in a straight line so that the robot can move straight to grab it
        SeeAndAlignRobot("Align Robot to Object", blackboard),
        # if possible to use planning algorithm directly, by feeding an automatically generated coordinate.
        IkandMOveRobot("Move Arm to Close To Target", blackboard, None),
        # move the robot forward
        MoveRobotStraightForward("Move Robot forward", blackboard, 0.11),
        # MoveArmToTarget("Move Arm to Target", blackboard),
        MoveRobot("closeGripper", blackboard, JC["closeGripper"]),
        # we might need to lift up a bit
        IkandMOveRobot("Move Arm to Close To Target", blackboard, "lifting"),
        # move back
        MoveRobotStraightBackward("Move Robot Backward", blackboard, 0.16),
        # plan and navigate to Table
        # Planning("Plan to Table", blackboard, (0.12, -0.848)),
        Planning("Plan to Table", blackboard, (0.44, -0.74)),
        Navigation("Move to Table", blackboard, "align"),
        # then plan directly adjacent to. account for robot radius
        # what if we automatically target the width of the robot
        Planning("Plan to Closer Table", blackboard, (0.20, -1.0)),
        Navigation("Move to Closer Table", blackboard, "align"),
        # probably rotate in place
        # RotateRobotInPlace("Rotate Robot in place", blackboard),
        # complete pcik and place by opening gripper
        MoveRobot("Lower Torso", blackboard, JC["LowerTorso"]),
        MoveRobot("openGripper", blackboard, JC["openGripper"]),
        MoveRobot("Move Torso", blackboard, JC["LiftTorso"]),
        UpdateNumObjectsPicked("Update Objected Picked", blackboard)
    ], memory=True),
    #---------- Yayyy! it works. a complete pick and place ------------#
    #----------        STAGE 2 - pick second jar           ------------#
    #----------        Honey Jar                           ------------#
    Sequence("Jar 2", children=[
        # IkandMOveRobot("Move Arm to Close To Target", blackboard, None, robot_arm_to_self),
        Parallel("Configure the robot to initial position", children=[
            MoveRobot("Move Torso", blackboard, JC["LiftTorso"]),
            MoveRobot("Open Gripper", blackboard, JC["openGripper"]),
            # IkandMOveRobot("Move Arm to Close To Target", blackboard, None, robot_arm_to_self),
            MoveRobot("Move Arm to up", blackboard, JC['moveArmUp']),
        ], policy=py_trees.common.ParallelPolicy.SuccessOnAll()),
        
        Planning("Plan to Sink", blackboard, (0.52, 0.53)),
        Navigation("Move to Sink", blackboard),
        # Planning("Plan Closer to Sink", blackboard, (0.49, 0.79)),
        # Navigation("Move Closer to Sink", blackboard),
        
        # try plan to degree instead, then terminates navigation at degree
        
        PlanToDegree("Rotate Towards Sink", blackboard, 0),
        NavigationWithRotStop("Move after Rotate Towards Sink", blackboard, 0),
        
        # instead can we plan and move
        # RotateRobotInPlace("Rotate Robot in place", blackboard),
        # then retarget the robot to match the object in a straight line so that the robot can move straight to grab it
 
        # if possible to use planning algorithm directly, by feeding an automatically generated coordinate.
        
        # move the robot forward
        MoveRobotStraightBackward("Move Robot Backward", blackboard, 0.2),
        
        # MoveRobotStraightForward("Move Robot forward", blackboard, 0.1),
        # SeeAndAlignRobot("Align Robot to Object", blackboard),

        IkandMOveRobot("Move Arm to Close To Target", blackboard, None),

        # we can plan directly in front so that the arm can move towards the object
        # like we did in PlanToDegree
        # notice we use the theta for the Rotate Towards Sink node
        PlanToFrontByDegree("Move Robot forward", blackboard, 0, 0.25),
        Navigation("Move Robot forward", blackboard),
        
        # MoveRobotStraightForward("Move Robot forward", blackboard, 0.14),

        # MoveArmToTarget("Move Arm to Target", blackboard),
        MoveRobot("closeGripper", blackboard, JC["closeGripper"]),
        # we might need to lift up a bit
        IkandMOveRobot("Move Arm to Close To Target", blackboard, "lifting"),
        # move back
        MoveRobotStraightBackward("Move Robot Backward", blackboard, 0.3),
        # plan and navigate to Table
        Planning("Plan to Table", blackboard, (0.33, -0.73)),
        Navigation("Move to Table", blackboard, "negative"),
        # probably rotate in place
        RotateRobotInPlace("Rotate Robot in place", blackboard),
        # complete pcik and place by opening gripper
        MoveRobot("Lower Torso", blackboard, JC["LowerTorso"]),
        MoveRobot("openGripper", blackboard, JC["openGripper"]),
        MoveRobot("Move Torso", blackboard, JC["LiftTorso"]),
        UpdateNumObjectsPicked("Update Objected Picked", blackboard)
    ], memory=True),
    #---------- Yayyy! it works. a complete pick and place ------------#
    #----------        STAGE 3 - pick second jar           ------------#
    #----------        Jar Jam                             ------------#
    Sequence("Jar 3", children=[
        # move back a bit
        MoveRobotStraightBackward("Move Robot Backward", blackboard, 0.21),
        # IkandMOveRobot("Move Arm to Close To Target", blackboard, None, robot_arm_to_self),
        Parallel("Configure the robot to initial position", children=[
            MoveRobot("Move Torso", blackboard, JC["LiftTorso"]),
            MoveRobot("Open Gripper", blackboard, JC["openGripper"]),
            # IkandMOveRobot("Move Arm to Close To Target", blackboard, None, robot_arm_to_self),
            MoveRobot("Move Arm to up", blackboard, JC['moveArmUp']),
        ], policy=py_trees.common.ParallelPolicy.SuccessOnAll()),
        
        Planning("Plan to Sink", blackboard, (0.35, 0.30)),
        Navigation("Move to Sink", blackboard),
        # rotate towards sink
        PlanToDegree("Rotate Towards Sink", blackboard, 0),
        NavigationWithRotStop("Move after Rotate Towards Sink", blackboard, 0),
        # then retarget the robot to match the object in a straight line so that the robot can move straight to grab it
 
        # if possible to use planning algorithm directly, by feeding an automatically generated coordinate.
        
        # move the robot forward
        MoveRobotStraightBackward("Move Robot Backward", blackboard, 0.1),
        # SeeAndAlignRobot("Align Robot to Object", blackboard),
        MoveRobotStraightForward("Move Robot forward", blackboard, 0.15),
        IkandMOveRobot("Move Arm to Close To Target", blackboard, None),
        
        MoveRobotStraightForward("Move Robot forward", blackboard, 0.23),
        # MoveArmToTarget("Move Arm to Target", blackboard),
        MoveRobot("closeGripper", blackboard, JC["closeGripper"]),
        # we might need to lift up a bit
        IkandMOveRobot("Move Arm to Close To Target", blackboard, "lifting"),
        # move back
        MoveRobotStraightBackward("Move Robot Backward", blackboard, 0.28),
        # plan and navigate to Table
        Planning("Plan to Table", blackboard, (0.32, -0.74)),
        Navigation("Move to Table", blackboard, "negative"),
        # probably rotate in place
        RotateRobotInPlace("Rotate Robot in place", blackboard),
        # complete pcik and place by opening gripper
        MoveRobot("Lower Torso", blackboard, JC["LowererTorso"]),
        MoveRobot("openGripper", blackboard, JC["openGripper"]),
        MoveRobot("Move Torso", blackboard, JC["LiftTorso"]),
        UpdateNumObjectsPicked("Update Objected Picked", blackboard)
    ], memory=True),
], memory=True)    

while robot.step(timestep) != -1:
    tree.tick_once()

    if tree.status == py_trees.common.Status.SUCCESS:
        print("[tiago_controller] Behavior tree completed successfully!")
        break
    elif tree.status == py_trees.common.Status.FAILURE:
        print("[tiago_controller] Behavior tree failed!")
        break

# Enter here exit cleanup code.
