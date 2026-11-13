
import math
import py_trees
from ikpy.chain import Chain
from ikpy.link import OriginLink, URDFLink
import numpy as np
from to_trans_matrix import build_transformation_matrix


robot_joints = {
       'torso_lift_joint' : 0.35,
       'arm_1_joint' : 1.68,
       'arm_2_joint' : 0,
       'arm_3_joint' : 0,
       'arm_4_joint' : 1.011,
       'arm_5_joint' : 0,
       'arm_6_joint' : 0,
       'arm_7_joint' : 0,
       'gripper_left_finger_joint' : 0.04,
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

part_names = ("head_2_joint", "head_1_joint", "torso_lift_joint", "arm_1_joint",
                    "arm_2_joint",  "arm_3_joint",  "arm_4_joint",      "arm_5_joint",
                    "arm_6_joint",  "arm_7_joint",  "wheel_left_joint", "wheel_right_joint")

class MoveRobotStraightBackward(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, blackboard: object, dist: float):
        """
        This class move the Robot Straight backward given distance
        Parameters
        ----------
        param name: the name of node
        param blackboard: py_tree shared memory
        param dist: dersired distance backward to move the robot
        """
        super(MoveRobotStraightBackward, self).__init__(name)
        self.robot = blackboard.read("robot")
        self.blackboard = blackboard
        self.dist = dist
        self.camera = self.robot.getDevice("camera")
        self.object_matrices = {}

        # 1. Transform from Head Joint to the Camera Pose frame
        T_head_to_pose = np.array([
            [1, 0, 0, 0.107],
            [0, 1, 0, 0.0802],
            [0, 0, 1, 0.0],
            [0, 0, 0, 1]
        ])

        # 2. Transform from Camera Pose frame to Astra body frame 
        T_pose_to_astra = np.array([
            [1,  0,  0, -0.028],
            [0,  0,  1, -0.035],
            [0, -1,  0, -0.009],
            [0,  0,  0,  1]
        ])

        # 3. Transform from Astra body frame to the final Camera Sensor frame
        T_astra_to_sensor = np.array([
            [1, 0, 0, 0.027],
            [0, 1, 0, 0.011],
            [0, 0, 1, 0.034],
            [0, 0, 0, 1]
        ])

        # Combine the static chain to get the final complete T_3_C matrix
        self.T_3_C = T_head_to_pose @ T_pose_to_astra @ T_astra_to_sensor


    def setup(self):
        self.logger.debug(" %s  [SeeAndAlignRobot::setup()]   " % self.name)


    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())
        self.camera.enable(self.timestep)
        self.camera.recognitionEnable(self.timestep)

        self.leftMotor = self.robot.getDevice("wheel_left_joint")
        self.rightMotor = self.robot.getDevice("wheel_right_joint")
        self.leftMotor.setPosition(float('inf'))
        self.rightMotor.setPosition(float('inf'))

        self.leftMotor.setVelocity(0.0)
        self.rightMotor.setVelocity(0.0)
        lidar_x = 0.202

        # initialise joints
        self.joints = {}
        for joint in robot_joints.keys():
            self.joints[joint] = self.robot.getDevice(joint)

        self.encoders = {}
        for joint in robot_sensors.keys():
            self.encoders[joint] = self.robot.getDevice(robot_sensors[joint])
            self.encoders[joint].enable(self.timestep)

        # set the X along which the robot should translate
        # initialise the gps and compass to track the robot translations
        gps = self.robot.getDevice('gps')
        gps.enable(self.timestep)

        compass = self.robot.getDevice('compass')
        compass.enable(self.timestep)
        gps_x, gps_y = gps.getValues()[0], gps.getValues()[1]
        c = compass.getValues()
        theta = np.arctan2(c[0], c[1])

        self.init_xw = gps_x - lidar_x * np.cos(theta)
        self.init_yw = gps_y - lidar_x * np.sin(theta)
        # trying to create angle relative to the robot forward. Likely straight forward
        # currently still picks the relative



    def update(self):
        # constants
        p1 = 1.5
        p2 = 3.5
        timestep = self.timestep
        MAX_RHO_CONTRIB = 3.5
        reach_dist=0.25
        lidar_x = 0.202



        # initialise the gps and compass to track the robot translations
        gps = self.robot.getDevice('gps')
        gps.enable(timestep)

        compass = self.robot.getDevice('compass')
        compass.enable(timestep)
        gps_x, gps_y = gps.getValues()[0], gps.getValues()[1]
        c = compass.getValues()
        theta = np.arctan2(c[0], c[1])

        # given robot initial postion
        self.init_xw
        self.init_yw

        # translate forward at contant velocity till distance is convered
        # currrent robot location
        xw = gps_x - lidar_x * np.cos(theta)
        yw = gps_y - lidar_x * np.sin(theta)

        distance_covered = np.sqrt((xw - self.init_xw)**2 + (yw - self.init_yw)**2)

        # move robot at constance speed
        self.leftMotor.setVelocity(-1.0)
        self.rightMotor.setVelocity(-1.0)

        if abs(distance_covered) > self.dist:
            self.leftMotor.setVelocity(0.0)
            self.rightMotor.setVelocity(0.0)
            print("[Robot Moved Backward] Goal reached successfully!")
            return py_trees.common.Status.SUCCESS


        return py_trees.common.Status.RUNNING