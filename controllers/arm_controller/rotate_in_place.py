
import math
import py_trees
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

class RotateRobotInPlace(py_trees.behaviour.Behaviour):
    '''
    This node rotate the robot in place
    -----------
    It reads the last_reached_theta from blackboard
    the rotate based on the quadrat that theta falls
    '''
    def __init__(self, name: str, blackboard: object):
        super(RotateRobotInPlace, self).__init__(name)
        self.robot = blackboard.read("robot")
        self.blackboard = blackboard

    def setup(self):
        self.logger.debug(" %s  [RotateRobotInPlace::setup()]   " % self.name)


    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())

        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)

        self.gps = self.robot.getDevice('gps')
        self.gps.enable(self.timestep)

        self.leftMotor = self.robot.getDevice("wheel_left_joint")
        self.rightMotor = self.robot.getDevice("wheel_right_joint")
        self.leftMotor.setPosition(float('inf'))
        self.rightMotor.setPosition(float('inf'))

        self.leftMotor.setVelocity(0.0)
        self.rightMotor.setVelocity(0.0)

        # joints and encoders
        self.joints = {}
        for joint in robot_joints.keys():
            self.joints[joint] = self.robot.getDevice(joint)

        self.encoders = {}
        for joint in robot_sensors.keys():
            self.encoders[joint] = self.robot.getDevice(robot_sensors[joint])
            self.encoders[joint].enable(self.timestep)

        print("[Rotate Robot in Place]")
        self.logger.debug(" %s [RotateRobotInPlace::initialise()]" % self.name)
    # helper functions



    def update(self):
        # constants
        p1 = 1.5
        p2 = 3.5
        lidar_x = 0.202

        gps_x, gps_y = self.gps.getValues()[0], self.gps.getValues()[1]
        c = self.compass.getValues()
        # theta is probably displaced hence the not turn in place, since this compass is shifted forward
        theta = np.arctan2(c[0], c[1])

        xw = gps_x - lidar_x * np.cos(theta)
        yw = gps_y - lidar_x * np.sin(theta)

        theta_at_reached = self.blackboard.read("theta_at_reached")
        alpha = np.arctan2(np.sin(theta), np.cos(theta))
        turn_speed = max(min(p1 * alpha, 1.5), -1.5)
        # print(f"Theta at reached: {theta_at_reached}")

        # first quadrant 0 < theta <  π/2
        if theta_at_reached > 0.06 and theta_at_reached < np.pi / 2 + 0.2:
            # print(f"Theta at reached: {theta_at_reached}, Quadrant 1")
            # turn clockwise towards 0
            leftSpeed  = 0.6
            rightSpeed =  -0.62
            self.leftMotor.setVelocity(leftSpeed)
            self.rightMotor.setVelocity(rightSpeed)
            if theta < 0.06:
                self.leftMotor.setVelocity(0.0)
                self.rightMotor.setVelocity(0.0)
                print("[RotateRobotInPlace] Goal reached successfully!")
                return py_trees.common.Status.SUCCESS
        # second quadrant 0 > theta > - π/2
        elif theta_at_reached < -0.06 and theta_at_reached > -np.pi / 2:
            print(f"Theta at reached: {theta_at_reached}, Quadrant 2")
            # turn anti-clockwise towards 0
            leftSpeed  = -turn_speed
            rightSpeed =  turn_speed
            self.leftMotor.setVelocity(leftSpeed)
            self.rightMotor.setVelocity(rightSpeed)
            if theta > -0.06:
                self.leftMotor.setVelocity(0.0)
                self.rightMotor.setVelocity(0.0)
                print("[RotateRobotInPlace] Goal reached successfully!")
                return py_trees.common.Status.SUCCESS
        # third quadrant  -π/2 > theta > - π
        elif theta_at_reached < -np.pi / 2 and theta_at_reached > -np.pi - 0.2:
            # print(f"Theta at reach: {theta_at_reached}, Theta: {theta} Quadrant 3")
            # turn clockwise towards pi
            leftSpeed  = 0.6
            rightSpeed =  -0.62
            self.leftMotor.setVelocity(leftSpeed)
            self.rightMotor.setVelocity(rightSpeed)
            if theta < -np.pi + 0.2:
                self.leftMotor.setVelocity(0.0)
                self.rightMotor.setVelocity(0.0)
                print("[RotateRobotInPlace] Goal reached successfully!")
                return py_trees.common.Status.SUCCESS
        # fourth quadrant  π > theta >  π/2
        elif theta_at_reached < np.pi - 0.1 and theta_at_reached > np.pi / 2:
            print(f"Theta at reached: {theta_at_reached}, Quadrant 4")
            # turn anti-clockwise towards pi
            leftSpeed  = -turn_speed
            rightSpeed =  turn_speed
            self.leftMotor.setVelocity(leftSpeed)
            self.rightMotor.setVelocity(rightSpeed)
            if theta > np.pi - 0.1:
                self.leftMotor.setVelocity(0.0)
                self.rightMotor.setVelocity(0.0)
                print("[RotateRobotInPlace] Goal reached successfully!")
                return py_trees.common.Status.SUCCESS
        # final condition to simply return success


        return py_trees.common.Status.RUNNING


# what if we plan forward simply