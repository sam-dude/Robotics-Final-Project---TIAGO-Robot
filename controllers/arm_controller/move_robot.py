import numpy as np
import py_trees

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



class MoveRobot(py_trees.behaviour.Behaviour):
    name: str
    blackboard: object
    joint_coords: object
    def __init__(self, name: str, blackboard: object, joint_coords: object):
        """
        A Node to move the Robot to a desired Pose

        Attributes:
        robot (obj): the robot object
        blackboard (obj): the read shared memory for
        joint_coords (obj): desired pose
        """
        super(MoveRobot, self).__init__(name)
        self.robot=blackboard.read("robot")
        self.blackboard=blackboard
        self.joint_coords=joint_coords

    def setup(self):
        self.logger.debug(" %s [MoveRobotArm::setup()]" % self.name)

        

    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())
        self.gps = self.robot.getDevice('gps')
        self.gps.enable(self.timestep)
        self.joints = {}
        for joint in robot_joints.keys():
            self.joints[joint] = self.robot.getDevice(joint)

        self.encoders = {}
        for joint in robot_sensors.keys():
            self.encoders[joint] = self.robot.getDevice(robot_sensors[joint])
            self.encoders[joint].enable(self.timestep)

        self.joints['gripper_left_finger_joint'].enableForceFeedback(self.timestep)
        self.joints['gripper_right_finger_joint'].enableForceFeedback(self.timestep)

        self.logger.debug(" %s [MoveRobotArm::initialise()]" % self.name)

    def delay(self, time):
        '''delays by time (seconds)'''
        now_time = self.robot.getTime()
        target_time = self.robot.getTime()+time
        while target_time-now_time>0:
            now_time = self.robot.getTime()

            self.robot.step(self.timestep)

    def update(self):

        # go to right most object, center the robot to it. then move forward if need, com
        # move sequence to coords in the jc,
        # for each coords move the robot 
        threshold = 0.001
        com_error = 0

        # if action is close Gripper we use force treshold to terminate the action
        if self.name == "closeGripper":
            # print("Running CLose Gripper")
            l_finger_force = self.joints['gripper_left_finger_joint'].getForceFeedback()
            r_finger_force = self.joints['gripper_right_finger_joint'].getForceFeedback()
            if l_finger_force <= -10:
                # l_finger_current_pos = self.encoders['gripper_left_finger_joint'].getValue()
                # self.joints['gripper_left_finger_joint'].setPosition(l_finger_current_pos)
                # r_finger_current_pos = self.encoders['gripper_left_finger_joint'].getValue()
                # self.joints['gripper_left_finger_joint'].setPosition(r_finger_current_pos)
                print(f"{self.name} is reached")
                self.delay(2)
                return py_trees.common.Status.SUCCESS

        for joint_name in self.joint_coords:
            self.joints[joint_name].setPosition(self.joint_coords[joint_name])
            # read the currrent pose
            current_pos = self.encoders[joint_name].getValue()
            desired_pos = self.joint_coords[joint_name]

            error = desired_pos - current_pos
            com_error += error ** 2
        
        # calculate the error if error is lower than 0.001
        # move to next action
        if com_error < threshold:
            print(f"{self.name} is reached")
            if self.name == "openGripper" or self.name == "closeGripper":
                self.delay(1)
            return py_trees.common.Status.SUCCESS
        
        return py_trees.common.Status.RUNNING
    
    def terminate(self, new_status: py_trees.common.Status):
        # clean up the joints trying to set the position
        # for joint_name in self.joint_coords:
        #     current_pos = self.encoders[joint_name].getValue()
        #     self.joints[joint_name].setPosition(current_pos)
        # print("Clean up previous joint movements.")
        self.logger.debug(f"  {self.name} [MoveRobot::terminate().terminate()][{self.status}->{new_status}]")


