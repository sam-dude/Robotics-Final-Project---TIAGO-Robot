'''ik and move robot'''

import math
import py_trees
from ikpy.chain import Chain
from ikpy.utils import geometry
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

class IkandMOveRobot(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, blackboard: object, behaviour: str, ikResultsDirect=np.array([])):
        """
        This node moves the robot arm to target
        """
        super(IkandMOveRobot, self).__init__(name)
        self.robot = blackboard.read("robot")
        self.blackboard = blackboard
        self.camera = self.robot.getDevice("camera")
        self.my_chain = Chain.from_urdf_file("tiago_urdf.urdf", last_link_vector=[0.004, 0,-0.1741], base_elements=["base_link", "base_link_Torso_joint", "Torso", "torso_lift_joint", "torso_lift_link", "torso_lift_link_TIAGo front arm_joint", "TIAGo front arm"])
        self.ikTargetIk = None
        self.object_matrices = {}
        self.has_run_ik = False
        self.ikResults = None
        self.ikResultsTrajectory = None
        self.ikResultsDirect = ikResultsDirect
        self.behaviour = behaviour
        
        for link_id in range(len(self.my_chain.links)):

            # This is the actual link object
            link = self.my_chain.links[link_id]
            
            # I've disabled "torso_lift_joint" manually as it can cause
            # the TIAGO to become unstable.
            if link.name not in part_names or  link.name =="torso_lift_joint":
                # print("Disabling {}".format(link.name))
                self.my_chain.active_links_mask[link_id] = False

         # build a target position from the matrix
        # object matrices are represented relative to body frame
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
        self.logger.debug(" %s  [IkandMOveRobot::setup()]   " % self.name)


    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())
        self.camera.enable(self.timestep)
        self.camera.recognitionEnable(self.timestep)
        self.marker = self.robot.getFromDef("marker").getField("translation")

        self.joints = {}
        self.encoders = {}
        
        for joint in robot_sensors.keys():
            self.joints[joint] = self.robot.getDevice(joint)
            self.encoders[joint] = self.robot.getDevice(robot_sensors[joint])
            self.encoders[joint].enable(self.timestep)


        self.motors = []
        for link in self.my_chain.links:
            if link.name in part_names and link.name != "torso_lift_joint":
                motor = self.robot.getDevice(link.name)

                # Make sure to account for any motors that
                # require a different maximum velocity!
                # motor.setVelocity(1)
                    
                position_sensor = motor.getPositionSensor()
                position_sensor.enable(self.timestep)
                self.motors.append(motor)


    # helper functions
    def calculateIk(self, offset_target,  orient=True, orientation_mode="Y", target_orientation=[0,0,1]):
        '''
        This will calculate the iK given a target in robot coords
        ----------
        Parameters

        param offset_target: a vector specifying the target position of the end effector
        param orient: whether or not to orient, default True
        param orientation_mode: either "X", "Y", or "Z", default "Y"
        param target_orientation: the target orientation vector, default [0,0,1]

        Returns
        ----------
        trajectory: array
        '''
        # print("Target to calculate for Ik {}".format(offset_target))
        # Get the initial position of the motors
        initial_position = [0,0,0,0] + [m.getPositionSensor().getValue() for m in self.motors] + [0,0,0,0]
        
        # Calculate IK
        ikResults = self.my_chain.inverse_kinematics(offset_target, initial_position=initial_position,  target_orientation = [0,0,1], orientation_mode="Y")

        # try smooth movement
        start = self.my_chain.forward_kinematics(initial_position)
        # target_orientation_mat = geometry.to_transformation_matrix(target_orientation)
        # end = geometry.to_transformation_matrix(offset_target, target_orientation_mat)
        # print(f"Start: {start}. End: {end}")
        # frames = geometry.interpolate_frames(start, end, n_steps=50)

        # calculate using trajectory
        # trajectory = self.my_chain.inverse_kinematics_trajectory_frame(frames, initial_position=initial_position, orientation_mode="all")

        # let's try to revert back to old Ikresults
        return ikResults


        # Reset the ikTarget (deprec)
        # ikTarget = offset_target
        
        return trajectory

    def moveArmToTarget(self, ikResults):
        '''Moves arm to given ikResults'''
        for res in range(len(ikResults)):
            if self.my_chain.links[res].name in part_names and self.my_chain.links[res].name != "torso_lift_joint":
                # print(f"link {res} is {self.my_chain.links[res].name}")
                self.robot.getDevice(self.my_chain.links[res].name).setPosition(ikResults[res])

    def checkArmAtPosition(self, ikResults, cutoff=0.00005):
        '''Checks if arm is at position, given ikResults'''
        # print("Checking arm at target")

        # Get the initial positions of the motors
        initial_position = [0,0,0,0] + [m.getPositionSensor().getValue() for m in self.motors] + [0,0,0,0]

        # build detailed error
        error_details = {}
        # Calculate the arm
        arm_error = 0
        for item in range(14):
            arm_error += (initial_position[item] - ikResults[item])**2
            # error_details[self.my_chain.links[item].name] = (initial_position[item] - ikResults[item])**2
        arm_error = math.sqrt(arm_error)
        # print(f"Arm Error {arm_error}")
        if arm_error < cutoff:
            return True
        return False

    def getTargetFromObject(self, recognised_objects):
        ''' Gets a target vector from a list of recognised objects '''
        # let's try this first
        target = recognised_objects[0].getPosition()

        # or we can build it using the transformation matrix
        # read the transformation matrix
        T_0_1 = np.array([
        [1,0,0,0],
        [0,1,0,0], 
        [0,0,1,0.6+self.encoders['torso_lift_joint'].getValue()],
        [0,0,0,1]])

        # rotatry head joint <- add the rotation value
        T_1_2 = np.array([
            [1,0,0,0.182],
            [0,1,0,0],
            [0,0,1,0],
            [0,0,0,1]
        ])
        r_theta_2 = self.encoders['head_1_joint'].getValue()
       
        r_2 = np.array([
            [np.cos(r_theta_2), -np.sin(r_theta_2), 0, 0],
            [np.sin(r_theta_2), np.cos(r_theta_2), 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        T_1_2 = T_1_2 @ r_2

        #tilt head joint <- add the rotation value
        T_2_3 = np.array([
            [1,0,0,0.005],
            [0,0,-1,0],
            [0,1,0,0.098],
            [0,0,0,1],
        ])

        r_theta_3 = self.encoders['head_2_joint'].getValue()
        r_3 = np.array([
            [np.cos(r_theta_3), 0, np.sin(r_theta_3), 0],
            [0, 1, 0, 0],
            [-np.sin(r_theta_3), 0, np.cos(r_theta_3), 0],
            [0, 0, 0, 1]
        ])

        T_2_3 = T_2_3 @ r_3

        # camera to base
        T_0_C = T_0_1 @ T_1_2 @ T_2_3 @ self.T_3_C

        target_array = []
        for idx, obj in enumerate(recognised_objects):
            model = obj.getModel()  
            p = list(obj.getPosition())
            p = np.array([*p, 1])
            r = list(obj.getOrientation())

            matrix_key = f"C_T_{idx}"
            
            if model == "jam jar" or "honey jar":
                # build transformation matrix of the seen object then multiply to transpose
                self.object_matrices[matrix_key] = T_0_C @  build_transformation_matrix(p,r)
                # object to base| 0 = base, O = object
                T_0_O = self.object_matrices[matrix_key]
                fourth_col = T_0_O[:, 3]
                # we might need to displace x displace by the factor of the object itself
                # retrieve number of object picked from blackboard
                objects_picked = self.blackboard.read("objects_picked")
                # this works well for object 1
                if objects_picked == 0:
                    x = fourth_col[0] - 0.2
                    y = fourth_col[1] + 0.06
                    z = fourth_col[2]

                # let's try for Jar Jam <- this works for Jar Jam
                # these offsets are tuned to work, not really advisable in real life
                if objects_picked == 1:
                    x = fourth_col[0] - 0.2
                    y = fourth_col[1] + 0.165
                    z = fourth_col[2]

                if objects_picked == 2:
                    x = fourth_col[0] - 0.2
                    y = fourth_col[1] + 0.12
                    z = fourth_col[2]

                # if we want to lift the object up we need to change the target
                if self.behaviour == "lifting":
                    x = fourth_col[0] - 0.2
                    y = fourth_col[1]
                    z = fourth_col[2] + 0.22
                o_target = [x, y, z]
                # add the object postion relative to the robot
                target_array.append(o_target)

        # select the first recognised object
        offset_target = target_array[0]
        # if self.marker:
        #     self.marker.setSFVec3f([offset_target[0], offset_target[1], offset_target[2]])

        return offset_target

    def update(self):
        self.traj_index = 0
        # if there is specified IKResults, move robot arm directly there. 
        if self.ikResultsDirect.any():
            self.moveArmToTarget(self.ikResultsDirect)
            if self.checkArmAtPosition(self.ikResultsDirect, cutoff=0.0005):
                print("Arm at Position, Exiting...")
                # save the object position to blackboard to do further IK to move arm to object
                # self.blackboard.write("last_object_position", [target[0] + 0.2, target[1] - 0.60, target[2]])
                # print(f" Target stored at IK: {[target[0] + 0.2, target[1] - 0.60, target[2]]}")
                return py_trees.common.Status.SUCCESS

            return py_trees.common.Status.RUNNING
        # lets start again
        recognized_objects = self.camera.getRecognitionObjects()
        
    
        target = self.getTargetFromObject(recognized_objects)
        # print(f" Target used for placement: {target}")
        # Trying to make the IK run once
        if not self.has_run_ik:
            # self.ikResultsTrajectory = self.calculateIk(target)
            self.ikResults = self.calculateIk(target)
            self.has_run_ik = True

        # # Exit Condition
        # if self.has_run_ik and self.ikResultsTrajectory.any():
        #     if self.traj_index == len(self.ikResultsTrajectory):
        #         print("Arm at Lifted Position, Exiting...") if self.behaviour == "lifting" else print("Arm at Position, Exiting...")
        #         # save the object position to blackboard to do further IK to move arm to object
        #         self.blackboard.write("last_object_position", [target[0] + 0.2, target[1] - 0.60, target[2]])
        #         # print(f" Target stored at IK: {[target[0] + 0.2, target[1] - 0.60, target[2]]}")
        #         return py_trees.common.Status.SUCCESS
        #     joints = self.ikResultsTrajectory[self.traj_index]  # one row per frame
        #     # robot.move_to(joints)
        #     self.moveArmToTarget(joints)
        #     if self.checkArmAtPosition(joints, cutoff=0.0005):
        #         self.traj_index += 1

        # let's try to revert back to old Ikresults
        if self.has_run_ik and self.ikResults.any():
            # robot.move_to(joints)
            self.moveArmToTarget(self.ikResults)
            if self.checkArmAtPosition(self.ikResults, cutoff=0.0005):
                print("Arm at Lifted Position, Exiting...") if self.behaviour == "lifting" else print("Arm at Position, Exiting...")
                return py_trees.common.Status.SUCCESS
           

        return py_trees.common.Status.RUNNING