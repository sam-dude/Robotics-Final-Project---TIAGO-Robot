import py_trees
import numpy as np

class NavigationWithRotStop(py_trees.behaviour.Behaviour):
    '''
    This node Naviagates with Angle termination
    ----------
    Parameters
    param name: name of the node
    param blackboard: shareed node memory
    param theta: rotation position to which the movement should terminate
    '''
    def __init__(self, name, blackboard, theta):
        super(NavigationWithRotStop, self).__init__(name)
        self.robot=blackboard.read("robot")
        self.blackboard=blackboard
        self.theta = theta

    def setup(self):
        

        self.logger.debug(" %s [Navigation::setup()] " % self.name)

    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())
        self.marker = self.robot.getFromDef("marker").getField("translation")
        self.gps = self.robot.getDevice('gps')
        self.gps.enable(self.timestep)
        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)

        self.leftMotor = self.robot.getDevice("wheel_left_joint")
        self.rightMotor = self.robot.getDevice("wheel_right_joint")
        self.leftMotor.setPosition(float('inf'))
        self.rightMotor.setPosition(float('inf'))

        
        self.leftMotor.setVelocity(0.0)
        self.rightMotor.setVelocity(0.0)

        self.index = 0
        self.theta_at_reached = None

        self.logger.debug(" %s [Navigation::initialise()]" % self.name)
        self.WP=self.blackboard.read("waypoints")

    def delay(self, time):
        '''delays by time (seconds)'''
        now_time = self.robot.getTime()
        target_time = self.robot.getTime()+time
        while target_time-now_time>0:
            now_time = self.robot.getTime()

            self.robot.step(self.timestep)

    def update(self):
        self.logger.debug(" %s [Navigation::update()]" % self.name)
        self.reached = False

        c = self.compass.getValues()
        reach_dist=0.25
        lidar_x = 0.202
        p1 = 1.5
        p2 = 3.5
        MAX_RHO_CONTRIB = 3.5
        ALPHA_THRESHOLD = 0.20
        ALPHA_REENTER   = 0.35
        ALPHA_DEADBAND  = 0.05

        mode = 'turn'

        timestep = self.timestep

        gps = self.robot.getDevice('gps')
        gps.enable(timestep)

        compass = self.robot.getDevice('compass')
        compass.enable(timestep)

        gps_x, gps_y = gps.getValues()[0], gps.getValues()[1]
        c = compass.getValues()
        theta = np.arctan2(c[0], c[1])

        xw = gps_x - lidar_x * np.cos(theta)
        yw = gps_y - lidar_x * np.sin(theta)

        target_x, target_y = self.WP[self.index]

        if self.marker:
            self.marker.setSFVec3f([target_x, target_y, 0.05])

        # print(f"[Debug Rotate and Nav] theta: {theta}, desired theta: {self.theta}")
        # terminates at angle
        if round(theta, 2) == round(self.theta, 2) or round(theta, 2) < round(self.theta, 2):
            self.leftMotor.setVelocity(0.0)
            self.rightMotor.setVelocity(0.0)
            print("[NavigationWithRotStop] Success. Stopped at {}!".format(theta))
            return py_trees.common.Status.SUCCESS
            self.delay(3)


        rho   = np.sqrt((xw - target_x)**2 + (yw - target_y)**2)
        alpha = np.arctan2(target_y - yw, target_x - xw) - theta
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))

        if rho < reach_dist:
            if self.index < len(self.WP) - 1:
                self.index += 1
                mode = 'turn'
                print(f"[follow_path] Waypoint {self.index}/{len(self.WP)-1} reached -> next ({self.WP[self.index][0]:.2f}, {self.WP[self.index][1]:.2f})")
                return py_trees.common.Status.RUNNING
            else:
                #  the robot has reached the goal here
                # store theta for next node Rotate in Place
                self.blackboard.write("theta_at_reached", theta)
                self.leftMotor.setVelocity(0.0)
                self.rightMotor.setVelocity(0.0)

                print("[follow_path] Goal reached successfully!")
                return py_trees.common.Status.SUCCESS
                self.delay(3)
                
                

        if mode == 'drive' and abs(alpha) > ALPHA_REENTER:
            mode = 'turn'
        elif mode == 'turn' and abs(alpha) < ALPHA_THRESHOLD:
            mode = 'drive'

        if mode == 'turn':
            turn_speed = max(min(p1 * alpha, 2.0), -2.0)
            leftSpeed  = -turn_speed
            rightSpeed =  turn_speed
        else:
            effective_alpha = alpha if abs(alpha) > ALPHA_DEADBAND else 0.0
            rho_contrib     = min(p2 * rho, MAX_RHO_CONTRIB)
            leftSpeed  = -p1 * effective_alpha + rho_contrib
            rightSpeed =  p1 * effective_alpha + rho_contrib

        leftSpeed  = max(min(leftSpeed,  6.28), -6.28)
        rightSpeed = max(min(rightSpeed, 6.28), -6.28)

        self.leftMotor.setVelocity(leftSpeed)
        self.rightMotor.setVelocity(rightSpeed)

        return py_trees.common.Status.RUNNING

        