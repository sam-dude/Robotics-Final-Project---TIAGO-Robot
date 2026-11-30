'''This node plans to given degrees and updates waypoint'''
import py_trees
import numpy as np

class PlanToBackByDegree(py_trees.behaviour.Behaviour):
    '''
    This node plans to back of the robot given degrees, distance and updates waypoint
    ---------
    Assumes the degrees is reachable
    the waypoint is placed directly around the robot width, this allows for a turn in place behaviour
    ---------
    Params
    name: str
    blackboard:
    theta: angle along which the waypoint is placed
    dist: how much the waypoint should be placed
    '''
    def __init__(self, name, blackboard, theta, dist):
        super(PlanToBackByDegree, self).__init__(name)
        self.robot=blackboard.read("robot")
        self.blackboard=blackboard
        self.theta=theta
        self.dist = dist

    def setup(self):
        self.logger.debug(" %s [PlannToDegree::setup()]   " % self.name)

    def initialise(self):
        self.timestep = int(self.robot.getBasicTimeStep())
        
        self.gps = self.robot.getDevice('gps')
        self.gps.enable(self.timestep)
        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)


        self.logger.debug(" %s [PlannToDegree::initialise()]" % self.name)

    def update(self):
        d = self.dist # 0.26
        c = self.compass.getValues()
        theta = np.arctan2(c[0], c[1])
        self.xw = self.gps.getValues()[0]
        self.yw = self.gps.getValues()[1]

        if self.theta == 0:
            y = self.yw
            x = self.xw + d
        elif self.theta == np.pi / 2:
            y = self.yw + d
            x = self.xw
        elif self.theta == -np.pi/2:
            y = self.yw - d
            x = self.xw
        elif self.theta == abs(np.pi):
            y = self.yw
            x = self.xw - d

        waypoint = [x, y]

        self.blackboard.write('waypoints', np.array([[self.xw, self.yw], waypoint]))
        print("Planned to back path for {}".format(self.name))
        return py_trees.common.Status.SUCCESS

        # a distance of the robot width along degrees
        # we can specify degrees based on quadrant. so that we have perfectly aligning robot
