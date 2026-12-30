import math


def destination_cost(point,pickups,home_x,home_y,weight):
    x,y=point[:2]
    if pickups:
        return .002*min(math.hypot(p[0]-x,p[1]-y) for p in pickups)
    return weight*(abs(x-home_x)+.25*abs(y-home_y))


def guidance_cost(path,pickups,home_x,home_y,weight,step_frames):
    if len(path)<2*step_frames or step_frames<1:
        return 0.
    def cost(i):
        return destination_cost(path[i-1],pickups,home_x,home_y,weight)
    return cost(step_frames*2)-cost(step_frames)


def guide(solver):
    from solvers import asteroid_capitalist as flight
    if not isinstance(solver,flight.Solver):
        return solver
    frames=round(flight.TURN/flight.DT)
    class Directed(flight.Solver):
        def _cost(self,path,threats):
            penalty=super()._cost(path,threats)
            return penalty+guidance_cost(path,self.powerups,self.home_x,flight.H/2,flight.HOME_W,frames)
    return Directed()
