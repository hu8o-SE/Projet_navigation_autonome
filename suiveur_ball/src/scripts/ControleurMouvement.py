#!/usr/bin/env python3

import rospy
from geometry_msgs.msg import Twist
from suiveur_ball.msg import ia_info


class ControleurMouvement:
    def __init__(self):
        self.rate = rospy.Rate(rospy.get_param('freq_control'))
        self.lin_x = 0.0
        self.ang_z = 0.0
        self.obj_x = 0
        self.obj_y = 0
        self.MODE_ARRET = 1
        self.MODE_SUIVI = 2
        self.mode = self.MODE_SUIVI
        self.velocity = Twist()
        self.publisher = rospy.Publisher('cmd_vel', Twist, queue_size=1)
        self.subscriber = rospy.Subscriber('/ai_object', ia_info, self.ia_callback)
        
    def run(self):
        while not rospy.is_shutdown():
            try:
                if self.mode == self.MODE_ARRET:
                    self.drive(0.0,0.0)
                
                if self.mode == self.MODE_SUIVI:
                    self.pid_balle(0.3, 1, self.obj_x, self.obj_y)
                    
                self.publisher.publish(self.velocity)
                self.rate.sleep()

            except rospy.ROSInterruptException:
                #self.write_video()
                pass

    def drive(self, vit_lin, vit_ang):
        self.velocity.linear.x = vit_lin
        self.velocity.angular.z = vit_ang
    
    def pid_balle(self, Kp_lin, Kp_ang, x, y):
      if (x==0 and y==0):
        self.velocity.linear.x = 0
        self.velocity.angular.z = 0.5
      else:
        self.velocity.linear.x = Kp_lin*(96-y)
        self.velocity.angular.z = 0#Kp_ang*(64-x)
        
    def ia_callback(self, msg):
        self.obj_x = msg.obj_x
        self.obj_y = msg.obj_y
        


if __name__ == '__main__':
    rospy.init_node('ctrl_mouv_node')
    cm = ControleurMouvement()
    cm.run()
    rospy.spin()