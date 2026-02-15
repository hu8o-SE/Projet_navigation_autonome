#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import time
from geometry_msgs.msg import Twist, Point

class CerveauAutonome:
    def __init__(self):
        rospy.init_node('cerveau_autonome_node')
        
        self.Kp = 0.013  
        self.Kd = 0.015  
        self.V_MAX = 0.22      # Vitesse max ligne droite
        self.V_VIRAGE = 0.12   # Vitesse ralentie virages 
    
        self.COEFF_FREINAGE = 0.15 
        
        # REGLAGES PIETON 
        self.TEMPS_APPROCHE_NORMAL = 3.0  
        self.TEMPS_APPROCHE_COURT = 1.5
          
        self.pub_vel = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.sub_info = rospy.Subscriber('/road_error', Point, self.update_data)

        self.velocity = Twist()
        self.rate = rospy.Rate(20)

        self.erreur_actuelle = 0
        self.erreur_precedente = 0
        self.statut = -1 
        
        self.pieton_gere = False      
        self.timer_pieton = 0 
        self.est_aligne_depart = False
        self.obstacle_robot_vu = False


        rospy.loginfo("DOUBLE")

    def update_data(self, msg):
        self.statut = int(msg.z)
        if self.statut in [1, 2, 3, 4, 5]:
            self.erreur_actuelle = msg.x

    def run(self):
        while not rospy.is_shutdown():
    

            # PRIORITE 1 : OBSTACLE ROBOT (Code 4)
            if self.statut == 4:
                rospy.loginfo_throttle(1, "OBSTACLE ROBOT...")
                self.obstacle_robot_vu = True 
                self.arret()
                
                    
            elif self.pieton_gere:
                if time.time() - self.timer_pieton > 0.5:
                    self.pieton_gere = False

        
            
            elif self.statut == 2 and not self.pieton_gere:
                self.routine_pieton()
                self.obstacle_robot_vu = False

            elif self.statut in [1, 2, 3, 5]:
                self.conduire()
            
            else:
                self.arret()

            self.pub_vel.publish(self.velocity)
            self.rate.sleep()

    def routine_pieton(self):
        temps_depuis_dernier = time.time() - self.timer_pieton
        
        if self.timer_pieton == 0 or temps_depuis_dernier > 5.0:
            duree_approche = self.TEMPS_APPROCHE_NORMAL
            rospy.loginfo(f"PIETON 1 (Normal) -> Approche {duree_approche}s")
        else:
            duree_approche = self.TEMPS_APPROCHE_COURT
            rospy.loginfo(f"PIETON 2 (Rapide) -> Approche {duree_approche}s")
        
        # APPROCHE
        start_approach = time.time()
        while time.time() - start_approach < duree_approche:
            self.drive(self.V_VIRAGE, 0.0) 
            self.pub_vel.publish(self.velocity)
            self.rate.sleep()
            
        rospy.loginfo("STOP 3 SECONDES")
        
        # ARRET
        self.drive(0.0, 0.0)
        self.pub_vel.publish(self.velocity)
        rospy.sleep(3.0) 
        
        #TRAVERSEE 
        rospy.loginfo("Je traverse...")
        start_traverse = time.time()
        while time.time() - start_traverse < 1.5: 
            self.drive(0.15, 0.0) 
            self.pub_vel.publish(self.velocity)
            self.rate.sleep()
            
        self.pieton_gere = True
        self.timer_pieton = time.time()
        self.est_aligne_depart = True 
        rospy.loginfo("Retour conduite.")

    def conduire(self):
        P = self.erreur_actuelle
        D = self.erreur_actuelle - self.erreur_precedente
        
        rotation = (self.Kp * P) + (self.Kd * D)
        
        vitesse_calculee = self.V_MAX - (abs(rotation) * self.COEFF_FREINAGE)
        
        if vitesse_calculee < self.V_VIRAGE:
            vitesse_calculee = self.V_VIRAGE
        
   
        if vitesse_calculee > self.V_MAX:
            vitesse_calculee = self.V_MAX

        # Alignement
        if not self.est_aligne_depart:
            if abs(P) > 20:
                # Si pas aligne, 
                rospy.loginfo_throttle(0.5, "ALIGNEMENT DEPART...")
                self.drive(0.0, -rotation)
            else:
                rospy.loginfo("GO ! ")
                self.est_aligne_depart = True
                self.drive(vitesse_calculee, -rotation)
        else:
            self.drive(vitesse_calculee, -rotation)
        
        self.erreur_precedente = self.erreur_actuelle

    def arret(self):
        self.drive(0.0, 0.0)

    def drive(self, lin, ang):
        self.velocity.linear.x = lin
        self.velocity.angular.z = max(-1.5, min(1.5, ang))

if __name__ == '__main__':
    try:
        CerveauAutonome().run()
    except rospy.ROSInterruptException:
        pass