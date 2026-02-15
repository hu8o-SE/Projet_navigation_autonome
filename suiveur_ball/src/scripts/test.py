#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Point
from ultralytics import YOLO


class DetecteurRoute:
    def __init__(self):
        if not rospy.core.is_initialized():
            rospy.init_node('detecteur_route_node', anonymous=False)

        path_model = "/home/ubuntu/catkin_ws/src/suiveur_ball/src/scripts/best.onnx"

        try:
            self.model = YOLO(path_model, task='segment')
            dummy = np.zeros((128, 128, 3), dtype=np.uint8)
            self.model.predict(dummy, imgsz=128, verbose=False, device='cpu')
        except Exception:
            raise SystemExit(1)

        self.CLASS_DOUBLE = 0
        self.CLASS_INVERSE_DOUBLE = 1
        self.CLASS_INVERSE_DROITE = 2
        self.CLASS_DROITE = 3
        self.CLASS_JAUNE = 4
        self.CLASS_PARKING = 5
        self.CLASS_PIETON = 6
        self.CLASS_ROBOT = 7
        self.CLASS_ROUTE = 8

        self.imsize = 128
        self.scan_line = 60

        self.cpt_inv_double = 0
        self.cpt_inv_droite = 0
        self.SEUIL_VALIDATION = 10

        self.sub = rospy.Subscriber(
            '/raspicam_node/image/compressed',
            CompressedImage,
            self.callback,
            queue_size=1,
            buff_size=2**24
        )
        self.pub = rospy.Publisher('/road_error', Point, queue_size=1)

    def callback(self, msg):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                return

            img = cv2.resize(img, (self.imsize, self.imsize))
            results = self.model.predict(img, imgsz=self.imsize, conf=0.35, verbose=False, device='cpu')

            mask_route = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_pieton = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_robot = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_double = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_droite = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_parking = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_inverse_droite = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_inverse_double = np.zeros((self.imsize, self.imsize), dtype=np.uint8)

            route_trouvee = False
            pieton_trouve = False
            robot_trouve = False
            double_fleche = False
            droite_fleche = False
            inverse_double = False
            inverse_droite = False
            parking = False

            if results and results[0].masks is not None:
                for i, box in enumerate(results[0].boxes):
                    cls = int(box.cls.cpu())
                    pts = results[0].masks[i].xy[0].astype(int)
                    if len(pts) == 0:
                        continue

                    if cls == self.CLASS_ROUTE:
                        cv2.fillPoly(mask_route, [pts], 255)
                        route_trouvee = True
                    elif cls == self.CLASS_PIETON:
                        cv2.fillPoly(mask_pieton, [pts], 255)
                        pieton_trouve = True
                    elif cls == self.CLASS_ROBOT:
                        cv2.fillPoly(mask_robot, [pts], 255)
                        robot_trouve = True
                    elif cls == self.CLASS_DOUBLE:
                        cv2.fillPoly(mask_double, [pts], 255)
                        double_fleche = True
                    elif cls == self.CLASS_DROITE:
                        cv2.fillPoly(mask_droite, [pts], 255)
                        droite_fleche = True
                    elif cls == self.CLASS_PARKING:
                        cv2.fillPoly(mask_parking, [pts], 255)
                        parking = True
                    elif cls == self.CLASS_INVERSE_DOUBLE:
                        cv2.fillPoly(mask_inverse_double, [pts], 255)
                        inverse_double = True
                    elif cls == self.CLASS_INVERSE_DROITE:
                        cv2.fillPoly(mask_inverse_droite, [pts], 255)
                        inverse_droite = True

            self.cpt_inv_double = self.cpt_inv_double + 1 if inverse_double else 0
            self.cpt_inv_droite = self.cpt_inv_droite + 1 if inverse_droite else 0
            inverse_double_CONFIRME = (self.cpt_inv_double >= self.SEUIL_VALIDATION)
            inverse_droite_CONFIRME = (self.cpt_inv_droite >= self.SEUIL_VALIDATION)

            msg_out = Point()
            msg_out.x = 0.0
            msg_out.y = 0.0
            msg_out.z = 0.0

            stop_pieton = False
            stop_robot = False

            if pieton_trouve:
                zone_pieton = mask_pieton[80:, 50:-50]
                if np.count_nonzero(zone_pieton) > 300:
                    stop_pieton = True

            if robot_trouve:
                zone_robot = mask_robot[80:, :]
                if np.count_nonzero(zone_robot) > 300:
                    stop_robot = True

            if stop_pieton:
                msg_out.z = 2

            elif stop_robot:
                msg_out.z = 4

            elif double_fleche:
                bande = mask_double[self.scan_line:self.scan_line + 8, :]
                _, pixels_x = np.where(bande > 0)
                if len(pixels_x) > 10:
                    msg_out.x = int(np.mean(pixels_x)) - (self.imsize // 2)
                    msg_out.z = 3
                else:
                    msg_out.z = 1

            elif droite_fleche:
                bande = mask_droite[self.scan_line:self.scan_line + 8, :]
                _, pixels_x = np.where(bande > 0)
                if len(pixels_x) > 10:
                    msg_out.x = int(np.mean(pixels_x)) - (self.imsize // 2)
                    msg_out.z = 5
                else:
                    msg_out.z = 1

            elif inverse_double_CONFIRME:
                bande = mask_inverse_double[self.scan_line:self.scan_line + 8, :]
                _, pixels_x = np.where(bande > 0)
                if len(pixels_x) > 10:
                    msg_out.x = int(np.mean(pixels_x)) - (self.imsize // 2)
                msg_out.z = 7

            elif inverse_droite_CONFIRME:
                bande = mask_inverse_droite[self.scan_line:self.scan_line + 8, :]
                _, pixels_x = np.where(bande > 0)
                if len(pixels_x) > 10:
                    msg_out.x = int(np.mean(pixels_x)) - (self.imsize // 2)
                msg_out.z = 8

            elif parking:
                M = cv2.moments(mask_parking)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    msg_out.x = cx - (self.imsize // 2)
                    msg_out.y = float(M["m00"])

                    if cx > 85:
                        msg_out.z = 9
                    elif cx > 35:
                        msg_out.z = 10
                    else:
                        msg_out.z = 1
                else:
                    msg_out.z = 1

            elif route_trouvee:
                bande = mask_route[self.scan_line:self.scan_line + 15, :]
                _, pixels_x = np.where(bande > 0)
                if len(pixels_x) > 10:
                    msg_out.x = int(np.mean(pixels_x)) - (self.imsize // 2)
                    msg_out.z = 1
                else:
                    msg_out.z = -1

            else:
                msg_out.z = -1

            self.pub.publish(msg_out)

        except Exception:
            pass


if __name__ == '__main__':
    try:
        DetecteurRoute()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass





#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import time
import random
from geometry_msgs.msg import Twist, Point


class controle_navigation:
    def __init__(self):
        rospy.init_node('controle_navigation')

        self.Kp = 0.013
        self.Kd = 0.015
        self.V_MAX = 0.13
        self.V_VIRAGE = 0.12
        self.COEFF_FREINAGE = 0.15

        self.TEMPS_APPROCHE_NORMAL = 1.5
        self.TEMPS_APPROCHE_COURT = 1.2
        self.COOLDOWN_PIETON = 0.5

        self.pub_vel = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.sub_info = rospy.Subscriber('/road_error', Point, self.update_data)

        self.velocity = Twist()
        self.rate = rospy.Rate(20)

        self.erreur_actuelle = 0.0
        self.erreur_precedente = 0.0
        self.statut = -1
        self.parking_area = 0.0

        self.pieton_gere = False
        self.timer_pieton = 0.0

        self.memoire_virage_droite = False
        self.choix_fait = False

        self._mesures_recues = False

        self.KP_PARK = 0.020
        self.KD_PARK = 0.000
        self.V_PARK = 0.07
        self.TOL_PX = 6
        self.AREA_MIN = 120.0
        self.AREA_STOP = 900.0

        self.W_TURN = -1.2
        self.T_TURN_180 = 2.6

    def update_data(self, msg):
        self._mesures_recues = True
        self.statut = int(msg.z)
        self.erreur_actuelle = float(msg.x)
        self.parking_area = float(msg.y)

    def publish(self):
        self.pub_vel.publish(self.velocity)

    def drive(self, lin, ang):
        self.velocity.linear.x = float(lin)
        self.velocity.angular.z = max(-1.5, min(1.5, float(ang)))

    def arret(self):
        self.drive(0.0, 0.0)

    def step_for(self, duration, lin, ang):
        start = time.time()
        while not rospy.is_shutdown() and (time.time() - start) < duration:
            self.drive(lin, ang)
            self.publish()
            self.rate.sleep()

    def wait_stop(self, duration):
        start = time.time()
        while not rospy.is_shutdown() and (time.time() - start) < duration:
            self.arret()
            self.publish()
            self.rate.sleep()

    def cooldown_pieton(self):
        if self.pieton_gere and time.time() - self.timer_pieton > self.COOLDOWN_PIETON:
            self.pieton_gere = False

    def choix_double_fleche(self):
        if self.statut == 3 and not self.choix_fait:
            self.memoire_virage_droite = (random.choice([1, 2]) == 2)
            self.choix_fait = True

    def conduire_route(self):
        P = self.erreur_actuelle
        D = P - self.erreur_precedente
        rotation = (self.Kp * P) + (self.Kd * D)

        vitesse = self.V_MAX - (abs(rotation) * self.COEFF_FREINAGE)
        if vitesse < self.V_VIRAGE:
            vitesse = self.V_VIRAGE
        if vitesse > self.V_MAX:
            vitesse = self.V_MAX

        self.drive(vitesse, -rotation)
        self.erreur_precedente = P

    def virage_90_droite(self):
        self.step_for(0.5, 0.15, 0.0)
        self.step_for(1.3, 0.0, -1.2)

    def sens_inv(self):
        self.step_for(0.5, 0.15, 0.0)
        self.step_for(2.6, 0.0, -1.2)
        self.wait_stop(1.0)

    def tourner_180(self):
        self.step_for(0.5, 0.15, 0.0)
        self.step_for(self.T_TURN_180, 0.0, self.W_TURN)
        self.wait_stop(0.3)

    def routine_pieton(self):
        duree = self.TEMPS_APPROCHE_NORMAL if self.timer_pieton == 0 or (time.time() - self.timer_pieton) > 10.0 else self.TEMPS_APPROCHE_COURT

        self.step_for(duree, self.V_VIRAGE, 0.0)
        self.wait_stop(3.0)
        self.step_for(2.0, 0.15, 0.0)

        if self.memoire_virage_droite:
            self.virage_90_droite()
            self.memoire_virage_droite = False
        self.choix_fait = False

        self.pieton_gere = True
        self.timer_pieton = time.time()

    def parking_avant_visuel(self):
        start = time.time()
        while not rospy.is_shutdown() and (time.time() - start) < 8.0:
            if self.statut not in (9, 10):
                self.arret()
                self.publish()
                self.rate.sleep()
                continue

            if self.parking_area < self.AREA_MIN:
                self.arret()
                self.publish()
                self.rate.sleep()
                continue

            P = self.erreur_actuelle
            D = P - self.erreur_precedente
            w = (self.KP_PARK * P) + (self.KD_PARK * D)

            v = self.V_PARK
            if abs(P) > self.TOL_PX:
                v = 0.05

            self.drive(v, -w)
            self.publish()
            self.rate.sleep()

            self.erreur_precedente = P

            if self.parking_area >= self.AREA_STOP and abs(P) <= self.TOL_PX:
                break

        self.wait_stop(3.0)
        self.tourner_180()
        self.erreur_precedente = 0.0

    def run(self):
        while not rospy.is_shutdown():
            if not self._mesures_recues:
                self.arret()
                self.publish()
                self.rate.sleep()
                continue

            self.cooldown_pieton()
            self.choix_double_fleche()

            if self.statut == 4:
                self.arret()
                self.publish()
                self.rate.sleep()
                continue

            if self.statut == 2 and not self.pieton_gere:
                self.routine_pieton()
                self.rate.sleep()
                continue

            if self.statut in (7, 8):
                self.sens_inv()
                self.rate.sleep()
                continue

            if self.statut in (9, 10):
                self.parking_avant_visuel()
                self.rate.sleep()
                continue

            if self.statut in (1, 3, 5, -1):
                self.conduire_route()
                self.publish()
                self.rate.sleep()
                continue

            if self.statut == 6:
                self.virage_90_droite()
                self.rate.sleep()
                continue

            self.arret()
            self.publish()
            self.rate.sleep()


if __name__ == '__main__':
    try:
        controle_navigation().run()
    except rospy.ROSInterruptException:
        pass



   visu = img.copy()
            visu[mask_route > 0] = [0, 255, 0]   
            visu[mask_pieton > 0] = [0, 0, 255]   
            visu[mask_jaune > 0] = [0, 255, 255]  
            visu[mask_robot > 0] = [255, 0, 0]    
            visu[mask_double > 0] = [255, 0, 255] 
            visu[mask_droite > 0] = [255, 0, 255] 
            visu[mask_parking > 0] = [0, 165, 255]    
            visu[mask_inverse_double > 0] = [255, 255, 0] 
            visu[mask_inverse_droite > 0] = [255, 255, 0] 
            cv2.line(visu, (0, self.scan_line), (128, self.scan_line), (255, 255, 0), 1)
            cv2.imshow("Vision Robot", visu)
            cv2.waitKey(1)