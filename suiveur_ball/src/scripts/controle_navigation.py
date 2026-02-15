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
        self.sub_info = rospy.Subscriber('/road_error', Point, self.mise_a_jour_donnees)

        self.velocity = Twist()
        self.rate = rospy.Rate(20)

        self.erreur_actuelle = 0.0
        self.erreur_precedente = 0.0
        self.statut = -1
        self.surface_parking = 0.0

        self.pieton_gere = False
        self.timer_pieton = 0.0

        self.memoire_virage_droite = False
        self.choix_fait = False

        self._mesures_recues = False

        self.KP_PARK = 0.025
        self.KD_PARK = 0.000
        self.V_PARK = 0.07
        self.TOL_PX = 6
        self.AREA_MIN = 120.0
        self.AREA_STOP = 900.0

        self.VITESSE_ROTATION = -1.2
        self.TEMPS_DEMI_TOUR = 2.5

        self.compteur_perdu = 0
        self.SEUIL_PERDU = 8

        self.compteur_rien = 0
        self.SEUIL_RIEN = 6

        self.t_fin_pieton = 0.0
        self.GRACE_APRES_PIETON = 1.0

    def mise_a_jour_donnees(self, msg):
        self._mesures_recues = True
        self.statut = int(msg.z)
        self.erreur_actuelle = float(msg.x)
        self.surface_parking = float(msg.y)

    def envoyer_commande(self):
        self.pub_vel.publish(self.velocity)

    def definir_vitesse(self, lineaire, angulaire):
        self.velocity.linear.x = float(lineaire)
        self.velocity.angular.z = max(-1.5, min(1.5, float(angulaire)))

    def arreter_robot(self):
        self.definir_vitesse(0.0, 0.0)

    def avancer_pendant(self, duree, lineaire, angulaire):
        debut = time.time()
        while not rospy.is_shutdown() and time.time() - debut < duree:
            self.definir_vitesse(lineaire, angulaire)
            self.envoyer_commande()
            self.rate.sleep()

    def attendre_arret(self, duree):
        debut = time.time()
        while not rospy.is_shutdown() and time.time() - debut < duree:
            self.arreter_robot()
            self.envoyer_commande()
            self.rate.sleep()

    def mettre_a_jour_delai_pieton(self):
        if self.pieton_gere and time.time() - self.timer_pieton > self.COOLDOWN_PIETON:
            self.pieton_gere = False

    def gerer_choix_intersection(self):
        if self.statut == 3 and not self.choix_fait:
            self.memoire_virage_droite = (random.choice([1, 2]) == 2)
            self.choix_fait = True

    def suivre_route(self):
        P = self.erreur_actuelle
        D = P - self.erreur_precedente
        rotation = (self.Kp * P) + (self.Kd * D)

        vitesse = self.V_MAX - abs(rotation) * self.COEFF_FREINAGE
        vitesse = min(self.V_MAX, max(self.V_VIRAGE, vitesse))

        self.definir_vitesse(vitesse, -rotation)
        self.erreur_precedente = P

    def tourner_droite_90(self):
        self.avancer_pendant(0.5, 0.15, 0.0)
        self.avancer_pendant(1.3, 0.0, -1.2)

    def faire_demi_tour(self):
        self.avancer_pendant(0.5, 0.15, 0.0)
        self.avancer_pendant(self.TEMPS_DEMI_TOUR, 0.0, self.VITESSE_ROTATION)
        self.attendre_arret(0.3)

    def gerer_passage_pieton(self):
        duree = self.TEMPS_APPROCHE_NORMAL if self.timer_pieton == 0 or time.time() - self.timer_pieton > 10 else self.TEMPS_APPROCHE_COURT

        self.avancer_pendant(duree, self.V_VIRAGE, 0.0)
        self.attendre_arret(3.0)
        self.avancer_pendant(2.0, 0.15, 0.0)

        if self.memoire_virage_droite:
            self.tourner_droite_90()
            self.memoire_virage_droite = False

        self.choix_fait = False
        self.pieton_gere = True
        self.timer_pieton = time.time()
        self.t_fin_pieton = time.time()
        self.compteur_perdu = 0
        self.compteur_rien = 0

    def approcher_parking_visuel(self):
        debut = time.time()
        while not rospy.is_shutdown() and time.time() - debut < 8:
            if self.surface_parking < self.AREA_MIN:
                self.arreter_robot()
                self.envoyer_commande()
                self.rate.sleep()
                continue

            P = self.erreur_actuelle
            D = P - self.erreur_precedente
            rotation = (self.KP_PARK * P) + (self.KD_PARK * D)

            vitesse = self.V_PARK if abs(P) <= self.TOL_PX else 0.05

            self.definir_vitesse(vitesse, -rotation)
            self.envoyer_commande()
            self.rate.sleep()
            self.erreur_precedente = P

            if self.surface_parking >= self.AREA_STOP and abs(P) <= self.TOL_PX:
                break

        self.attendre_arret(3.0)
        self.faire_demi_tour()
        self.erreur_precedente = 0.0
        self.compteur_perdu = 0
        self.compteur_rien = 0

    def run(self):
        while not rospy.is_shutdown():
            if not self._mesures_recues:
                self.arreter_robot()
                self.envoyer_commande()
                self.rate.sleep()
                continue

            self.mettre_a_jour_delai_pieton()
            self.gerer_choix_intersection()

            if self.statut == 4:
                self.compteur_rien = 0
                self.compteur_perdu = 0
                self.arreter_robot()
                self.envoyer_commande()
                self.rate.sleep()
                continue

            if self.statut == 2 and not self.pieton_gere:
                self.gerer_passage_pieton()
                self.rate.sleep()
                continue

            if self.statut in (9, 10):
                self.approcher_parking_visuel()
                self.rate.sleep()
                continue

            if self.statut in (1, 3, 5):
                self.compteur_rien = 0
                self.compteur_perdu = 0
                self.suivre_route()
                self.envoyer_commande()
                self.rate.sleep()
                continue

            if self.statut == -1:
                self.compteur_rien += 1
                if self.compteur_rien >= self.SEUIL_RIEN:
                    self.compteur_rien = 0
                    self.tourner_droite_90()
                    self.rate.sleep()
                    continue
                self.definir_vitesse(0.06, 0.0)
                self.envoyer_commande()
                self.rate.sleep()
                continue

            if self.statut == 6:
                self.compteur_perdu += 1
                if (time.time() - self.t_fin_pieton) <= self.GRACE_APRES_PIETON:
                    self.arreter_robot()
                    self.envoyer_commande()
                    self.rate.sleep()
                    continue

                if self.compteur_perdu >= self.SEUIL_PERDU:
                    self.compteur_perdu = 0
                    self.tourner_droite_90()
                else:
                    self.arreter_robot()
                    self.envoyer_commande()
                    self.rate.sleep()
                continue

            self.arreter_robot()
            self.envoyer_commande()
            self.rate.sleep()


if __name__ == '__main__':
    try:
        controle_navigation().run()
    except rospy.ROSInterruptException:
        pass
