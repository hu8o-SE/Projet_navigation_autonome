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
        self.CLASS_DROITE = 3
        self.CLASS_PARKING = 5
        self.CLASS_PIETON = 6
        self.CLASS_ROBOT = 7
        self.CLASS_ROUTE = 8

        self.imsize = 128
        self.scan_line = 60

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

            route_trouvee = False
            pieton_trouve = False
            robot_trouve = False
            double_fleche = False
            droite_fleche = False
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

            elif parking:
                M = cv2.moments(mask_parking)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    msg_out.x = cx - (self.imsize // 2)
                    msg_out.y = float(M["m00"])
                    msg_out.z = 10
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
