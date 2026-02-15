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

        path_model = "/home/ubuntu/catkin_ws/src/suiveur_ball/best2.onnx"
        
        try:
            self.model = YOLO(path_model, task='segment')
            dummy = np.zeros((128, 128, 3), dtype=np.uint8)
            self.model.predict(dummy, imgsz=128, verbose=False, device='cpu')
            print("--- VISION : ROUTE + PIETON (Sans fleche) ---")
        except Exception as e:
            rospy.logerr(f"Erreur : {e}")
            exit(1)
        
            # --- CLASSES ---
        self.CLASS_DOUBLE = 0  
        self.CLASS_DROITE = 1
        self.CLASS_JAUNE = 2  
        self.CLASS_PIETON = 3  
        self.CLASS_ROBOT = 4  
        self.CLASS_ROUTE = 5
        
        
        self.imsize = 128
        self.scan_line = 80
        
        self.sub = rospy.Subscriber('/raspicam_node/image/compressed', CompressedImage, self.callback, queue_size=1)
        self.pub = rospy.Publisher('/road_error', Point, queue_size=1)

    def callback(self, msg):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None: return

            img = cv2.resize(img, (self.imsize, self.imsize))
            
        
            results = self.model.predict(img, imgsz=self.imsize, conf=0.10, verbose=False, device='cpu')
            
            mask_route = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            mask_pieton = np.zeros((self.imsize, self.imsize), dtype=np.uint8)
            
            route_trouvee = False
            pieton_trouve = False

            if results[0].masks is not None:
                for i, box in enumerate(results[0].boxes):
                    cls = int(box.cls.cpu())
                    pts = results[0].masks[i].xy[0].astype(int)
                    
                    if len(pts) > 0:
                        if cls == self.CLASS_ROUTE:
                            cv2.fillPoly(mask_route, [pts], 255)
                            route_trouvee = True
                        
                        elif cls == self.CLASS_PIETON:
                            cv2.fillPoly(mask_pieton, [pts], 255)
                            pieton_trouve = True

            


            visu = img.copy()
            visu[mask_route > 0] = [0, 255, 0]    # Route = VERT
            visu[mask_pieton > 0] = [0, 0, 255]   # Pieton = ROUGE
            
            cv2.line(visu, (0, self.scan_line), (128, self.scan_line), (255, 255, 0), 1)
            cv2.waitKey(1)



        
            msg_out = Point()
            stop_immediat = False

            # PIETON 
            if pieton_trouve:
                zone_pieton = mask_pieton[80:, :]
                if np.count_nonzero(zone_pieton) > 300:
                    stop_immediat = True

            if stop_immediat:
                msg_out.z = 2
            
            # ROUTE 
            elif route_trouvee:
                bande = mask_route[self.scan_line : self.scan_line + 15, :]
                pixels_y, pixels_x = np.where(bande > 0)
                if len(pixels_x) > 10:
                    msg_out.x = int(np.mean(pixels_x)) - (self.imsize // 2)
                    msg_out.z = 1
                else:
                    msg_out.z = -1
            else:
                msg_out.z = -1

            self.pub.publish(msg_out)

        except Exception as e:
            pass
            
            

if __name__ == '__main__':
    try:
        DetecteurRoute()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass