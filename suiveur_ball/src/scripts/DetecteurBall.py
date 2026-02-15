#!/usr/bin/env python3

# Python packages
import cv2
import numpy as np

# ROS packages (python)
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage

from ultralytics import YOLO

# Messages
from sensor_msgs.msg import Image
from suiveur_ball.msg import ia_info

class DetecteurBall:
    def __init__(self):
        self.bridge = CvBridge()
        self.model = YOLO("Copie de best.onnx", task='detect')
        #self.model.export(format='onnx', imgsz=[128,128], task='detect', device='cpu')
        self.subscriber = rospy.Subscriber('/raspicam_node/image/compressed', CompressedImage, self.camera_callback)
        self.publisher = rospy.Publisher('/ai_object', ia_info, queue_size=1)

                    
    def camera_callback(self, msg):
            rospy.loginfo('callback cam : image recu')
            image = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.localiserLaBallParYolo8(msg, True)

    def localiserLaBallParYolo8(self, img, display=True):
        self.image = self.bridge.compressed_imgmsg_to_cv2(img, desired_encoding='bgr8')
        img_resized = cv2.resize(self.image, (128,128))
        results = self.model.predict(img_resized,imgsz=[128,128],conf=0.7)  # predict on an image
        ## votre code de detection
        res_plotted = results[ 0 ].plot() # get results
        height, width = res_plotted.shape[:2]
        horizon = height/2
        cv2.line(res_plotted, (0,96), (128,96), (0,0,255), 1)
        box = results[0].boxes.cpu() #get bounding boxes
        box_sz = box.xyxy.numpy() # coordinates
        if box_sz.size !=0 : # if at least one object is detected
                    x=int((box_sz[0][0]+box_sz[0][2])/2)
                    y=int((box_sz[0][1]+box_sz[0][3])/2)
                    
                    data = ia_info()
                    data.id=1
                    data.obj_x=x
                    data.obj_y=y
                    self.publisher.publish(data)

        if display: 
            cv2.imshow('YOLO V8 Detection', res_plotted)
        
            cv2.waitKey(1)


if __name__ == '__main__':
    rospy.init_node('detecteur_ball_node')
    detecteur = DetecteurBall()
    msg_found=False
    while not rospy.is_shutdown():
      if msg_found==True:
        detecteur.localiserLaBallParYolo8(detecteur, msg, True)
      rospy.spin()
