#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
import onnxruntime as ort
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from suiveur_ball.msg import Perception  # import the custom message (after building the package)

class SegmentationDetector:
    def __init__(self):
        rospy.init_node('detecteur_segmentation')
        # Parameters (with default values if not set via launch parameters)
        self.model_path = rospy.get_param('~model_path', "/home/ubuntu/catkin_ws/src/suiveur_ball/src/scripts/best2.onnx")
        self.input_size = rospy.get_param('~image_size', 128)
        self.debug = rospy.get_param('~debug', False)
        # Load the ONNX model using ONNX Runtime (CPU execution)
        self.session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        # Determine ONNX input name (assume single input named 'images')
        self.input_name = self.session.get_inputs()[0].name

        # CvBridge for image conversions
        self.bridge = CvBridge()
        # Publisher for perception output and optional debug images
        self.pub_perception = rospy.Publisher('/perception', Perception, queue_size=1)
        if self.debug:
            self.pub_debug_result = rospy.Publisher('/debug/result', Image, queue_size=1)
            self.pub_debug_ctrl   = rospy.Publisher('/debug/ctrl',   Image, queue_size=1)
        # Subscribe to camera images
        rospy.Subscriber('/camera/image_raw', Image, self.image_callback, queue_size=1, buff_size=2**22)
        rospy.loginfo("SegmentationDetector initialized, model: %s" % self.model_path)

    def image_callback(self, msg):
        # Convert ROS Image to OpenCV format
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            rospy.logerr("CV bridge error: %s" % e)
            return
        original_shape = cv_image.shape  # for debug resizing back if needed

        # Resize image to 128x128 for model input (INTER_AREA for downsampling)
        img_resized = cv2.resize(cv_image, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        # Prepare input tensor (1x3x128x128, float32 normalized 0-1)
        img_input = img_resized.astype(np.float32) / 255.0
        img_input = np.transpose(img_input, (2, 0, 1))  # HWC to CHW
        img_input = np.expand_dims(img_input, axis=0)   # add batch dimension
        # Run inference
        outputs = self.session.run(None, {self.input_name: img_input})
        # Assume model output is a segmentation map of shape (1, num_classes, H, W)
        seg_map = outputs[0]  # e.g., shape (1,3,128,128) for 3 classes (route, crosswalk, arrow)
        seg_map = np.squeeze(seg_map)                   # shape (num_classes, H, W)
        # If the model outputs logits/probabilities, determine class labels per pixel
        # Here, we use argmax to get the index of the highest scoring class at each pixel
        label_map = np.argmax(seg_map, axis=0).astype(np.uint8)  # shape (H, W) with values 0..Nclasses-1

        # Define class indices (assuming 0=route, 1=passage_pieton, 2=fleche_double)
        ROUTE_IDX = 0
        PASSAGE_IDX = 1
        FLECHE_IDX = 2

        # Create binary masks for each class
        mask_route  = (label_map == ROUTE_IDX)
        mask_passage = (label_map == PASSAGE_IDX)
        mask_fleche  = (label_map == FLECHE_IDX)

        # Compute relative areas (fraction of total pixels)
        total_pixels = float(self.input_size * self.input_size)  # should be 16384 for 128x128
        area_route  = np.sum(mask_route) / total_pixels
        area_passage = np.sum(mask_passage) / total_pixels
        area_fleche  = np.sum(mask_fleche) / total_pixels

        # Determine presence flags (True if any pixels of that class detected)
        has_route  = bool(np.sum(mask_route) > 0)
        has_passage = bool(np.sum(mask_passage) > 0)
        has_fleche  = bool(np.sum(mask_fleche) > 0)

        # Compute control point on the horizon line (y = 70 in the 128x128 image)
        horizon_y = min(self.input_size - 1, 70)
        horizon_line = mask_route[horizon_y, :]  # boolean array of length width
        ctrl_x = None
        if np.any(horizon_line):
            # Compute centroid (mean) of the true pixels on the horizon line
            x_indices = np.nonzero(horizon_line)[0]  # indices where road is present on that line
            ctrl_x = np.mean(x_indices)
        else:
            # If no road on the horizon line (no intersection), fallback to center
            ctrl_x = self.input_size / 2.0  # e.g., 64.0 for 128 width
        # Normalize error e to [-1, 1] relative to image center
        center_x = (self.input_size - 1) / 2.0  # e.g., 63.5 for 128 width, close to 64
        e = (ctrl_x - center_x) / center_x  # will be -1 if far left, +1 if far right, 0 at center

        # Prepare and publish Perception message
        percept_msg = Perception()
        percept_msg.header.stamp = rospy.Time.now()
        percept_msg.header.frame_id = "camera"  # frame of reference (camera)
        percept_msg.e = float(e)
        percept_msg.has_route = has_route
        percept_msg.has_passage_pieton = has_passage
        percept_msg.has_fleche_double = has_fleche
        percept_msg.area_route = float(area_route)
        percept_msg.area_passage_pieton = float(area_passage)
        percept_msg.area_fleche_double = float(area_fleche)
        self.pub_perception.publish(percept_msg)

        # Optional debug image publishing
        if self.debug:
            # Create an overlay result image (color-code the segmentation on top of the image)
            overlay = img_resized.copy()
            # Color masks: route=green, passage_pieton=blue, fleche=red
            overlay[mask_route]   = (0, 255, 0)   # green road
            overlay[mask_passage] = (255, 0, 0)   # blue crosswalk
            overlay[mask_fleche]  = (0, 0, 255)   # red arrow
            # Blend overlay with original (make segmented parts semi-transparent)
            debug_result = cv2.addWeighted(img_resized, 0.5, overlay, 0.5, 0)
            # Draw horizon line and control point on a copy for ctrl image
            debug_ctrl = cv2.cvtColor(img_resized.copy(), cv2.COLOR_BGR2RGB)  # use RGB for clarity
            cv2.line(debug_ctrl, (0, horizon_y), (self.input_size, horizon_y), (255, 255, 0), 1)  # horizon in cyan
            cv2.circle(debug_ctrl, (int(ctrl_x), horizon_y), 3, (255, 0, 255), -1)  # magenta control point
            # Convert debug images back to ROS Image messages and publish
            try:
                debug_result_msg = self.bridge.cv2_to_imgmsg(debug_result, encoding="bgr8")
                debug_ctrl_msg   = self.bridge.cv2_to_imgmsg(debug_ctrl, encoding="rgb8")
            except Exception as e:
                rospy.logerr("CV bridge error (debug image): %s" % e)
            else:
                self.pub_debug_result.publish(debug_result_msg)
                self.pub_debug_ctrl.publish(debug_ctrl_msg)

def main():
    node = SegmentationDetector()
    rospy.spin()

if __name__ == '__main__':
    main()
