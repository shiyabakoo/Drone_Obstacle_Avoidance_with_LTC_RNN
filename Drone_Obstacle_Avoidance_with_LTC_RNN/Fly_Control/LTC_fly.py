# FPV with depth algorithm 
# camera movements can be described by a rotational matrix R and a translational matrix T.
# only the optical flow caused by translational movement contributes to the depth estimation,
# but the rotational movement does not.
# This is because the optical flow induced by pure rotation is independent of the distance of objects.
# The motion signals contain rotation and translation components.
# rotation is used to perform de-rotation for the observed optical flow
# translation is used to generate the predicted optical flow.
# The Flowdep algorithm works with the pure translational movement of the camera. 
# 0925
import torch
import torch.nn as nn
import logging
import struct
import csv
import sys
import threading
import cv2
import numpy as np
import pandas as pd
import os
import time
from threading import Timer
from numpy import linalg as LA
from scipy.spatial.transform import Rotation as R
from timeit import default_timer as timer
import numpy as np
from PIL import Image
import cflib.crtp
from cflib.cpx import CPXFunction
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.utils import uri_helper
from numba import jit
try:
    from sip import setapi
    setapi('QVariant', 2)
    setapi('QString', 2)
except ImportError:
    pass

from PyQt6 import QtCore, QtWidgets, QtGui

logging.basicConfig(level=logging.INFO)

URI = uri_helper.uri_from_env(default='tcp://192.168.4.1:5000')
if len(sys.argv) > 1:
    URI = sys.argv[1]

# Define global parameters
latest_data = None
CAM_HEIGHT = 244
CAM_WIDTH = 324
SPEED_FACTOR = 0.1 # Set the speed factor for moving and rotating 0.17

# Define video download fps = 7
# If need to increase frame rate, down size image
fps = 7
# save combine image
# writer_flow = cv2.VideoWriter(
#     "output_flow.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (CAM_WIDTH * 3 + 100, CAM_HEIGHT * 2 + 48))

# save raw image
writer_flow = cv2.VideoWriter(
    "output_flow.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (CAM_WIDTH, CAM_HEIGHT))
# Generate wall
def generate_wall(w, h, grid, K):
    K_inv = LA.inv(K)                       # inverse K 
    wall = np.zeros((1, 5))                 
    for u in range(grid//2, w, grid):
        for v in range(grid//2, h, grid):
            point_frame = np.array([u, v, 1], dtype=np.float32).reshape(3, 1)
            point_wall = K_inv @ point_frame #g 使用逆相機内參將圖像座標轉為相機座標
            point_wall = point_wall / point_wall[2] * 2 #透過將相機的z分量正規化為1
            point_frame = point_frame[:2]
            pair = np.concatenate((point_frame, point_wall), axis=None)
            wall = np.concatenate((wall, [pair]), axis=0)        
    wall = wall[1:]
    return wall # [u, v, x, y, z];  u、v 為圖像座標, x、y、z為相機座標。

# Calculate depth & No Rotation Optical flow   
@jit(cache=True)
def depth_perception(wall, K, Rt_rotate, Rt_translate, flow, diff, grid):
    hg = grid // 2   # Define grid size
    shape = flow.shape # noRotateFlow is of 2 channel(x, y)  
    noRotateFlow = np.zeros(shape, dtype=np.float32) # noRotateFlow is of 2 channel(x, y) 
    depth_cal = np.zeros(shape[:-1])    # depth is of single channel 
    depth_cal += 2 # initial depth  (all element is 2)
    # for all wall point
    for point in wall:       
        # extract frame x, y point 
        x, y = int(point[0]), int(point[1])

        # Template wall ideal rotation flow
        # wall -> frame coordinate system 
        #
        #                      [u + δur ]                [X]
        # rotation flow =  λ * [v + δvr ] = K * [Rr|0] * [Y]
        #                      [   1    ]                [Z]
        #                                                [1]
        [ur, vr, wr] = K @ Rt_rotate @ np.array([point[2], point[3], point[4]])
        ur, vr, wr = (ur / wr), (vr / wr), 1
        #print(vr)
        #print(vr) # pitch up +/ down -
        #
        # 1. Check ur、vr orientation
        #
        # Template wall ideal translation flow
        # wall -> frame coordinate system 
        [ut, vt, wt] = K @ Rt_translate @ np.array([point[2], point[3], point[4], 1])
        ut, vt, wt = (ut / wt), (vt / wt), 1
        #zxx = ur- x
        #zxy = vr- y
        #print("ur- x = ", zxx)
        # Produce predicted optical flow
        idealVector = np.array([ut - x, vt - y]).astype(np.float32)
        # print("idealVector", idealVector)
        # Calculate idealVector magnitude
        mag = np.sqrt(idealVector[0]**2 + idealVector[1]**2)
        # 40x40 pixels  in the one grid, we have 48 grids.
        for i in range(y - hg, y + hg):  
            for j in range(x - hg, x + hg):
                if (diff[i, j] >= 0 and mag > 0.000):   
                    # no-rotation flow is selected from original(diff[i, j] >= 1 & mag > 0.000001)
                    # rule of thumb

                    # Rotation compensation
                    # Optical flow De-Rotation = Optical flow - Rotation flow
                    noRotateFlow[i, j, 0] = flow[i, j, 0] - (ur - x)
                    noRotateFlow[i, j, 1] = flow[i, j, 1] - (vr - y)
                    # 2. Check noRotateflow equal to 0
                    # Calculate no-RotateFlow vector length 
                    nRFlow = np.sqrt(noRotateFlow[i, j, 0]**2 + noRotateFlow[i, j, 1]**2)
                    # Depth is from nRFlow
                    if (nRFlow > 0): 
                        depth_cal[i, j] = mag / nRFlow * 2 # compare idealvector magnitude and nRFlow       
                        # depth = measured optical flow and predicted optical flow(virtual wall) ratio        
    return depth_cal, noRotateFlow

# Define colorbar for depth.
def add_colorbar(depth_image, max_depth, num_labels=10):
    # colorbar
    colorbar_height = depth_image.shape[0]
    colorbar_width = 50  # colorbar width
    # color 
    gradient = np.linspace(0, 1, colorbar_height) * 255
    gradient = gradient.astype(np.uint8)
    gradient = np.tile(gradient, (colorbar_width, 1)).T
    
    gradient = np.flipud(gradient)
    # color mapping
    colorbar = cv2.applyColorMap(gradient, cv2.COLORMAP_VIRIDIS)

    # add distance 
    label_positions = np.linspace(0, colorbar_height, num_labels, endpoint=False).astype(int)
    label_values = np.linspace(0, max_depth, num_labels, endpoint=False)

    for pos, value in zip(label_positions, label_values):
        label = f"{value:.1f}m"
        cv2.putText(colorbar, label, (5, pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    # combine depth and colorbar  
    combined_colorbar_image = np.hstack((depth_image, colorbar))

    return combined_colorbar_image
 
def calculate_percentile_mean(block, lower_percentile=15, upper_percentile=92):  #15-90 成功 
    """
    計算指定區塊內 15%-95% 值的平均。
    """
    # 將區塊展平成一維陣列並排序
    sorted_values = np.sort(block.flatten())
    n = len(sorted_values)

    # 計算下界與上界索引
    lower_index = int(n * (lower_percentile / 100))
    upper_index = int(n * (upper_percentile / 100))

    # 篩選出介於 10%-90% 的數據
    filtered_values = sorted_values[lower_index:upper_index]

    # 計算篩選後的平均值
    return np.mean(filtered_values)

#=======================================#
#                RNN PART               #
#=======================================#
# class SimpleObstacleAvoidanceRNN(nn.Module):
#     def __init__(self, input_size=1, hidden_size=8, output_size=1):
#         super(SimpleObstacleAvoidanceRNN, self).__init__()
#         self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)
#         self.fc = nn.Linear(hidden_size, output_size)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x, hidden=None):
#         out, hidden = self.rnn(x, hidden)
#         out = self.fc(out)
#         out = self.sigmoid(out)
#         return out, hidden
    
# class DroneAIBrain:
#     def __init__(self, model_path):
#         self.device = torch.device('cpu') # FPV 控制端通常用 CPU 即可
#         print(f"[AI] Loading Model from {model_path}...")
#         try:
#             self.model = SimpleObstacleAvoidanceRNN(input_size=1, hidden_size=8)
#             self.model.load_state_dict(torch.load(model_path, map_location=self.device))
#             self.model.eval()
#             self.hidden = None
#             print("[AI] Model Loaded Successfully!")
#             self.model_loaded = True
#         except Exception as e:
#             print(f"[AI] Error loading model: {e}")
#             self.model_loaded = False

#     def decide_action(self, depth_val):
#         if not self.model_loaded:
#             return "FORWARD", 1.0 # 如果模型沒載入，預設前進

#         # 這裡假設您訓練時有將 0~4m 正規化到 0~1
#         # 如果訓練時沒有除以 4，請拿掉 "/ 4.0"
#         norm_depth = depth_val / 4.0 
        
#         inp = torch.tensor([[[norm_depth]]], dtype=torch.float32).to(self.device)
        
#         with torch.no_grad():
#             output, self.hidden = self.model(inp, self.hidden)
        
#         prob = output.item()
        
#         # 設定閾值 (例如 > 0.6 認為是安全/前進)
#         if prob > 0.6: 
#             return "FORWARD", prob
#         else:
#             return "STOP", prob

#     def reset_memory(self):
#         self.hidden = None

class LTCNeuron:
    def __init__(self, w, b, tau, beta):
        # dt= 0.1
        self.w = w # w = -10
        self.b = b # b = -w * d_c, d_c = 0.5
        self.tau = tau # tau = 1.0
        self.beta = beta # beta = 3.0
        self.y = 0.0


    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward(self, x_input, dt):
        # 1. Sigmoid 感知
        sigma_val = self.sigmoid(self.w * x_input + self.b)
        
        # 2. LTC 動態 (輸入 + 變動時間常數)
        dy_dt = -(self.y / self.tau) * (1 + self.beta * sigma_val) + (self.beta * sigma_val)
        
        # 3. 更新狀態
        self.y = self.y + dy_dt * dt
        
        return self.y
#=======================================#
#=======================================#
class ImageDownloader(threading.Thread):
    def __init__(self, cpx, cb):
        threading.Thread.__init__(self)
        self.daemon = True # Automatically ends when the main thread ends
        self._cpx = cpx
        self._cb = cb
        self._running = True
        self._dis = cv2.DISOpticalFlow.create(2)
        self._dis.setFinestScale(0)
        self.tx  = 0        # current x       position (unit: m/s)
        self.ty  = 0        # current y       position (unit: m/s)
        self.tz  = 0        # current z       position (unit: m/s)
        self.rx  = 0        # current yaw     attitude angle (unit: radians)
        self.ry  = 0        # current pitch   attitude angle (unit: radians)
        self.rz  = 0        # current roll    attitude angle (unit: radians)
        self.prev_tx = 0    # previous x      position (unit: m/s)
        self.prev_ty = 0    # previous y      position (unit: m/s)
        self.prev_tz = 0    # previous z      position (unit: m/s)
        self.prev_rx = 0    # previous yaw    attitude angle (unit: radians)
        self.prev_ry = 0    # previous pitch  attitude angle (unit: radians)
        self.prev_rz = 0    # previous roll   attitude angle (unit: radians)
        self.tx_  = 0       # current x       position (unit: m/s)
        self.ty_  = 0       # current y       position (unit: m/s)
        self.tz_  = 0       # current z       position (unit: m/s)  
        self.rx_  = 0       # current yaw     attitude angle (unit: degrees)
        self.ry_  = 0       # current pitch   attitude angle (unit: degrees)
        self.rz_  = 0       # current roll    attitude angle (unit: degrees)
        #----------------------------------------------------------------------
        self.tx_1  = 0       # current x       position (unit: m/s)
        self.ty_1  = 0       # current y       position (unit: m/s)
        self.tz_1  = 0       # current z       position (unit: m/s)  
        self.rx_1  = 0       # current yaw     attitude angle (unit: degrees)
        self.ry_1  = 0       # current pitch   attitude angle (unit: degrees)
        self.rz_1  = 0       # current roll    attitude angle (unit: degrees)
        #----------------------------------------------------------------------
        self.frame_count = 0  # Initialize frame counter
        # Intrinsic Params for camera
        # fx = focal length in x directions
        # fy = focal length in y directions
        # Cx = camera principle point in x directions
        # Cy = camera principle point in y directions
        # distortion-free pinhole camera with camera intrinsics K 
        self.D = np.array([-0.07299273, 0.00472962, 0.00124, -0.00112805])
        self.K = np.array([[185.15806617,            0,  122],  
                           [           0, 183.79847988,  162],
                           [           0,            0,    1]])
        self.R_ItoC = np.array([[0.0,  1.0,  0.0],   # Crazyflie's y position mapping to opencv's x(
                                [0.0,  0.0,   1.0],   # Crazyflie's z position mapping to opencv's y
                                [-1.0,  0.0,  0.0]])  # Crazyflie's x position mapping to opencv's z  
        #  # Crazyflie's (-1) * yaw    mapping to opencv's pitch
        #  # Crazyflie's  pitch  mapping to opencv's yaw
        #  # Crazyflie's  roll   mapping to opencv's roll          

        self.grid        = 40         #40   #20(比較準)
        self.prev_gray   = None
        self.wall        = None   
        self.actual_left_half_avg_depth = 0
        self.actual_right_half_avg_depth = 0
        #----------------------------------------------------------------------
        #|                         讓兩張深度做平均                            |
        #----------------------------------------------------------------------
        self.actual_avg_depth = 0
        self.actual_avg_depth_one = 0
        self.actual_avg_depth_two = None
        self.actual_avg_depth2 = 0
        self.actual_avg_depth2_one = 0
        self.actual_avg_depth2_two = None
        self.actual_avg_depth3 = 0
        self.actual_avg_depth3_one = 0
        self.actual_avg_depth3_two = None
        self.previous_avg_depth = 0
        #----------------------------------------------------------------------
        self.actual_avg_depth_caution = 0
        self.actual_avg_depth_caution_one = 0
        self.actual_avg_depth_caution_two = None
        self.actual_avg_depth_left = 0
        self.actual_avg_depth_right = 0
        self.actual_avg_depth_TOP = 0
        self.actual_avg_depth_TOP_one = 0
        self.actual_avg_depth_TOP_two = None

    # ==========================================================
    # |                     Left/Right Depth                   |
    # ==========================================================
    def get_left_depth(self):
        return self.actual_left_half_avg_depth

    def get_right_depths(self):
        return self.actual_right_half_avg_depth   
    
    def get_depths(self):
        return self.actual_avg_depth   
    
    def get_depth2(self):
        return self.actual_avg_depth2
    
    def get_depth3(self):
        return self.actual_avg_depth3
    
    def get_bottom_depths(self):
        return self.actual_bottom_depth  

    # ==========================================================
    # |                     Image Loop                         |
    # ==========================================================
    def run(self):
        while self._running:
            p = self._cpx.receivePacket(CPXFunction.APP) # 從ai-deck拿資料
            #解封包
            [magic, width, height, depth, format, size] = struct.unpack('<BHHBBI', p.data[0:11])
            if magic == 0xBC:
                imgStream = bytearray() #建立buffer來存影像
                while len(imgStream) < size: # 存取照片
                    p = self._cpx.receivePacket(CPXFunction.APP)
                    imgStream.extend(p.data)
                bayer_img = np.frombuffer(imgStream, dtype=np.uint8).reshape((CAM_HEIGHT, CAM_WIDTH)) # 把1D array變成 2D array
                # ==========================================================
                # |                     Median filter (blur)               |
                # ==========================================================
                kernel_size = 21 
                blur_img = cv2.GaussianBlur(bayer_img, (kernel_size, kernel_size), 0)
                #color_img = cv2.cvtColor(blur_img, cv2.COLOR_BayerBG2BGR)
                color_img = cv2.cvtColor(bayer_img, cv2.COLOR_BayerBG2BGR)

                # ==========================================================
                # |            Convert BGR frame to Gray frame             |
                # ==========================================================
                curr_gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)    

                # ==========================================================
                # |      Remove radial and tangential lens distortion      |
                # ==========================================================
                # self.K means camera matrix, self.D means input vector of distortion coefficients.
                #curr_gray = cv2.undistort(curr_gray, self.K, self.D)

                # IMU & Position
                if latest_data is not None:
                    position_x = self.tx_1
                    position_y = self.ty_1  
                    position_z = self.tz_1 
                    yaw        = self.rx_1
                    pitch      = self.ry_1
                    roll       = self.rz_1
                    #實際影像比IMU慢一個frame所以要多存一組data
                    self.tx_1  = latest_data.get('stateEstimate.x', 0.0)       # current x       position (unit: m/s)
                    self.ty_1  = latest_data.get('stateEstimate.y', 0.0)       # current y       position (unit: m/s)
                    self.tz_1  = latest_data.get('stateEstimate.z', 0.0)       # current z       position (unit: m/s)  
                    self.rx_1  = latest_data.get('stabilizer.yaw', 0.0)          # current yaw     attitude angle (unit: degrees)
                    self.ry_1  = latest_data.get('stabilizer.pitch', 0.0)       # current pitch   attitude angle (unit: degrees)
                    self.rz_1  = latest_data.get('stabilizer.roll', 0.0)       # current roll    attitude angle (unit: degrees)
                    self.tx_  = position_x
                    self.ty_  = position_y
                    self.tz_  = position_z
                    self.rx_  = roll  
                    self.ry_  = -pitch   #new
                    self.rz_  = yaw
                    #self.rx_  = pitch 
                    #self.ry_  = -yaw   #old
                    #self.rz_  = roll
                    #self.rx_  = 0 
                    #self.ry_  = 0
                    #self.rz_  = 0
                    # yaw, pitch, roll
                    # ==========================================================
                    # |                    Fliter & Threshold                  |
                    # ==========================================================
                    # if -2 < roll < 2:
                    #    roll = 0
                    #    
                    # if -2 < pitch < 2:
                    #    pitch = 0
                    #    print("pitch = 0")
                    #self.tz_   = position_z #* (-1)  # Forward
                    # if -0.02 < position_x < 0.02:
                    #     self.tx_   = 0 #* (-1)
                    # else: 
                    #     self.tx_   = position_x
                    # #print("self.tx_ =", self.tx_)
                    # if -0.01 < position_y < 0.08:
                    #     self.ty_   = 0
                    # else : 
                    #     self.ty_   = position_y

                    # if 0.01 < position_z < 0.02:
                    #     self.tz_   = 0
                    # else : 
                    #     self.tz_   = position_z
                    # #X, Y, Z do not change anything
                    # if -10 < yaw < 10:
                    #      self.rx_ = -yaw / 4
                    # else:
                    #      self.rx_ = -yaw
                    #else:
                       #self.rx_ = yaw
                    #    print("roll = 0")
                    #self.rx_   = yaw #/ 2  #* (-1)
                    #self.ry_ = pitch #/ 2 #* (-1)
                    #self.rz_ = roll  #/ 2  #* (-1)
                    #self.rx_ = yaw 
                    #self.rx_   =  yaw
                    # if pitch > 2:
                    #     self.ry_ = 2
                    # elif pitch < -2:
                    #     self.ry_ = pitch / 1.5
                    # else:
                    #     self.ry_ = pitch

                    # if roll > 2:
                    #     self.rz_ = 2
                    # elif roll < -2:
                    #     self.rz_ = roll / 1.5
                    # else:
                    #     self.rz_ = roll
                    #self.rx_ = 0

                    #    self.rx_ = yaw / 2
                    #else:
                    #    self.rx_ = yaw - 1
                if self.prev_gray is None: # First frame    
                    self.prev_gray = curr_gray.copy()     
                    self.prev_tx, self.prev_ty, self.prev_tz = float(self.tx_), float(self.ty_), float(self.tz_)
                    self.prev_rx, self.prev_ry, self.prev_rz = np.radians(float(self.rx_)), np.radians(float(self.ry_)), np.radians(float(self.rz_))
                if self.wall is None:    
                    self.wall = generate_wall(curr_gray.shape[1], curr_gray.shape[0], self.grid, self.K)

                # Main processing 
                # ==========================================================
                # |             Optical Flow using HSV display             |
                # ==========================================================
                # Use DIS algo. to calculation optical flow
                flow = self._dis.calc(self.prev_gray, curr_gray, None, )

                # ==========================================================
                # |                    Frame difference                    |
                # ==========================================================
                diff = cv2.absdiff(self.prev_gray, curr_gray)  

                # ==========================================================
                # |                     Depth calculate                    |
                # ==========================================================  
                # extrinsic param camera
                # translate and rotate 
                # convert coordinate system
                # Rotation matrix
                # Create current rotation matrix
                # rotate sequence axis z -> y -> x
                # ==========================================================
                # |              Current attitude & position               |
                # ==========================================================
                # Current attitude
                self.rx, self.ry, self.rz =  np.radians(float(self.rx_)),  np.radians(float(self.ry_)),  np.radians(float(self.rz_))
                orientation = R.from_euler('ZYX', [self.rz, self.ry, self.rx])  # rx yaw, ry pitch , rz roll
                #quat = orientation.as_quat()       # x, y, z, w
                #quat = R.from_quat(quat)
                R_GtoIi = orientation.as_matrix().T       # .T for JPL->Hamilton
                R_GtoC  = self.R_ItoC @ R_GtoIi    # Global system coordinate -> Opencv Camera coordinate
                #R_GtoC = R_GtoIi
                # Current position
                self.tx, self.ty, self.tz = float(self.tx_), float(self.ty_), float(self.tz_)
                pinG      = np.array([self.tx, self.ty, self.tz])
                # ==========================================================
                # |              Previous attitude & position              |
                # ==========================================================
                # Previous attitude
                prev_orientation = R.from_euler('ZYX', [self.prev_rz, self.prev_ry, self.prev_rx]) # Create previous rotation matrix 
                #prev_quat = prev_orientation.as_quat()
                #prev_quat = R.from_quat(prev_quat)
                #prev_R_GtoIi = prev_quat.as_matrix().T 
                #prev_R_GtoC  = self.R_ItoC @ prev_R_GtoIi # Global system coordinate -> Opencv Camera coordinate
                prev_R_GtoIi = prev_orientation.as_matrix().T
                prev_R_GtoC  = self.R_ItoC @ prev_R_GtoIi # 矩陣乘法
                # Previous position
                prev_pinG = np.array([self.prev_tx, self.prev_ty, self.prev_tz])    
                # ==========================================================
                # |                  Rotation calculation                  |
                # ==========================================================
                Rt_rotate = R_GtoC @ LA.inv(prev_R_GtoC)  # Current frame rotate & Previous frame rotate   
                #print("Rt_rotate=", Rt_rotate)          
                # ==========================================================
                # |                Position difference                     |
                # ==========================================================
                dpinG = pinG - prev_pinG
                # ==========================================================
                # |                Translation calculation                 |
                # ==========================================================


                # @ symbol means matrix multiply
                translation = self.R_ItoC @ R_GtoIi @ dpinG  
                # axis = 1 means column
                # concatenate matrix
                # Concatenate matrix to 3 x 4 matrix
                # 3x3 identity matrix 
                # R = I, rotation free condition 
                RI = np.eye(3, 3)
                Rt_translate = np.concatenate((RI, translation.reshape(3,1)), axis=1)
                #                     
                #  RI = [1, 0, 0]   orientation = [/, /, /]
                #       [0, 1, 0]                 [/, /, /]
                #       [0, 0, 1]                 [/, /, /]3x3 
                #
                # Calculate depth & noRotateFlow
                #print("start depth calculation !!")

                # Only calculate depth every 2 frames
                #if self.frame_count % 2 == 0:
                    # Perform depth calculation and flow processing
                depth_cal, noRotateFlow = depth_perception(self.wall, self.K, Rt_rotate, Rt_translate, flow, diff, self.grid)
                depth_cal[diff == 0] = 4.  # If diff = 0, set depth elements = 2.
                
                #depth_cal, noRotateFlow = depth_perception(self.wall, self.K, Rt_rotate, Rt_translate, flow, diff, self.grid)
                #depth_cal[diff == 0] = 2. # If diff = 0, set depth elements = 2.

                #print("noRotateFlow", noRotateFlow)



                # ==========================================================
                # |             Optical Flow using HSV display             |
                # ==========================================================
                # Optical Flow vector magnitude & angle 
                h, w = curr_gray.shape
                hsv = np.zeros((h, w, 3), dtype = np.uint8)      
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                hsv = np.zeros_like(color_img)
                hsv[..., 0] = ang * ((180 / np.pi) / 2)
                hsv[..., 1] = 255
                hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) # Optical Flow image    

                # ==========================================================
                # |        No Rotate optical flow using HSV display        |
                # ==========================================================    
                mag, ang = cv2.cartToPolar(noRotateFlow[..., 0], noRotateFlow[..., 1])
                hsv[..., 0] = ang * ((180 / np.pi) / 2)
                hsv[..., 1] = 255
                hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                bgr_nr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) # No Rotate Optical Flow image          

                # ==========================================================
                # |                   Depth  distance                      |
                # ==========================================================        
                #if self.frame_count % 2 == 0:            
                dep_distance = 2                        # setting max depth distance
                depth_cal *= 255 / dep_distance         # depth mapping to range of (0 - 255) 
                depth_cal = 255 - depth_cal             # Invert depth value, For visualization
                depth_cal = depth_cal * (depth_cal > 0) # Change all negative values ​​to 0 and keep positive values
                depth_cal = depth_cal.astype(np.uint8) 
                #self.frame_count += 1  # Increment frame counter
                #self.actual_depth = (255 - depth_cal) * dep_distance / 255
                #print("depth = ", self.actual_depth, "m")
                color_depth = cv2.applyColorMap(depth_cal, cv2.COLORMAP_VIRIDIS) # Depth image
                # Add colorbar to depth frame
                depth_with_colorbar = add_colorbar(color_depth, dep_distance)

                # ==========================================================
                # |                   Decision  making                     |
                # ==========================================================    
                #Calculate image height and divided into five equal parts
                segment_height = h // 5
                segment_width  = w // 2
                # Calculate central image size
                start_row = segment_height * 2     
                end_row =   segment_height * 3   
                # Extract image  region
                #middle_segment = curr_gray[start_row:end_row, :]
                #right_middle_segment = curr_gray[start_row:end_row, 0:segment_width]
                #left_middle_segment  = curr_gray[start_row:end_row, segment_width:segment_width * 2]
                # right_center_block = depth_cal[start_row:end_row, 0:segment_width]
                # left_center_block = depth_cal[start_row:end_row, segment_width:segment_width * 2]
                # avg_left_depth = np.mean(left_center_block)
                # avg_right_depth = np.mean(right_center_block)
                # self.actual_left_half_avg_depth = (255 - avg_left_depth) * dep_distance / 255
                # self.actual_right_half_avg_depth = (255 - avg_right_depth) * dep_distance / 255
                
                #cv2.imshow('Middle Segment', middle_segment)
                #cv2.imshow('right_middle_segment', right_middle_segment)
                #cv2.imshow('left_middle_segment', left_middle_segment)
                #center_block = depth_cal[80:120, 120:160] # Height x Width
                #
                #
                # Choose image region to calculate depth
                center_block = depth_cal[62:152, 122:202] # Height x Width 244x 324 
                center_block_caution = depth_cal[62:182, 82:242] # Height x Width 244x 324
                center_block2 = depth_cal[62:152, 82:162]
                center_block3 = depth_cal[62:152, 162:242]
                bottom_block  = depth_cal[182:242, 2:322]
                TOP_block = depth_cal[2:62, 42:282]
                left_block = depth_cal[62:182, 2:82]
                right_block = depth_cal[62:182, 242:322]


                #right_center_block = depth_cal[40:80, 120:160]
                #left_center_block = depth_cal[40:80, 160:200]

                # ---------------------------------------------------------------------------------
                # |                             bottom_block                                      |
                # ---------------------------------------------------------------------------------
                #bottom_block = depth_cal[160:240, :]  # 取完整長方形區塊
                #right_half_mask = np.ones((80, 80), dtype=bool) # 創建右半三角形遮罩，將左側部分設為 0
                #for i in range(80):
                #    right_half_mask[i, :i] = False  # 將左側部分設為 False
               #
                #left_half_mask = np.ones((80, 80), dtype=bool) # 創建左半三角形遮罩，將右側部分設為 0
                #for i in range(80):
                #    left_half_mask[i, -(i+1):] = False  # 將右側部分設為 False
                #
                #bottom_block[:, :80] = np.where(right_half_mask, bottom_block[:, :80], 0 ) # 應用遮罩到長方形區塊，形成梯形區域
                #bottom_block[:, 240:320] = np.where(left_half_mask, bottom_block[:, 240:320], 0)
                #
#
                #right_triangle_depth = bottom_block[:, :80]  # 右邊的三角形區域
                #left_triangle_depth = bottom_block[:, 240:320]  # 左邊的三角形區域
#
                #combined_depth = right_triangle_depth + left_triangle_depth
#
                #non_zero_elements = bottom_block[bottom_block != 0]
                #avg_bottom_depth = np.mean(non_zero_elements) if non_zero_elements.size > 0 else 0
#
                ## -------------------------------------------------------------------------------------------------
                #
                ## Calculate current depth
                #avg_depth = np.mean(center_block)           # 取平均
                #avg_depth_caution = np.mean(center_block_caution)
                avg_depth = calculate_percentile_mean(center_block) # 取17%~97%平均
                avg_depth_caution = calculate_percentile_mean(center_block_caution)
                avg_depth2 = calculate_percentile_mean(center_block2)
                avg_depth3 = calculate_percentile_mean(center_block3)
                avg_depth_bottom = calculate_percentile_mean(bottom_block)
                avg_depth_TOP = calculate_percentile_mean(TOP_block)
                avg_depth_left = calculate_percentile_mean(left_block)
                avg_depth_right = calculate_percentile_mean(right_block)
                ##avg_depth = np.percentile(center_block, 75) # 第一四分衛數
                #avg_left_depth = np.mean(left_center_block)
                #avg_right_depth = np.mean(right_center_block)

                # ---------------------------------------------------------------------------------
                # |                                  NEW                                          |
                # ---------------------------------------------------------------------------------
                self.actual_avg_depth_one = (255 - avg_depth) * dep_distance / 255
                self.actual_avg_depth2_one = (255 - avg_depth2) * dep_distance / 255
                self.actual_avg_depth3_one = (255 - avg_depth3) * dep_distance / 255
                self.actual_avg_depth_caution_one = (255 - avg_depth_caution) * dep_distance / 255
                self.actual_avg_depth_left = (255 - avg_depth_left) * dep_distance / 255
                self.actual_avg_depth_right = (255 - avg_depth_right) * dep_distance / 255
                self.actual_avg_depth_TOP_one = (255 - avg_depth_TOP) * dep_distance / 255

                # **只在變數是 None 時賦值** 
                if self.actual_avg_depth_two is None:
                    self.actual_avg_depth_two = self.actual_avg_depth_one
                if self.actual_avg_depth2_two is None:
                    self.actual_avg_depth2_two = self.actual_avg_depth2_one
                if self.actual_avg_depth3_two is None:
                    self.actual_avg_depth3_two = self.actual_avg_depth3_one
                if self.actual_avg_depth_caution_two is None:
                    self.actual_avg_depth_caution_two = self.actual_avg_depth_caution_one
                if self.actual_avg_depth_TOP_two is None:
                    self.actual_avg_depth_TOP_two = self.actual_avg_depth_TOP_one
                    
                # 計算新的平均值 
                alpha = 0.7  #加權值
                self.actual_avg_depth = (alpha * self.actual_avg_depth_one + (1 - alpha) * self.actual_avg_depth_two)
                self.actual_avg_depth2 = (alpha * self.actual_avg_depth2_one + (1 - alpha) * self.actual_avg_depth2_two)              
                self.actual_avg_depth3 = (alpha * self.actual_avg_depth3_one + (1 - alpha) * self.actual_avg_depth3_two)
                self.actual_avg_depth_caution = (alpha * self.actual_avg_depth_caution_one + (1 - alpha) * self.actual_avg_depth_caution_two)
                self.actual_avg_depth_TOP = (alpha * self.actual_avg_depth_TOP_one + (1 - alpha) * self.actual_avg_depth_TOP_two)

                # ---------------------------------------------------------------------------------
                # |                                  OLD                                          |
                # ---------------------------------------------------------------------------------
                #self.actual_avg_depth = (255 - avg_depth) * dep_distance / 255
                #self.actual_avg_depth2 = (255 - avg_depth2) * dep_distance / 255
                #self.actual_avg_depth3 = (255 - avg_depth3) * dep_distance / 255
                #actual_avg_depth_caution = (255 - avg_depth_caution) * dep_distance / 255
                #actual_avg_depth_bottom = (255 - avg_depth_bottom) * dep_distance / 255
#
                #avg_combined_depth = np.mean(combined_depth[combined_depth != 0]) if np.any(combined_depth) else 0
                #avg_combined_depth2 = (255 - avg_combined_depth) * dep_distance / 255


                #if (self.actual_avg_depth <= 0.5 or self.actual_avg_depth2 <= 0.5 or self.actual_avg_depth3 <= 0.5):
                #    print(" have box ")
                ##print(actual_avg_depth_caution)
                #if(actual_avg_depth_caution <= 0.9):
                #    print(" have box caution ")
                ##print(actual_avg_depth_bottom)
                #if(actual_avg_depth_bottom <= 0.5):
                #    print(" have bottom ")
                #print("----------------------------------------------------------------------------")

                # ==========================================================
                # |                        fly                             |
                # ========================================================== 
                
                # current_avg_depth = (255 - avg_depth) * dep_distance / 255
                # # Set filter coefficient alpha, range between 0 and 1
                # alpha = 0.8
                # # Apply first-order filter
                # filtered_depth = alpha * current_avg_depth + (1 - alpha) * self.previous_avg_depth
                # # Update previous_avg_depth to the current filtered depth for the next iteration
                # self.previous_avg_depth = filtered_depth
                # # Update the actual depth value to the filtered depth
                # self.actual_avg_depth = filtered_depth

                
                # Most frequent value
                #most_frequent_value = np.bincount(center_block.flatten()).argmax()
                #self.actual_avg_depth = (255 - most_frequent_value) * dep_distance / 255
                #print("depth:", self.actual_avg_depth, "m")
                # ==========================================================
                # |                  Display combined image                |
                # ==========================================================  
                # Create black image region for video background.
                # combined_image = np.zeros((CAM_HEIGHT * 2 + 48, CAM_WIDTH * 3 + 100, 3), dtype=np.uint8)
                # # Place image to black image region.
                # combined_image[0:CAM_HEIGHT, 0:CAM_WIDTH] = bgr
                # combined_image[0:CAM_HEIGHT, CAM_WIDTH:CAM_WIDTH*2] = color_img
                # combined_image[CAM_HEIGHT:CAM_HEIGHT*2, 0:CAM_WIDTH] = bgr_nr
                # combined_image[CAM_HEIGHT:CAM_HEIGHT*2, CAM_WIDTH:CAM_WIDTH*2] = color_depth
                # combined_image[CAM_HEIGHT:CAM_HEIGHT*2, CAM_WIDTH:CAM_WIDTH*2 +50] = depth_with_colorbar
                # #combined_image[CAM_HEIGHT:CAM_HEIGHT + 48, CAM_WIDTH*2 +50:CAM_WIDTH*3 +50] = central_color_depth
                # #combined_image[CAM_HEIGHT:CAM_HEIGHT + 48, CAM_WIDTH*2 +50:CAM_WIDTH*3 +100] = central_depth_with_colorbar
                # cv2.imshow('Combined Display', combined_image)
                # cv2.moveWindow('Combined Display', 0, 0)
                # writer_flow.write(combined_image)
                # ==========================================================
                # |                  Display raw image                |
                # ========================================================== 
                cv2.imshow('Combined Display', color_img)
                cv2.moveWindow('Combined Display', 0, 0)
                writer_flow.write(color_img)

                # ==========================================================
                # |                          Next                          |
                # ==========================================================  
                # Current frame -> previous frame 
                self.prev_gray = curr_gray
                # Current position -> previous position 
                self.prev_tx, self.prev_ty, self.prev_tz = self.tx, self.ty, self.tz 
                # Current attitude angle -> previous attitude angle
                self.prev_rx, self.prev_ry, self.prev_rz = self.rx, self.ry, self.rz
                # Current actual_avg_depth -> previous actual_avg_depth
                self.actual_avg_depth_two = self.actual_avg_depth
                self.actual_avg_depth2_two = self.actual_avg_depth2
                self.actual_avg_depth3_two = self.actual_avg_depth3
                self.actual_avg_depth_caution_two = self.actual_avg_depth_caution
                self.actual_avg_depth_TOP_two = self.actual_avg_depth_TOP

                ch = 0xFF & cv2.waitKey(5)  # Each loop displays a frame and waits for 5ms.
                if ch == 27:                # Press key ESC (ASCII code is 27)
                    self.stop()             # Call stop function
                    break                   # Exit loop
                self._cb(bayer_img)

    # Stop ImageDownloader thread
    def stop(self):
        self._running = False
# MainWindow繼承了QtWidgets.QWidget的屬性
class MainWindow(QtWidgets.QWidget):
    def __init__(self, URI):
        QtWidgets.QWidget.__init__(self)
        # Initial parameters
        self.frame_updated = False
        self.init_timestamp = None
        self.initial_timestamp = None
        self.file_counter = 1
        self.is_avoiding = False  # 新增的标志位，表示当前是否正在避障
        self.last_avg_depth = None  # 用于存储上一次的平均深度
        self.consecutive_obstacle_count = 0  # 记录连续的障碍物检测次数
        self.sync_list = []
        self.cmd_log_list = []
        self.data_df = pd.DataFrame(columns=['IMU_time', 'Frame_time', 'X', 'Y', 'Z',
                                             'Roll', 'Pitch', 'Yaw', 'Frame_timestamp', 'depth', 'right_depth', 'left_depth'])
        self.data_org = pd.DataFrame(columns=['IMU_time', 'X', 'Y', 'Z',
                                             'Roll', 'Pitch', 'Yaw'])
        self.state = 0 
        self.record_start = False
        self.low_depth_count = 0
        self.right_depth_count = 0
        self.R_depth_count = 0
        self.L_depth_count = 0
        self.TOP_depth_count = 0
        self.TOP_fly = 0
        self.reg_RL = 0 
        self.sequence = 0

        self.dt = 0.1 


        self.w = -10.0
        self.d_c = 0.4106
        self.b = -self.w * self.d_c
        self.depth_history = []
        #===============================#
        #              RNN              #
        #===============================#
        # self.ai_brain = DroneAIBrain("drone_rnn_weights.pth")
        self.neuron = LTCNeuron(w=self.w, b=self.b, tau=1.0, beta=9.806)
        # ==========================================================
        # |                     Window setting                     |
        # ========================================================== 
        self.setWindowTitle('Crazyflie / AI deck FPV demo')

        self.mainLayout = QtWidgets.QVBoxLayout()

        self.image_frame = QtWidgets.QLabel()
        self.mainLayout.addWidget(self.image_frame)

        self.gridLayout = QtWidgets.QGridLayout()
        self.gridLayout.addWidget(QtWidgets.QLabel('Position (X/Y/Z)'), 0, 0, 1, 1, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.gridLayout.addWidget(QtWidgets.QLabel('Pose (roll/pitch/yaw)'), 1, 0, 1, 1, QtCore.Qt.AlignmentFlag.AlignLeft)
        # self.gridLayout.addWidget(QtWidgets.QLabel('battery(4.2V)'), 2, 0, 1, 1, QtCore.Qt.AlignmentFlag.AlignLeft)
        
        self.labels = {
            'stateEstimate.x': {
                'widget': QtWidgets.QLabel('X'),
                'x_grid': 0, 'y_grid': 1,
                'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
            },
            'stateEstimate.y': {
                'widget': QtWidgets.QLabel('Y'),
                'x_grid': 0, 'y_grid': 2,
                'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
            },
            'stateEstimate.z': {
                'widget': QtWidgets.QLabel('Z'),
                'x_grid': 0, 'y_grid': 3,
                'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
            },
            'stabilizer.roll': {
                'widget': QtWidgets.QLabel('roll'),
                'x_grid': 1, 'y_grid': 1,
                'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
            },
            'stabilizer.pitch': {
                'widget': QtWidgets.QLabel('pitch'),
                'x_grid': 1, 'y_grid': 2,
                'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
            },
            'stabilizer.yaw': {
                'widget': QtWidgets.QLabel('yaw'),
                'x_grid': 1, 'y_grid': 3,
                'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
            }
        #    'pm.vbat': {  # 新增電池電壓的標籤
        #         'widget': QtWidgets.QLabel('0 V'),  # 初始電壓為0 V
        #         'x_grid': 2, 'y_grid': 1,
        #         'alignment': QtCore.Qt.AlignmentFlag.AlignLeft
        #     }
        
            
            
        }
        for name in self.labels:
            w = self.labels[name]
            self.gridLayout.addWidget(w['widget'], w['x_grid'], w['y_grid'], 1, 1, w['alignment'])
        
        self.mainLayout.addLayout(self.gridLayout)

        self.setLayout(self.mainLayout)

        # ==========================================================
        # |                Check Crazyflie setting                 |
        # ========================================================== 
        cflib.crtp.init_drivers()
        self.cf = Crazyflie(ro_cache=None, rw_cache='cache')

        # Connect callbacks from the Crazyflie API
        # 設定連線跟斷線的時候要呼叫甚麼
        self.cf.connected.add_callback(self.connected) #如果連接到就呼叫self.connect, connect函式會拿IMU data(每14ms拿一次)
        self.cf.disconnected.add_callback(self.disconnected) #如果斷線就呼叫self.disconnect

        # Connect to the Crazyflie
        self.cf.open_link(URI)

        if not self.cf.link:
            print('Could not connect to Crazyflie')
            sys.exit(1)

        if not hasattr(self.cf.link, 'cpx'):
            print('Not connecting with WiFi')
            self.cf.close_link()
        else: #執行深度計算以及創建兩個計時器(hoverTimer, flow_control_timer)
            # ==========================================================
            # |                       Flow Control                     |
            # ========================================================== 
            # check yaw angle only fly condition
            self._imgDownload = ImageDownloader(self.cf.link.cpx, self.updateImage)
            self._imgDownload.start() # 在另一個執行緒中執行ImageDownloader裡面的run
            
            # Arm the Crazyflie
            self.cf.platform.send_arming_request(True)
            time.sleep(1.0)

            self.hover = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0, 'height': 0.4}

            
            
            self.hoverTimer = QtCore.QTimer() # 不斷更新飛行指令
            self.hoverTimer.timeout.connect(self.sendHoverCommand)
            self.hoverTimer.setInterval(100)
            self.hoverTimer.start()
           #
            # ==========================================================
            # |                     Forward at 10s                     |
            # ==========================================================   
            self.flow_control_timer = QtCore.QTimer() # 檢查現在在哪個state
            self.flow_control_timer.timeout.connect(self.check_state_and_fly) #計時器時間到的時候就做check_state_and_fly
            self.flow_control_timer.start(100)  # 計時器時間設為100毫秒, 每100毫秒檢查一次 state
            
#

    def check_state_and_fly(self):
        if self.state == 1:
            #print(self.state)
            self.start_flying_and_check()
            self.flow_control_timer.stop()  # Stop the loop once state is 1, 把flow_control_timer關掉
            


    def start_flying_and_check(self):
        self.hover['x'] = 0.15  # 設定前進速度
        self.sendHoverCommand()  # 發送前進命令
        QtCore.QTimer.singleShot(1000, self.start_depth_check) # 1秒後開始檢查深度

            

    def start_depth_check(self):
        self.depth_timer = QtCore.QTimer() # 用來檢查深度的計時器, 每0.15秒檢查一次
        self.depth_timer.timeout.connect(self.check_depth) 
        self.depth_timer.start(150)

    def check_depth(self):
        # depth_values = [
        #     self._imgDownload.actual_avg_depth,
        #     self._imgDownload.actual_avg_depth2,
        #     self._imgDownload.actual_avg_depth3,
        # ]
        current_depth = self._imgDownload.actual_avg_depth
        y_out = self.neuron.forward(current_depth, self.dt)
        if (self.state == 1):
            if (y_out > 0.5):
                    print("STOP!!!!")
                    self.state = 2
                    self.hover['x'] = 0
                    self.sendHoverCommand()
        elif (self.state == 2):
            if (y_out < 0.5):
                    print("FORWARD!!!!")
                    self.state = 1
                    self.hover['x'] = 0.15
                    self.sendHoverCommand()
        # record = {
        #     'timestamp': self.sequence,     # 紀錄時間 (可選)
        #     'center_depth': current_depth,       # 深度
        #     'center_left_depth': self._imgDownload.actual_avg_depth2,
        #     'center_right_depth': self._imgDownload.actual_avg_depth3,
        #     'caution_depth': self._imgDownload.actual_avg_depth_caution,
        #     'left_depth': self._imgDownload.actual_avg_depth_left,
        #     'right_depth': self._imgDownload.actual_avg_depth_right,
        #     'hover_x': self.hover['x'],   # 速度
        #     'state': self.state           # 狀態
        # }
        # 只記錄中間
        record = {
            'timestamp': self.sequence,     # 紀錄時間 (可選)
            'center_depth': current_depth,       # 深度
            'hover_x': self.hover['x'],   # 速度
            'state': self.state,           # 狀態
            'y_out': y_out
        }
        self.depth_history.append(record)
        self.sequence += 1
        # if any(depth < 0.55 for depth in depth_values):
        #     self.low_depth_count += 1  # 記錄低深度檢測次數
        #     print("-----------box-----------------")
        # else:
        #     self.low_depth_count = 0  # 如果沒有低深度值，重置計數
        #     #print("--------------------------------------")
        

        # if ( self._imgDownload.actual_avg_depth_TOP < 0.40 ):     
        #     self.TOP_depth_count += 1  # 記錄低深度檢測次數
        #     print("--------TOP_box-----------------")
        # else:
        #     self.TOP_depth_count = 0  # 如果沒有低深度值，重置計數
        #     print("--------------------------------------")


        # if ( 2.0 >= self._imgDownload.actual_avg_depth_caution >= 0.8 ):     #哪邊比較淺哪邊加1
        #     if(self._imgDownload.actual_avg_depth_left < self._imgDownload.actual_avg_depth_right):
        #         self.L_depth_count += 1
        #     elif(self._imgDownload.actual_avg_depth_left > self._imgDownload.actual_avg_depth_right):
        #         self.R_depth_count += 1
        #     else:
        #         None
        #     #print(f"L_count = {self.L_depth_count}, R_count = {self.R_depth_count}")
        # else:
        #     print("-----------caution_box-----------------")

        # if self.low_depth_count >= 2:
        #     self.state = 2
        #     self.hover['x'] = 0.0  # 停止前進
        #     self.sendHoverCommand()

        #     if( self.L_depth_count <= self.R_depth_count):  #往深度深的移動(沒有障礙物的地方)
        #         self.hover['y'] = 0.15  # 設定為向左飛行
        #         print("left================================================")
        #     else:
        #         self.hover['y'] = -0.15  # 設定為向右飛行
        #         print("righ================================================")

        #     self.sendHoverCommand()  # 發送左飛命令
            
        #     self.low_depth_count = 0
        #     self.L_depth_count = 0
        #     self.R_depth_count = 0
        #     self.TOP_depth_count = 0
        #     self.left_flying_depth_check()
        #     self.depth_timer.stop()
        

        # if self.TOP_depth_count >= 2:
        #     self.state = 2

        #     self.hover['x'] = 0.0  # 設定前進速度
        #     self.sendHoverCommand()  # 發送前進命令
        #     self.updateHover('height', -0.02)
        #     self.TOP_fly += 0.02

        #     self.low_depth_count = 0
        #     self.L_depth_count = 0
        #     self.R_depth_count = 0
        #     self.TOP_depth_count = 0
        #     self.TOP_flying_depth_check()
        #     self.depth_timer.stop()

    def TOP_flying_depth_check(self):
        self.TOP_fly_depth_timer = QtCore.QTimer()
        self.TOP_fly_depth_timer.timeout.connect(self.check_TOP_fly_depth)  # 每0.1秒檢查一次深度
        self.TOP_fly_depth_timer.start(150)  # 啟動左飛深度檢查定時器

    def check_TOP_fly_depth(self):
        
        if ( self._imgDownload.actual_avg_depth_TOP > 0.50 ):   
            self.TOP_depth_count += 1  # 記錄低深度檢測次數
            print("-----------noting-----------------")

        else:
            self.TOP_depth_count = 0  # 如果沒有低深度值，重置計數
            print("--------TOP still detected -----------------")
           
        self.updateHover('height', -0.02)
        self.TOP_fly += 0.02

        if self.TOP_depth_count >= 2:
            

            self.hover['x'] = 0.15
            self.sendHoverCommand()
            QtCore.QTimer.singleShot(1500, self.restore_height_and_stop_left_fly)
            self.TOP_fly_depth_timer.stop()
            self.TOP_depth_count = 0 
            print("TOP_stop================================================")
    
    def restore_height_and_stop_left_fly(self):
        # 恢復高度到 0.25
        self.hover['x'] = 0.0
        self.updateHover('height', self.TOP_fly)
        self.sendHoverCommand()

        # 等待 0.5 秒後接回 stop_left_fly
        self.TOP_fly = 0 
        QtCore.QTimer.singleShot(1000, self.stop_left_fly)

    def left_flying_depth_check(self):
        self.left_fly_depth_timer = QtCore.QTimer()
        self.left_fly_depth_timer.timeout.connect(self.check_left_fly_depth)  # 每0.1秒檢查一次深度
        self.left_fly_depth_timer.start(150)  # 啟動左飛深度檢查定時器

    def check_left_fly_depth(self):
        depth_values = [
            self._imgDownload.actual_avg_depth,
            self._imgDownload.actual_avg_depth2,
            self._imgDownload.actual_avg_depth3,
        ]
        if all(depth > 0.60 for depth in depth_values):
            self.right_depth_count += 1  # 記錄低深度檢測次數
            print("-----------noting-----------------")
        else:
            self.right_depth_count = 0  # 如果沒有低深度值，重置計數
            print("-----------box still detected-----------------")

        if self.right_depth_count >= 2:
            
            self.left_fly_depth_timer.stop()
            QtCore.QTimer.singleShot(600, self.stop_left_fly)
            self.right_depth_count = 0
            print("stop================================================")


    def stop_left_fly(self):
        # 停止向左飛行
        self.state = 3  # 恢復靜止狀態
        self.hover['y'] = 0.0
        self.hover['x'] = 0.15
        self.sendHoverCommand()  # 發送停止命令

        print(f"Stopped left flying, current state: {self.state}")

        # 持續檢查障礙物並判斷是否需要右飛
        QtCore.QTimer.singleShot(1000, self.start_depth_check)



    #===========================================================
    #                updateImage(old)
    #===========================================================
    # def updateImage(self, image):
    #     # Revise half
    #     i = QtGui.QImage(image, CAM_WIDTH, CAM_HEIGHT, QtGui.QImage.Format.Format_Grayscale8).scaled((CAM_WIDTH)*1, (CAM_HEIGHT)*1)
    #     self.image_frame.setPixmap(QtGui.QPixmap.fromImage(i))
    #     self.frame_updated = True

    #===========================================================
    #                updateImage(old)
    #===========================================================
    # 告訴pos_data有新的照片, 並把照片更新到畫面中
    def updateImage(self, image):
        # current timestamp
        current_frame_timestamp = timer() # 獲取當下系統時間
        # First timestamp
        if self.init_timestamp is None:
            self.init_timestamp = current_frame_timestamp
        # Frame timestamp  difference
        self.frame_diff = current_frame_timestamp - self.init_timestamp   
        # Revise half
        i = QtGui.QImage(image, CAM_WIDTH, CAM_HEIGHT, QtGui.QImage.Format.Format_Grayscale8).scaled((CAM_WIDTH)*1, (CAM_HEIGHT)*1)
        self.image_frame.setPixmap(QtGui.QPixmap.fromImage(i))
        self.frame_updated = True

    # ==========================================================
    # |                 Keyboard control (Press)               |
    # ==========================================================    
    # 當按下鍵盤時會執行這個函式  
    def keyPressEvent(self, event):
        # if (not event.isAutoRepeat()):
        if (event.isAutoRepeat()):
            if (event.key() == QtCore.Qt.Key.Key_Left):
                self.updateHover('y', 1)
            if (event.key() == QtCore.Qt.Key.Key_Right):
                self.updateHover('y', -1)
            if (event.key() == QtCore.Qt.Key.Key_Up):
                self.updateHover('x', 1)
            if (event.key() == QtCore.Qt.Key.Key_Down):
                self.updateHover('x', -1)
            if (event.key() == QtCore.Qt.Key.Key_A):
                self.updateHover('yaw', -70)
            if (event.key() == QtCore.Qt.Key.Key_D):
                self.updateHover('yaw', 70)
            if (event.key() == QtCore.Qt.Key.Key_Z):
                self.updateHover('yaw', -200)
            if (event.key() == QtCore.Qt.Key.Key_X):
                self.updateHover('yaw', 200)
            if (event.key() == QtCore.Qt.Key.Key_W):
                self.updateHover('height', 0.1)
            if (event.key() == QtCore.Qt.Key.Key_S):
                self.updateHover('height', -0.1)

            if (event.key() == QtCore.Qt.Key.Key_T):
                self.state = 1
                self.record_start = False
            if (event.key() == QtCore.Qt.Key.Key_R):
                self.updateHover('x', 0)
                self.updateHover('y', 0)
                self.updateHover('height', 0)
                self.downTimer = QtCore.QTimer()
                self.downTimer.timeout.connect(self.down)
                self.downTimer.setInterval(200)
                self.downTimer.start() 


    def down(self):
        self.depth_timer.stop()
        if(self.hover["height"] <= 0.00):
            print('降落')
            self.hover = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0, 'height': 0.0}
            print(f'降落高度: {self.hover["height"]}')
            self.downTimer.stop()
        # 調用保存數據並關閉連接的函數
            self.save_and_close()
         # 結束程式
            sys.exit()
        else:
            self.updateHover('height', -0.05)
            print('準備降落')
            print(f'降落高度: {self.hover["height"]}')

    # ==========================================================
    # |                 Keyboard control (Release)             |
    # ========================================================== 
    def keyReleaseEvent(self, event):
        if (not event.isAutoRepeat()):
            if (event.key() == QtCore.Qt.Key.Key_Left):
                self.updateHover('y', 0)
            if (event.key() == QtCore.Qt.Key.Key_Right):
                self.updateHover('y', 0)
            if (event.key() == QtCore.Qt.Key.Key_Up):
                self.updateHover('x', 0)
            if (event.key() == QtCore.Qt.Key.Key_Down):
                self.updateHover('x', 0)
            if (event.key() == QtCore.Qt.Key.Key_A):
                self.updateHover('yaw', 0)
            if (event.key() == QtCore.Qt.Key.Key_D):
                self.updateHover('yaw', 0)
            if (event.key() == QtCore.Qt.Key.Key_W):
                self.updateHover('height', 0)
            if (event.key() == QtCore.Qt.Key.Key_S):
                self.updateHover('height', 0)
            if (event.key() == QtCore.Qt.Key.Key_Z):
                self.updateHover('yaw', 0)
            if (event.key() == QtCore.Qt.Key.Key_X):
                self.updateHover('yaw', 0)
            # if (event.key() == QtCore.Qt.Key.Key_L):    
            #     self.closeEvent(QtGui.QCloseEvent())
            #     sys.exit(1)
            # if (event.key() == QtCore.Qt.Key.Key_G):
            #     self.updateHover('x', 0)   

    # ==========================================================
    # |                        Forward                         |
    # ==========================================================   
    def forward_fly(self):
        self.hover = {'x': 0.2, 'y': 0, 'yaw': 0,
                      'height': self.hover['height']}
                      #'height': self.hover['height']}
        self.sendHoverCommand()

    # ==========================================================
    # |                       Right Fly                        |
    # ==========================================================      
    def right_fly(self):
        self.hover = {'x': 0, 'y': -0.2, 'yaw': 0,              
                      'height': self.hover['height']}
        self.sendHoverCommand() 

    # ==========================================================
    # |                       Left Fly                         |
    # ==========================================================      
    def left_fly(self):
        self.hover = {'x': 0, 'y': 0.2, 'yaw': 0,              
                      'height': self.hover['height']}
        self.sendHoverCommand() 

    # ==========================================================
    # |                       Yaw fly                          |
    # ==========================================================      
    def yaw_fly(self):
        self.hover = {'x': 0, 'y': 0, 'yaw': 72,                # yaw deg = 72 deg
                      'height': self.hover['height']}
        self.sendHoverCommand()    

    # ==========================================================
    # |           Forward (Avoidance decision making)          |
    # ==========================================================     
    # def avoid_obstacle(self):
    #     if(self._imgDownload.actual_avg_depth < 1):
    #         if self._imgDownload.actual_left_half_avg_depth < self._imgDownload.actual_right_half_avg_depth:
    #             print("Stop! shift right!")
    #             self.hover = {'x': 0.1, 'y': -0.2, 'yaw': 0, 'height': self.hover['height']}
    #             self.sendHoverCommand()
    #         else:            
    #             print("Stop! shift left!")
    #             self.hover = {'x': 0.1, 'y': 0.2, 'yaw': 0, 'height': self.hover['height']}
    #             self.sendHoverCommand()
    #     else: #self._imgDownload.actual_avg_depth < 0.3:                    
    #         print("NO obstacle!")
    #         self.hover = {'x': 0.2, 'y': 0, 'yaw': 0, 'height': self.hover['height']}
    #         self.sendHoverCommand()

    def avoid_obstacle_fly(self):
        self.hover = {'x': 0.2, 'y': 0, 'yaw': 0,
                      'height': self.hover['height']}
                    #   'height': self.hover['height']}
        self.sendHoverCommand()
        # if self._imgDownload.actual_right_half_avg_depth < 0.5:
        #     print("Stop!")
        #     self.hover = {'x': 0, 'y': 0, 'yaw': 0, 'height': self.hover['height']}
        #     self.sendHoverCommand()
        # else:
        #     print("Forward!")
        #     self.hover = {'x': 0.2, 'y': 0, 'yaw': 0, 'height': self.hover['height']}
        #     self.sendHoverCommand()

    # ==========================================================
    # |               Stop forward and then hovering           |
    # ========================================================== 
    def stopforward(self):
        self.hover = {'x': 0, 'y': 0, 'yaw': 0, 'height': self.hover['height']}
        self.sendHoverCommand()

    # ==========================================================
    # |                      Landing                           |
    # ========================================================== 
    def landing(self):
        self.hover = {'x': 0, 'y': 0, 'yaw': 0, 'height': 0}
        self.sendHoverCommand()

    # ==========================================================
    # |                      Stop fly                          |
    # ========================================================== 
    def stopfly(self):
        self.closeEvent(QtGui.QCloseEvent())
        sys.exit(1)

    # ==========================================================
    # |                      Fly Command                       |
    # ========================================================== 
    # def sendHoverCommand(self):
    #     self.cf.commander.send_hover_setpoint(
    #         self.hover['x'], self.hover['y'], self.hover['yaw'],
    #         self.hover['height']) 
    # def sendHoverCommand(self):
    #     self.cf.commander.send_position_setpoint(
    #         self.hover['x'], self.hover['y'], self.hover['height'], self.hover['yaw'])
    def sendHoverCommand(self):
        # 1. 發送原本的飛行指令
        print("function: sendHoverCommand")
        print(f"x:{self.hover['x']}, y: {self.hover['y']}")
        self.cf.commander.send_hover_setpoint(
            self.hover['x'], self.hover['y'], self.hover['yaw'],
            self.hover['height'])
        
        # # 2. 獲取當下的系統時間
        # current_time = timer()
        
        # # 3. 安全地獲取當下的深度值 (避免程式剛啟動時 _imgDownload 還沒準備好而報錯)
        # current_depth = 0.0
        # if hasattr(self, '_imgDownload'):
        #     # 取得 ImageDownloader 裡算出的平均深度
        #     depth_center  = self._imgDownload.actual_avg_depth 
        #     depth_center2 = self._imgDownload.actual_avg_depth2 
        #     depth_center3 = self._imgDownload.actual_avg_depth3 
        #     depth_caution = self._imgDownload.actual_avg_depth_caution 
        #     depth_left    = self._imgDownload.actual_avg_depth_left 
        #     depth_right   = self._imgDownload.actual_avg_depth_right
        # # 4. 將數據記錄到 list 中
        # # 檢查是否存在 cmd_log_list (防止忘記在 __init__ 初始化)
        # if not hasattr(self, 'cmd_log_list')  and (self.record_start):
        #     self.cmd_log_list = []

        # self.cmd_log_list.append({
        #     'Timestamp': current_time,
        #     'Cmd_X': self.hover['x'],
        #     'Cmd_Y': self.hover['y'],
        #     'Cmd_Yaw': self.hover['yaw'],
        #     'Cmd_Height': self.hover['height'],
        #     'Depth_center': depth_center,
        #     'Depth_center2': depth_center2,
        #     'Depth_center3': depth_center3,
        #     'Depth_caution': depth_caution,
        #     'Depth_left': depth_left,
        #     'Depth_right': depth_right,
        #     'State': self.state           # 順便記錄當下的狀態 (避障中/飛行中...)
        # })

    def updateHover(self, k, v):
        if (k != 'height'):
            self.hover[k] = v * SPEED_FACTOR
        else:
            self.hover[k] += v

    def disconnected(self, URI):
        print('Disconnected')
        sys.exit(1)

    def connected(self, URI): #建立log來告訴crazyfly要傳甚麼data過來
        print("Initial Position (X/Y/Z): {:.2f}, {:.2f}, {:.2f}".format(0.0, 0.0, 0.0))
        print('We are now connected to {}'.format(URI))
        # The definition of the logconfig can be made before connecting
        
        # 創一個log(Stabilizer), 每14ms抓一次data
        lp = LogConfig(name='Stabilizer', period_in_ms=14) # Original 0.1s, 28 data per second / 7 frame per second
        # 指定要哪些變數
        lp.add_variable('stateEstimate.x', 'float')   # The estimated position of the platform in the global reference frame, X [m].
        lp.add_variable('stateEstimate.y', 'float')   # The estimated position of the platform in the global reference frame, Y [m].
        lp.add_variable('stateEstimate.z', 'float')   # The estimated position of the platform in the global reference frame, Z [m].
        lp.add_variable('stabilizer.roll', 'float')   # Attitude, roll angle [deg]
        lp.add_variable('stabilizer.pitch', 'float')  # Attitude, pitch angle (legacy CF2 body coordinate system, where pitch is inverted) [deg].
        lp.add_variable('stabilizer.yaw', 'float')    # Attitude, yaw angle [deg].

        try:
            self.cf.log.add_config(lp)# 把設定好的lp都到crazyfly的log中
            lp.data_received_cb.add_callback(self.pos_data) # data送回來的時候就呼叫pos_data, pos_data會把IMU跟照片存起來
            lp.start() #開始logging(傳資料)
        except KeyError as e:
            print('Could not start log configuration,'
                  '{} not found in TOC'.format(str(e)))
        except AttributeError:
            print('Could not add Position log config, bad configuration.')

    # ==========================================================
    # |                   Position & Attitude                  |
    # ==========================================================    
    # log callback 的固定參數：timestamp、這一筆 log 的資料、是哪個 log 設定。
    def pos_data(self, timestamp, data, logconf):
        print("Function: pos_data")
        # ==========================================================
        # |              print out put image array funtion         |
        # ==========================================================  
        def pixmap_to_numpy(pixmap):
            """Convert QPixmap to NumPy array."""
            if pixmap is None:
                return None

            # Convert QPixmap to QImage
            qimage = pixmap.toImage()

            # 確保 QImage 是灰階格式
            if qimage.format() != QtGui.QImage.Format.Format_Grayscale8:
                print("Warning: QImage is not in Grayscale8 format! Converting...")
                qimage = qimage.convertToFormat(QtGui.QImage.Format.Format_Grayscale8)

            # 提取位元組並轉換為 NumPy 陣列
            buffer = qimage.bits().asstring(qimage.sizeInBytes())
            image_array = np.frombuffer(buffer, dtype=np.uint8).reshape(qimage.height(), qimage.width())

            return image_array
        # ---------------------------------------------------------------------------------

        # The timstamp of the data received 
        current_data_timestamp = timer()
        global latest_data
        # The timstamp of the first data received 
        if self.initial_timestamp is None:
             self.initial_timestamp = current_data_timestamp
        # 存照片的資料夾
        folder_path = "image_folder"    
        if not os.path.exists(folder_path):
                os.makedirs(folder_path)  
        # 儲存Original IMU & position
        org_time_diff = current_data_timestamp - self.initial_timestamp
        org_row = { 'IMU_time': org_time_diff,
                    'X':     data['stateEstimate.x'],
                    'Y':     data['stateEstimate.y'],
                    'Z':     data['stateEstimate.z'],
                    'Roll':  data['stabilizer.roll'],
                    'Pitch': data['stabilizer.pitch'],
                    'Yaw':   data['stabilizer.yaw']
        }
        # Exclude empty columns before join operation
        # Then perform the connection operation
        self.data_org = self.data_org.dropna(axis=1, how='all')
        self.data_org = pd.concat([self.data_org, pd.DataFrame([org_row])], ignore_index=True)

        # ==========================================================
        # |              if frame updated then recieved            |
        # ==========================================================    
        if self.frame_updated:
            # the timstamp of the first frame received 
            if self.initial_timestamp is None:
                self.initial_timestamp = current_data_timestamp
            latest_data = data
            time_diff = current_data_timestamp - self.initial_timestamp 
            # new_row = { 'IMU_time': time_diff,
            #             'Frame_time': self.frame_diff,
            #             'X':     data['stateEstimate.x'],
            #             'Y':     data['stateEstimate.y'],
            #             'Z':     data['stateEstimate.z'],
            #             'Roll':  data['stabilizer.roll'],
            #             'Pitch': data['stabilizer.pitch'],
            #             'Yaw':   data['stabilizer.yaw'],
            #             'Frame_timestamp': current_data_timestamp,
            #             'depth':           self._imgDownload.actual_avg_depth,
            #             'right_depth':     self._imgDownload.actual_right_half_avg_depth,
            #             'left_depth':      self._imgDownload.actual_left_half_avg_depth           
            # }


            # Exclude empty columns before join operation
            # Then perform the connection operation
            # self.data_df = self.data_df.dropna(axis=1, how='all')
            # self.data_df = pd.concat([self.data_df, pd.DataFrame([new_row])], ignore_index=True)
            # Exclude empty columns before join operation
            # Then perform the connection operation
            # save frame 
            # image_path = os.path.join(folder_path, f'image_{self.file_counter}.png')  # use counter to naming frame
            #image_path = os.path.join(folder_path, f'image_{current_data_timestamp}.jpg')  # use timestamp to naming frame

            # ==========================================================
            # |              print out put image array                 |
            # ==========================================================  
            pixmap = self.image_frame.pixmap()
            # Convert QPixmap to NumPy array
            image_array = pixmap_to_numpy(pixmap)
            # Print the matrix
            print("IMU Matrix:")
            print(image_array)
            print("=====================================================")   
            # ---------------------------------------------------------------------------------

            # self.file_counter += 1  # update counter value
            # self.image_frame.pixmap().save(image_path, 'PNG') #要存照片才開
            self.frame_updated = False
            # sync. frame & data 
            # sync_info = {'timestamp': current_data_timestamp, 'file_counter': self.file_counter}
            # self.sync_list.append(sync_info)

        # Window
        for name in data:
            # 確認 labels 中是否有這個鍵
            if name in self.labels:
                self.labels[name]['widget'].setText('{:.03f}'.format(data[name]))

    # ==========================================================
    # |                       Close event                      |
    # ==========================================================    
    def closeEvent(self, event):
        if (self.cf is not None):
            self.save_and_close()
        super().closeEvent(event)


    def save_and_close(self):
        # 停止儲存影像
        self._imgDownload.stop()

        if not self.depth_history:
            print("沒有資料可以儲存")
            return

        print(f"正在儲存 {len(self.depth_history)} 筆資料到 depth_data...")
        
        try:
            with open('depth_data.csv', 'w', newline='', encoding='utf-8') as f:
                # 定義欄位名稱
                # fieldnames = ['timestamp', 'center_depth', 'center_left_depth', 'center_right_depth', 'caution_depth', 'left_depth', 'right_depth', 'hover_x', 'state']
                fieldnames = ['timestamp', 'center_depth', 'hover_x', 'state', 'y_out']
                writer = csv.DictWriter(f, fieldnames=fieldnames)

                writer.writeheader() # 寫入標題
                writer.writerows(self.depth_history) # 一次寫入所有資料
            
            print("存檔完成！")
        except Exception as e:
            print(f"存檔失敗: {e}")

        # 儲存資料到 Excel
        # self.data_df.to_excel('C:/Users/ytyla/Desktop/pc_crazyfly/crazyflie-lib-python-master/image_folder/flight_data.xlsx', index=False)
        # self.data_org.to_excel('C:/Users/ytyla/Desktop/pc_crazyfly/crazyflie-lib-python-master/image_folder/org_imu.xlsx', index=False)
        # save sync info to a file
        # sync_df = pd.DataFrame(self.sync_list)
        # sync_df.to_excel('C:/Users/ytyla/Desktop/pc_crazyfly/crazyflie-lib-python-master/image_folder/sync_info.xlsx', index=False)
        # 存深度跟fly command
        # if hasattr(self, 'cmd_log_list') and self.cmd_log_list:
        #     cmd_df = pd.DataFrame(self.cmd_log_list)
        #     cmd_df.to_excel('C:/Users/ytyla/Desktop/pc_crazyfly/crazyflie-lib-python-master/image_folder/cmd_log.xlsx', index=False)
        #     print("Command log saved!")
        # 確保數據保存後才關閉連接
        writer_flow.release()
        self.cf.close_link()

# 起點
if __name__ == '__main__':
    # 建立整個 Qt 應用程式物件
    appQt = QtWidgets.QApplication(sys.argv)
    # 產生主視窗實例, 將URI傳入class
    win = MainWindow(URI)
    # 把主視窗顯示出來
    win.show()
    # 進入 Qt 的事件迴圈（message loop）。從這行開始，程式會在這個函式裡「阻塞」，直到視窗被關閉或呼叫 quit()
    appQt.exec()
