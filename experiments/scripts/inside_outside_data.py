# _*_ coding:utf-8 _*_
import matplotlib.pyplot as plt
import os
import numpy as np
import random
import help_api
import numpy as np
import cv2
import time
import os
path = os.getcwd()

import matplotlib.pyplot as plt

class oval(object):
    def __init__(self, a,b,x0,y0):
        self.x0 = x0
        self.y0 = y0
        self.a = a
        self.b = b
        self.xy_data()

    # ·½·¨,»­Ô²
    def xy_data(self):
        theta = np.array(np.arange(0, 2 * np.pi, 0.00001))
        self.x_data = self.a * np.cos(theta) + self.x0
        self.y_data = self.b * np.sin(theta) + self.y0

    def plot(self):
        plt.plot(self.x_data, self.y_data, color='white', linestyle='-')

plt.figure()
a = oval(1.8,1.8,2,7)
b = oval(1.8,1.8,7,2)
plt.figure(figsize=(2.24, 2.24), facecolor='black', edgecolor='black', linewidth=4)
plt.xlim([0, 9])
plt.ylim([0, 9])
plt.axis('off')
plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
a.plot()
b.plot()
plt.savefig('temp.png')
plt.close()

drawing = False
ix, iy = 0, 0

def nothing(x):
    pass

def draw(event,x,y,flags,param):
    global ix, iy, drawing
    if event== cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:
        if drawing :
            # cv2.line(pic_win,(ix,iy), (x,y), (b,g,r),size)
            cv2.circle(pic_win, (ix,iy), 1, (255,255,255), 4)
            ix, iy = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing =False
def draw_point(event,x,y,flags,param):
    global ix, iy, drawing,counting
    if event== cv2.EVENT_LBUTTONDOWN:
        # cv2.line(pic_win,(ix,iy), (x,y), (b,g,r),size)
        ix, iy = x, y
        cv2.circle(pic_win, (ix,iy), 8, (255,255,255),thickness=-1)
        counting +=1

def change_pen(event,x,y,flags,param):
    if event == cv2.EVENT_LBUTTONUP:
        return 1
def start(event,x,y,flags,param):
    if event == cv2.EVENT_LBUTTONUP:
        return 1

def extend_picture():
    pass

# pic_win = np.zeros((1024,1024,3), np.uint8)     #windows for picture
img = cv2.imread('temp.png')
pic_win = img.copy()     #windows for picture
# pic_win[:] = 255
pen_win = np.zeros((250,250,3), np.uint8)       #windows for choosing a pen

cv2.namedWindow('pen')
cv2.namedWindow('draw picture')
cv2.createTrackbar('R', 'pen', 0, 255, nothing)
cv2.createTrackbar('G', 'pen', 0, 255, nothing)
cv2.createTrackbar('B', 'pen', 0, 255, nothing)
cv2.createTrackbar('size','pen', 0, 100, nothing)
num_fig = 0
counting = 0
tp_name = 'tp0'
topo_path = help_api.make_dir(path,'data/io_data')
topo_path = help_api.make_dir(topo_path,tp_name)
wanted = 5
while True:
    cv2.imshow('pen', pen_win)
    r = cv2.getTrackbarPos('R', 'pen')
    g = cv2.getTrackbarPos('G', 'pen')
    b = cv2.getTrackbarPos('B', 'pen')
    size = cv2.getTrackbarPos('size', 'pen')

    pen_win[:] = [b,g,r]
    cv2.imshow('pen', pen_win)
    cv2.imshow('draw picture', pic_win)

    cv2.setMouseCallback('draw picture',draw_point)

    k = cv2.waitKey(1) & 0xFF
    # k =  ord('s')
    if k == 27:
        break
    if counting == wanted:
        print(counting)
        num_dots_factors2_path = help_api.make_dir(topo_path,str(counting).zfill(2))
        file0 = os.path.join(num_dots_factors2_path,str(num_fig).zfill(3)+'.png')
        num_fig +=1
        cv2.imwrite(file0,pic_win)
        pic_win = img.copy()  # windows for picture
        if num_fig == 30:
            print('start next num factors 2',counting+1)
            num_fig = 0
            wanted += 1
        counting = 0

    # if k == ord('s'):
    #     print(counting)
    #     num_dots_factors2_path = help_api.make_dir(topo_path,str(counting).zfill(2))
    #     file0 = os.path.join(num_dots_factors2_path,str(num_fig).zfill(3)+'.png')
    #     num_fig +=1
    #     cv2.imwrite(file0,pic_win)
    #     pic_win = img.copy()  # windows for picture
    #     if num_fig == 30:
    #         print('start next num factors 2',counting+1)
    #         num_fig = 0
    #     counting = 0



