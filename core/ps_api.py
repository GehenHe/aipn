import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import numpy.random as rd
default_radius = 0.25
def make_dir(pa, d):
    patht = os.path.join(pa, d)
    if not os.path.exists(patht):
        os.mkdir(patht)
    return patht

def convert_to_pixel(r):
    return (23) * r
def normal_postion(theta=None):
    pos = None
    while pos is None:
        normal = np.random.normal(loc=0, scale=112, size=1)[0]
        normal = normal/112*5
        ang = np.random.randint(low=0, high=181, size=1)[0]
        theta = np.pi * ang / 180
        t = np.array([normal * np.cos(theta), normal * np.sin(theta)])+5
        if t[0]<default_radius or t[0]>10-default_radius:
            continue
        if t[1]<default_radius or t[1]>10-default_radius:
            continue
        pos = t
    return pos