import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import numpy.random as rd

import ps_api as psa

import matplotlib
matplotlib.use('Agg')
class too_small_fig(Exception):
    pass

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
class broken_fail(Exception):
    pass


class cannot_init_poly(Exception):
    print('cannot_init_poly')


class fail_to_extend(Exception):
    print('failed to extend dots')
    # print('broken-fail-for-this-trial')


if True:
    # fig
    fig_edge = 10
    fig_min_edge = 0.3
    fig_max_edge = 9.7

    oc_dis = 0.1
    default_radius = 0.25
    default_shape = 'o'
    default_color = 'white'
    # for region
    extro_out_boundary = 0.4
    extro_in_boundary = 0.05
    # extro_intersection_dis = 2.5 * default_radius
    extro_intersection_dis = 2 * default_radius

    # for dot
    extro_object_dis = 3 * default_radius

    # extro_relate_dis = 0.2
    shift = 0.15
    # for line
    default_line_width = 0.1
    min_poi_line_dis = 1 * default_radius
    default_line_lenth = 6 * default_radius
    bound_empty = default_radius + 0.01


class line(object):
    def __init__(self, p1, p2, width=default_line_width):
        # p1 p2 is point object
        self.p1 = p1
        self.p2 = p2
        self.start_point = p1
        self.end_point = p2
        self.width = width
        # self.length = np.sqrt(np.sum(np.square(p1.pos - p2.pos)))
        self.length = np.linalg.norm(p1.array - p2.array)
        self.dir = vector(p1, p2)

    def is_too_close(self, p, dis_limit=None):
        # point center should at the dis beyond the aera of line occupy
        if dis_limit is None:
            dis_limit = min_poi_line_dis
        a = vector(self.start_point, self.end_point)
        b = vector(self.start_point, p)
        dis = abs(a.cross_dir(b) / a.norm())
        rw_com = p.r if p.r > self.width / 2 else self.width / 2
        if dis > rw_com + dis_limit:
            return False
        else:
            a = p.distance(self.p1)
            b = p.distance(self.p2)
            c = self.length
            alpha1 = (b ** 2 + c ** 2 - a ** 2) / (2 * b * c)
            alpha2 = (a ** 2 + c ** 2 - b ** 2) / (2 * a * c)
            if alpha1 < 0 or alpha2 < 0:
                return False
            else:
                return True

    def is_intersected(self, aline):
        p1 = self.start_point
        p2 = self.end_point
        p3 = aline.start_point
        p4 = aline.end_point
        if (max(p1.x, p2.x) >= min(p3.x, p4.x)  # ??1???????2???
                and max(p3.x, p4.x) >= min(p1.x, p2.x)  # ??2??????????
                and max(p1.y, p2.y) >= min(p3.y, p4.y)  # ??1??????????
                and max(p3.y, p4.y) >= min(p1.y, p2.y)):

            vline = vector(p1, p2)
            cross_cev_l = vector(p1, p3)
            cross_cev_r = vector(p1, p4)
            a1 = cross_cev_l.cross_dir(vline)
            b1 = cross_cev_r.cross_dir(vline)
            t1 = a1 * b1

            vline = vector(p3, p4)
            cross_cev_l = vector(p3, p1)
            cross_cev_r = vector(p3, p2)
            a2 = cross_cev_l.cross_dir(vline)
            b2 = cross_cev_r.cross_dir(vline)
            t2 = a2 * b2
            if t1 <= 0 and t2 <= 0:
                return 1
        return 0

    def is_intersected_with_mul(self, line_list):
        for aline in line_list:
            if self.is_intersected(aline):
                return True
        return False

    def line_plot(self, point_style=None,linestyle=None, color=None, inter=True):
        color = default_color if color is None else color
        if inter:
            x = [self.p1.x, self.p2.x]
            y = [self.p1.y, self.p2.y]
        else:
            p1 = self.p1.array
            p2 = self.p2.array
            mid = (p1 + p2) / 2
            dis1 = self.length / 2 + 0.1
            dis2 = self.length / 2 + 0.1
            p1_new = mid + dis1 * (p1 - mid)
            p2_new = mid + dis2 * (p2 - mid)
            x = [p1_new[0], p2_new[0]]
            y = [p1_new[1], p2_new[1]]
        if linestyle is None:
            plt.plot(x, y, color=color, linewidth=psa.convert_to_pixel(self.width))
        else:
            plt.plot(x, y, color=color, linewidth=psa.convert_to_pixel(self.width),linestyle=linestyle)
    def special_line_plot(self, point_style=None, color=None, length=None,linestyle=None):
        color = default_color if color is None else color
        p1 = self.p1.array
        p2 = self.p2.array
        mid = (p1 + p2) / 2
        length = self.length if length is None else length
        # dis1 = self.length / 2 + 0.1
        # dis2 = self.length / 2 + 0.1
        p1_new = mid + length/2 * (p1 - mid)
        p2_new = mid + length/2 * (p2 - mid)
        x = [p1_new[0], p2_new[0]]
        y = [p1_new[1], p2_new[1]]
        if linestyle is None:
            plt.plot(x, y, color=color, linewidth=psa.convert_to_pixel(self.width))
        else:
            plt.plot(x, y, color=color, linewidth=psa.convert_to_pixel(self.width),linestyle=linestyle)
    def whole_special_line_plot(self, length,point_dis,point_style=None, color=None,linestyle=None):
        color = default_color if color is None else color
        p1 = self.p1.array
        p2 = self.p2.array
        mid = (p1 + p2) / 2
        length = self.length if length is None else length
        # dis1 = self.length / 2 + 0.1
        # dis2 = self.length / 2 + 0.1
        p1_new = mid + length/2 * (p1 - mid)
        p2_new = mid + length/2 * (p2 - mid)
        x = [p1_new[0], p2_new[0]]
        y = [p1_new[1], p2_new[1]]
        if linestyle is None:
            plt.plot(x, y, color=color, linewidth=psa.convert_to_pixel(self.width))
        else:
            plt.plot(x, y, color=color, linewidth=psa.convert_to_pixel(self.width),linestyle=linestyle)
        pp1 = point(mid + point_dis / 2 * (p1 - mid)).point_plot()
        pp2 = point(mid + point_dis / 2 * (p2 - mid)).point_plot()

    def curve_plot(self, cr=0.1,point_style=None, color=None, length=None,linestyle=None):
        color = default_color if color is None else color
        p1 = self.p1.array
        p2 = self.p2.array
        mid = (p1 + p2) / 2
        length = self.length if length is None else length
        # dis1 = self.length / 2 + 0.1
        # dis2 = self.length / 2 + 0.1
        p1_new = mid + length/2 * (p1 - mid)
        p2_new = mid + length/2 * (p2 - mid)
        x = [p1_new[0], p2_new[0]]
        y = [p1_new[1], p2_new[1]]
        if x[1]-x[0] != 0:
            k = (y[1]-y[0])/(x[1]-x[0])
            if abs(k)>1:
                c = 'x'
            else:
                c = 'y'
        else:
            c = 'x'
        if c=='y':
            xl = np.linspace(x[0],x[1],100)
            cd = np.linspace(0,np.pi,100)
            yl = y[0] + (y[1]-y[0])*cd/np.pi+cr*np.sin(2*cd)
        else:
            yl = np.linspace(y[0], y[1], 100)
            cd = np.linspace(0, np.pi, 100)
            xl = x[0] + (x[1] - x[0]) * cd / np.pi + cr * np.sin(2 * cd)
        if linestyle is None:
            plt.plot(xl, yl, color=color, linewidth=psa.convert_to_pixel(self.width))
        else:
            plt.plot(xl, yl, color=color, linewidth=psa.convert_to_pixel(self.width),linestyle=linestyle)
    def create_line_data(self, steps_num=100):
        self.x_data = np.linspace(self.start_point.x, self.end_point.x, steps_num)
        self.y_data = np.linspace(self.start_point.y, self.end_point.y, steps_num)


class vector(object):
    def __init__(self, p1, p2):
        self.array = p2.array - p1.array
        self.dx = self.array[0]
        self.dy = self.array[1]

    def __add__(self, other):
        return self.array + other

    def __sub__(self, other):
        return self.array - other

    def __mul__(self, other):
        if type(other) == 'numpy.ndarray':
            return self.dx * other[0] + self.dy * other[1]
        elif type(other) == type(self):
            return self.dx * other.dx + self.dy * other.dy
        else:
            return self.array * other

    def cross_dir(self, vec):
        # ?????
        return self.dx * vec.dy - self.dy * vec.dx

    def norm(self):
        self.norm_value = np.sqrt(np.square(self.dx) + np.square(self.dy))
        return self.norm_value


def get_theta(a, b):
    # return theta from a to b anti-clock
    costheta = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    sintheta = np.cross(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    theta = np.arccos(costheta)
    if sintheta < 0:
        theta = 2 * np.pi - theta
    return theta


def cp_2(cp):
    return cp if cp < 4 else 4


class four_bounds_region(object):
    def __init__(self, c, r=1.5, fig_boundary=(0, 10), apply_change=None):
        self.c = self.define_c(c)
        self.r = r
        self.bound_range = fig_boundary
        self.inside_point_list = []
        self.creat_bounds()
        if apply_change is not None:
            self.apply_change(apply_change)

    def define_c(self, c):
        self.center_point = point(c)
        self.center_array = self.center_point.array
        self.c_pos = self.center_point.position
        return self.center_array

    def creat_bounds(self):
        # origional four points
        # lup = [3, 7]
        # rup = [7, 7]
        # lbp = [2, 3]
        # rbp = [5, 3]
        # bound_points = [lbp,rbp,rup,lup]
        x1 = np.linspace(7, 3, 80)
        x2 = np.linspace(3, 2, 20)
        x3 = np.linspace(2, 5, 60)
        x4 = np.linspace(5, 7, 40)
        y1 = 7 + 0.3 * np.sin((x1 - 3) / 4 * 3 * np.pi)
        y2 = 3 + np.log2(15 * x2 - 29)
        y3 = 2.9 + 0.1 * np.cos((x3 - 2) / 3 * 4 * np.pi)
        y4 = np.square(x4) - 10 * x4 + 28
        # x = np.concatenate((x1[::-1], x2[::-1], x3, x4)) - cs[0] + self.center_array[0]
        x = np.concatenate((x1, x2, x3, x4))
        # y = np.concatenate((y1[::-1], y2[::-1], y3, y4)) - cs[1] + self.center_array[1]
        y = np.concatenate((y1, y2, y3, y4))
        cs = [sum(x) / len(x), sum(y) / len(y)]
        new_x = x - cs[0] + self.center_array[0]
        new_y = y - cs[1] + self.center_array[1]
        self.bound = [new_x, new_y]
        self.x_bound_list = [x1, x2, x3, x4]
        self.x_bound_list = [t - cs[0] + self.center_array[0] for t in self.x_bound_list]
        self.y_bound_list = [y1, y2, y3, y4]
        self.y_bound_list = [t - cs[1] + self.center_array[1] for t in self.y_bound_list]

    def apply_change(self, change_paras):
        xshift, yshift, xscale, yscale = change_paras[0], change_paras[1], change_paras[2], change_paras[3]
        # self.x_bound_list = [ t[int(len(t)/2)](t-t[int(len(t)/2)])*xscale for t in self.x_bound_list]
        # self.center_array
        self.x_bound_list = [(t) * xscale for t in self.x_bound_list]
        self.y_bound_list = [(t) * yscale for t in self.y_bound_list]
        self.bound[0] = (self.bound[0]) * xscale
        self.bound[1] = (self.bound[1]) * yscale
        new_tx = sum(self.bound[0]) / len(self.bound[0])
        new_ty = sum(self.bound[1]) / len(self.bound[1])
        self.c = self.define_c(self.center_array + np.array([xshift, yshift]))
        delta_x = self.c[0] - new_tx
        delta_y = self.c[1] - new_ty
        self.x_bound_list = [t + delta_x for t in self.x_bound_list]
        self.y_bound_list = [t + delta_y for t in self.y_bound_list]
        self.bound[0] = self.bound[0] + delta_x
        self.bound[1] = self.bound[1] + delta_y

    def apply_shift_rotate(self, x, y, xshift, yshift, theta):
        new_x = x + xshift
        new_y = y + yshift
        # new_center
        # rotate_center = (new_x[int(len(new_x)/2)],new_y[int(len(new_y)/2)])
        rotate_center = (np.mean(new_x), np.mean(new_y))
        # shift to (0,0)
        tx = new_x - rotate_center[0]
        ty = new_y - rotate_center[1]
        # rotate_theta
        new_x = tx * np.cos(theta) - ty * np.sin(theta)
        new_y = tx * np.sin(theta) + ty * np.cos(theta)
        # shift to new center
        final_x = new_x + rotate_center[0]
        final_y = new_y + rotate_center[1]
        return final_x, final_y

    def get_value_from_bound(self, ax1, pax1, ax2):
        t = ax1 - pax1
        ind = []
        if t[0] == 0:
            ind.append(0)
        for i in range(1, len(ax1) - 1):
            if t[i - 1] * t[i + 1] < 0:
                ind.append(i)
            if t[i] == 0 and t[i + 1] == 0:
                print('special continue values')
        return [ax2[i] for i in ind]

    def pos_relationship(self, poi):
        y_connet_list = get_value_from_bound(self.bound[0], poi.array[0], self.bound[1])
        x_connet_list = get_value_from_bound(self.bound[1], poi.array[1], self.bound[0])
        for yc in y_connet_list:
            if abs(poi.array[1] - yc) < poi.r + extro_intersection_dis:
                return 'intersection'
        for xc in x_connet_list:
            if abs(poi.array[0] - xc) < poi.r + extro_intersection_dis:
                return 'intersection'
        k = len(y_connet_list)
        if k == 0:
            return 'outside'
        elif k == 1:
            # not intersection  outside for sure
            return 'outside'
        elif k == 2:
            tk = [x - poi.array[1] for x in y_connet_list]
            if tk[0] * tk[1] > 0:
                return 'outside'
            elif tk[0] * tk[1] < 0:
                return 'inside'
        else:
            tk = [x - poi.array[1] for x in y_connet_list]
            if len(tk) % 2 == 1:
                return 'intersection'
            elif 0 in tk:
                return 'intersection'
            else:
                neg_num = 0
                pos_num = 0
                for it in tk:
                    if it < 0:
                        neg_num += 1
                    elif it > 0:
                        pos_num += 1
                if neg_num != 0 and pos_num != 0:
                    return 'inside'
                else:
                    return 'outside'
            print('three dots for this region?imp')
            return True

    def touch__boundary_or_not(self, poi):
        return inter_or_not(self.bound, poi)

    def add_to_inside_point(self, poi):
        self.inside_point_list.append(poi)

    def broken_into_pices(self, bp_num):
        # bp_num = 1-1:3 2-2:2 3- 1:1:1 4-1:1:1
        dir_y = (self.c[1] - 5) / abs(self.c[1] - 5)
        dir_x = (self.c[0] - 5) / abs(self.c[0] - 5)
        # shift_scale = (1+3*rd.rand(1)[0])/4
        if bp_num == 1:
            shift_scale = (1 + 3 * rd.rand(1)[0]) / 4

            rev = 1 if rd.rand(1)[0] > 0.5 else 0
            rev_ang = rev * np.pi
            theta = (1 - 2 * np.random.rand(1)) * np.pi / 12
            theta = rev_ang + theta
            self.broken_bound_x = [self.x_bound_list[0].copy(), np.concatenate(self.x_bound_list[1:], -1)]
            self.broken_bound_y = [self.y_bound_list[0].copy(), np.concatenate(self.y_bound_list[1:], -1)]
            if self.c[1] > 5:
                max_delta_y = 0
                delta_y = dir_y * shift_scale * max_delta_y / 2
                delta_x = 5 - self.c[0]
                delta_x = 1.5 * delta_x + 2.5 * delta_x / abs(delta_x) if abs(delta_x) < 2 else delta_x * 2
                self.broken_bound_x[0], self.broken_bound_y[0] = self.apply_shift_rotate(
                    self.broken_bound_x[0], self.broken_bound_y[0], xshift=delta_x, yshift=delta_y,
                    theta=theta
                )
            else:
                max_delta_y = 0
                delta_y = dir_y * shift_scale * max_delta_y / 2
                delta_x = 5 - self.c[0]
                # delta_x = (delta_x+2.5)*delta_x/abs(delta_x) if abs(delta_x)<2 else delta_x*2
                delta_x = 1.5 * delta_x + 2.5 * delta_x / abs(delta_x) if abs(delta_x) < 2 else delta_x * 2
                self.broken_bound_x[1], self.broken_bound_y[1] = self.apply_shift_rotate(
                    self.broken_bound_x[1], self.broken_bound_y[1], xshift=delta_x,
                    yshift=delta_y, theta=theta
                )

        elif bp_num == 2:
            shift_scale = (1 + 2 * rd.rand(1)[0]) / 2
            self.broken_bound_x = [np.concatenate(self.x_bound_list[:2], -1), np.concatenate(self.x_bound_list[2:], -1)]
            self.broken_bound_y = [np.concatenate(self.y_bound_list[:2], -1), np.concatenate(self.y_bound_list[2:], -1)]
            theta = (1 - 2 * np.random.rand(1)) * np.pi / 15
            theta = theta
            # for part I
            delta_x = 5 - self.c[0]
            if self.c[0] < 5:
                if abs(delta_x) < 1.5:
                    # max_delta_x = min(self.broken_bound_x[0]) - self.bound_range[0]
                    delta_x = delta_x - 2
                else:
                    delta_x = 0
                theta = 0
            else:
                delta_x = dir_x * 1 + 2 * delta_x if abs(delta_x) < 1 else delta_x * 2
                theta = theta
            delta_y = 0
            self.broken_bound_x[0], self.broken_bound_y[0] = self.apply_shift_rotate(
                self.broken_bound_x[0], self.broken_bound_y[0], xshift=delta_x, yshift=delta_y,
                theta=theta
            )

            delta_x = 5 - self.c[0]
            if self.c[0] < 5:
                delta_x = dir_x * 1 + 2 * delta_x if abs(delta_x) < 1 else delta_x * 2
                theta = theta
            else:
                if abs(delta_x) < 1.5:
                    # max_delta_x = -max(self.broken_bound_x[1]) + self.bound_range[1]
                    delta_x = delta_x + 2
                else:
                    delta_x = 0
                theta = 0
            self.broken_bound_x[1], self.broken_bound_y[1] = self.apply_shift_rotate(
                self.broken_bound_x[1], self.broken_bound_y[1], xshift=delta_x, yshift=0,
                theta=theta
            )


        else:
            # four parts
            self.broken_bound_x = self.x_bound_list.copy()
            self.broken_bound_y = self.y_bound_list.copy()
            part_1_3_shift = rd.rand(1)[0] / 2
            # for part 1
            if self.c[1] > 5:
                max_delta_y = self.bound_range[1] - max(self.broken_bound_y[0])
                delta_y = dir_y * (1 + 3 * rd.rand(1)[0]) / 4 * max_delta_y / 2
                theta = (1 - 2 * np.random.rand(1)) * np.pi / 12
            else:
                delta_y = 0
                theta = 0
            delta_x = 5 - self.c[0]
            # first part does not care about delta_x
            delta_x = delta_x + part_1_3_shift * delta_x / abs(delta_x)
            self.broken_bound_x[0], self.broken_bound_y[0] = self.apply_shift_rotate(
                self.broken_bound_x[0], self.broken_bound_y[0], xshift=delta_x,
                yshift=delta_y,
                theta=theta
            )

            # part 3
            if self.c[1] < 5:
                max_delta_y = -self.bound_range[0] + min(self.broken_bound_y[2])
                delta_y = dir_y * (1 + 3 * rd.rand(1)[0]) / 4 * max_delta_y / 2
                theta = (1 - 2 * np.random.rand(1)) * np.pi / 12
            else:
                delta_y = 0
                theta = 0
            delta_x = 5 - self.c[0]
            delta_x = delta_x + part_1_3_shift * abs(delta_x) / delta_x
            self.broken_bound_x[2], self.broken_bound_y[2] = self.apply_shift_rotate(
                self.broken_bound_x[2], self.broken_bound_y[2], xshift=delta_x,
                yshift=delta_y, theta=theta
            )
            # for part 2
            delta_y = 0
            delta_x = 5 - self.c[0]
            if self.c[0] < 5:
                if abs(delta_x) < 1:
                    max_delta_x = min(self.broken_bound_x[1]) - self.bound_range[0]
                    delta_x = -1 * delta_x / abs(delta_x) * (1 + 3 * rd.rand(1)[0]) / 4 * max_delta_x / 2
                else:
                    delta_x = 0
                theta = 0
            else:
                delta_x = 1.5 * delta_x + 2 * delta_x / abs(delta_x) if abs(delta_x) < 2 else delta_x * 2
                theta = (1 - 2 * np.random.rand(1)) * np.pi / 8
            self.broken_bound_x[1], self.broken_bound_y[1] = self.apply_shift_rotate(
                self.broken_bound_x[1], self.broken_bound_y[1], xshift=delta_x, yshift=delta_y,
                theta=theta)

            # for part 4
            delta_y = 0
            delta_x = 5 - self.c[0]
            if self.c[0] > 5:
                if abs(delta_x) < 1:
                    max_delta_x = -max(self.broken_bound_x[3]) + self.bound_range[1]
                    delta_x = -1 * delta_x / abs(delta_x) * (1 + rd.rand(1)[0]) / 2 * max_delta_x / 2
                else:
                    delta_x = 0
                theta = 0
            else:
                delta_x = 1.5 * delta_x + 2 * delta_x / abs(delta_x) if abs(delta_x) < 1.5 else delta_x * 2
                theta = (1 - 2 * np.random.rand(1)) * np.pi / 8
            self.broken_bound_x[3], self.broken_bound_y[3] = self.apply_shift_rotate(
                self.broken_bound_x[3], self.broken_bound_y[3], xshift=delta_x, yshift=delta_y,
                theta=theta)

    def slightly_broken(self):
        # bp_num = 1-1:3 2-2:2 3- 1:1:1 4-1:1:1
        dir_y = (self.c[1] - 5) / abs(self.c[1] - 5)
        dir_x = (self.c[0] - 5) / abs(self.c[0] - 5)
        # shift_scale = (1+3*rd.rand(1)[0])/4
        shift_scale = (1 + 3 * rd.rand(1)[0]) / 4
        rev = 1 if rd.rand(1)[0] > 0.5 else 0
        rev_ang = rev * np.pi
        theta = (1 - 2 * np.random.rand(1)) * np.pi / 12
        theta = rev_ang + theta
        self.broken_bound_x = [self.x_bound_list[0].copy(), np.concatenate(self.x_bound_list[1:], -1)]
        self.broken_bound_y = [self.y_bound_list[0].copy(), np.concatenate(self.y_bound_list[1:], -1)]
        if self.c[1] > 5:
            max_delta_y = 0
            delta_y = dir_y * shift_scale * max_delta_y / 2
            delta_x = 5 - self.c[0]
            delta_x = 1.5 * delta_x + 2.5 * delta_x / abs(delta_x) if abs(delta_x) < 2 else delta_x * 2
            self.broken_bound_x[0], self.broken_bound_y[0] = self.apply_shift_rotate(
                self.broken_bound_x[0], self.broken_bound_y[0], xshift=delta_x, yshift=delta_y,
                theta=theta
            )
        else:
            max_delta_y = 0
            delta_y = dir_y * shift_scale * max_delta_y / 2
            delta_x = 5 - self.c[0]
            # delta_x = (delta_x+2.5)*delta_x/abs(delta_x) if abs(delta_x)<2 else delta_x*2
            delta_x = 1.5 * delta_x + 2.5 * delta_x / abs(delta_x) if abs(delta_x) < 2 else delta_x * 2
            self.broken_bound_x[1], self.broken_bound_y[1] = self.apply_shift_rotate(
                self.broken_bound_x[1], self.broken_bound_y[1], xshift=delta_x,
                yshift=delta_y, theta=theta
            )

    def is_intersection_with_pices(self, poi):
        for pix in range(len(self.broken_bound_x)):
            tag = inter_or_not([self.broken_bound_x[pix], self.broken_bound_y[pix]], poi)
            if tag:
                return True
        return False


class easy_broken_four_bounds_region(object):
    def __init__(self, c, r=1.5, fig_boundary=(0, 10), apply_change=None):
        self.c = self.define_c(c)
        self.r = r
        self.bound_range = fig_boundary
        self.inside_point_list = []
        self.creat_bounds()
        if apply_change is not None:
            self.apply_change(apply_change)

    def define_c(self, c):
        self.center_point = point(c)
        self.center_array = self.center_point.array
        self.c_pos = self.center_point.position
        return self.center_array

    def creat_bounds(self):
        # origional four points
        # lup = [3, 7]
        # rup = [7, 7]
        # lbp = [2, 3]
        # rbp = [5, 3]
        # bound_points = [lbp,rbp,rup,lup]
        x1 = np.linspace(7, 3, 80)
        x2 = np.linspace(3, 2, 20)
        x3 = np.linspace(2, 5, 60)
        x4 = np.linspace(5, 7, 40)
        y1 = 7 + 0.3 * np.sin((x1 - 3) / 4 * 3 * np.pi)
        y2 = 3 + np.log2(15 * x2 - 29)
        y3 = 2.9 + 0.1 * np.cos((x3 - 2) / 3 * 4 * np.pi)
        y4 = np.square(x4) - 10 * x4 + 28
        # x = np.concatenate((x1[::-1], x2[::-1], x3, x4)) - cs[0] + self.center_array[0]
        x = np.concatenate((x1, x2, x3, x4))
        # y = np.concatenate((y1[::-1], y2[::-1], y3, y4)) - cs[1] + self.center_array[1]
        y = np.concatenate((y1, y2, y3, y4))
        cs = [sum(x) / len(x), sum(y) / len(y)]
        new_x = x - cs[0] + self.center_array[0]
        new_y = y - cs[1] + self.center_array[1]
        self.bound = [new_x, new_y]
        self.x_bound_list = [x1, x2, x3, x4]
        self.x_bound_list = [t - cs[0] + self.center_array[0] for t in self.x_bound_list]
        self.y_bound_list = [y1, y2, y3, y4]
        self.y_bound_list = [t - cs[1] + self.center_array[1] for t in self.y_bound_list]

    def apply_change(self, change_paras):
        xshift, yshift, xscale, yscale = change_paras[0], change_paras[1], change_paras[2], change_paras[3]
        # self.x_bound_list = [ t[int(len(t)/2)](t-t[int(len(t)/2)])*xscale for t in self.x_bound_list]
        # self.center_array
        self.x_bound_list = [(t) * xscale for t in self.x_bound_list]
        self.y_bound_list = [(t) * yscale for t in self.y_bound_list]
        self.bound[0] = (self.bound[0]) * xscale
        self.bound[1] = (self.bound[1]) * yscale
        new_tx = sum(self.bound[0]) / len(self.bound[0])
        new_ty = sum(self.bound[1]) / len(self.bound[1])
        self.c = self.define_c(self.center_array + np.array([xshift, yshift]))
        delta_x = self.c[0] - new_tx
        delta_y = self.c[1] - new_ty
        self.x_bound_list = [t + delta_x for t in self.x_bound_list]
        self.y_bound_list = [t + delta_y for t in self.y_bound_list]
        self.bound[0] = self.bound[0] + delta_x
        self.bound[1] = self.bound[1] + delta_y

    def apply_shift_rotate(self, x, y, xshift, yshift, theta):
        new_x = x + xshift
        new_y = y + yshift
        # new_center
        # rotate_center = (new_x[int(len(new_x)/2)],new_y[int(len(new_y)/2)])
        rotate_center = (np.mean(new_x), np.mean(new_y))
        # shift to (0,0)
        tx = new_x - rotate_center[0]
        ty = new_y - rotate_center[1]
        # rotate_theta
        new_x = tx * np.cos(theta) - ty * np.sin(theta)
        new_y = tx * np.sin(theta) + ty * np.cos(theta)
        # shift to new center
        final_x = new_x + rotate_center[0]
        final_y = new_y + rotate_center[1]
        return final_x, final_y

    def get_value_from_bound(self, ax1, pax1, ax2):
        t = ax1 - pax1
        ind = []
        if t[0] == 0:
            ind.append(0)
        for i in range(1, len(ax1) - 1):
            if t[i - 1] * t[i + 1] < 0:
                ind.append(i)
            if t[i] == 0 and t[i + 1] == 0:
                print('special continue values')
        return [ax2[i] for i in ind]

    def pos_relationship(self, poi):
        y_connet_list = get_value_from_bound(self.bound[0], poi.array[0], self.bound[1])
        x_connet_list = get_value_from_bound(self.bound[1], poi.array[1], self.bound[0])
        for yc in y_connet_list:
            if abs(poi.array[1] - yc) < poi.r + extro_intersection_dis:
                return 'intersection'
        for xc in x_connet_list:
            if abs(poi.array[0] - xc) < poi.r + extro_intersection_dis:
                return 'intersection'
        k = len(y_connet_list)
        if k == 0:
            return 'outside'
        elif k == 1:
            # not intersection  outside for sure
            return 'outside'
        elif k == 2:
            tk = [x - poi.array[1] for x in y_connet_list]
            if tk[0] * tk[1] > 0:
                return 'outside'
            elif tk[0] * tk[1] < 0:
                return 'inside'
        else:
            tk = [x - poi.array[1] for x in y_connet_list]
            if len(tk) % 2 == 1:
                return 'intersection'
            elif 0 in tk:
                return 'intersection'
            else:
                neg_num = 0
                pos_num = 0
                for it in tk:
                    if it < 0:
                        neg_num += 1
                    elif it > 0:
                        pos_num += 1
                if neg_num != 0 and pos_num != 0:
                    return 'inside'
                else:
                    return 'outside'
            print('three dots for this region?imp')
            return True

    def touch_boundary_or_not(self, poi):
        return inter_or_not(self.bound, poi)

    def add_to_inside_point(self, poi):
        self.inside_point_list.append(poi)

    def apply_rotate(self, x, y, rotate_center, theta):
        # shift to (0,0)
        tx = x - rotate_center[0]
        ty = y - rotate_center[1]
        # rotate_theta
        new_x = tx * np.cos(theta) - ty * np.sin(theta)
        new_y = tx * np.sin(theta) + ty * np.cos(theta)
        # shift to new center
        final_x = new_x + rotate_center[0]
        final_y = new_y + rotate_center[1]
        return final_x, final_y

    def slightly_broken(self,theta = (1 + np.random.rand(1)) / 2 * np.pi / 4):
        if self.c[0] > 5:
            re_cx = self.x_bound_list[0][-1]
            re_cy = self.y_bound_list[0][-1]
            rt_c = (re_cx, re_cy)
            theta = theta
        else:
            re_cx = self.x_bound_list[0][0]
            re_cy = self.y_bound_list[0][0]
            rt_c = (re_cx, re_cy)
            theta = 0 - theta

        rt_line_x = self.x_bound_list[0].copy()
        rt_line_y = self.y_bound_list[0].copy()
        new_x, new_y = self.apply_rotate(rt_line_x, rt_line_y, rt_c, theta)
        self.broken_bound_x = [new_x, np.concatenate(self.x_bound_list[1:], -1)]
        self.broken_bound_y = [new_y, np.concatenate(self.y_bound_list[1:], -1)]

    def is_intersection_with_pices(self, poi):
        for pix in range(len(self.broken_bound_x)):
            tag = inter_or_not([self.broken_bound_x[pix], self.broken_bound_y[pix]], poi)
            if tag:
                return True
        return False

class oval(object):
    def __init__(self, c, a,b,dir, fig_boundary=(0, 10), apply_change=None):
        self.c = self.define_c(c)
        self.a = a
        self.b = b
        self.dir = dir
        self.bound_range = fig_boundary
        self.inside_point_list = []
        self.creat_bounds()
        if apply_change is not None:
            self.apply_change(apply_change)

    def define_c(self, c):
        self.center_point = point(c)
        self.center_array = self.center_point.array
        self.c_pos = self.center_point.position
        return self.center_array

    def creat_bounds(self):
        # x = acos¦Ècost - bsin¦Èsint.
        # y = acos¦Èsint + bsin¦Ècost

        theta = np.array([i/200 for i in range(201)])
        x = self.c[0] + self.a*np.cos(theta*(2*np.pi))*np.cos(self.dir) - self.b*np.sin(self.dir)*np.sin(theta*(2*np.pi))
        y = self.c[1] + self.a*np.cos(theta*(2*np.pi))*np.sin(self.dir) + self.b*np.cos(self.dir)*np.sin(theta*(2*np.pi))

        self.bound = [x, y]
        self.x_bound_list = [x]
        self.y_bound_list = [y]

    def apply_change(self, change_paras):
        xshift, yshift, xscale, yscale = change_paras[0], change_paras[1], change_paras[2], change_paras[3]
        # self.x_bound_list = [ t[int(len(t)/2)](t-t[int(len(t)/2)])*xscale for t in self.x_bound_list]
        # self.center_array
        self.x_bound_list = [(t) * xscale for t in self.x_bound_list]
        self.y_bound_list = [(t) * yscale for t in self.y_bound_list]
        self.bound[0] = (self.bound[0]) * xscale
        self.bound[1] = (self.bound[1]) * yscale
        new_tx = sum(self.bound[0]) / len(self.bound[0])
        new_ty = sum(self.bound[1]) / len(self.bound[1])
        self.c = self.define_c(self.center_array + np.array([xshift, yshift]))
        delta_x = self.c[0] - new_tx
        delta_y = self.c[1] - new_ty
        self.x_bound_list = [t + delta_x for t in self.x_bound_list]
        self.y_bound_list = [t + delta_y for t in self.y_bound_list]
        self.bound[0] = self.bound[0] + delta_x
        self.bound[1] = self.bound[1] + delta_y

    def apply_shift_rotate(self, x, y, xshift, yshift, theta):
        new_x = x + xshift
        new_y = y + yshift
        # new_center
        # rotate_center = (new_x[int(len(new_x)/2)],new_y[int(len(new_y)/2)])
        rotate_center = (np.mean(new_x), np.mean(new_y))
        # shift to (0,0)
        tx = new_x - rotate_center[0]
        ty = new_y - rotate_center[1]
        # rotate_theta
        new_x = tx * np.cos(theta) - ty * np.sin(theta)
        new_y = tx * np.sin(theta) + ty * np.cos(theta)
        # shift to new center
        final_x = new_x + rotate_center[0]
        final_y = new_y + rotate_center[1]
        return final_x, final_y

    def get_value_from_bound(self, ax1, pax1, ax2):
        t = ax1 - pax1
        ind = []
        if t[0] == 0:
            ind.append(0)
        for i in range(1, len(ax1) - 1):
            if t[i - 1] * t[i + 1] < 0:
                ind.append(i)
            if t[i] == 0 and t[i + 1] == 0:
                print('special continue values')
        return [ax2[i] for i in ind]

    def pos_relationship(self, poi):
        y_connet_list = get_value_from_bound(self.bound[0], poi.array[0], self.bound[1])
        x_connet_list = get_value_from_bound(self.bound[1], poi.array[1], self.bound[0])
        for yc in y_connet_list:
            if abs(poi.array[1] - yc) < poi.r + extro_intersection_dis:
                return 'intersection'
        for xc in x_connet_list:
            if abs(poi.array[0] - xc) < poi.r + extro_intersection_dis:
                return 'intersection'
        k = len(y_connet_list)
        if k == 0:
            return 'outside'
        elif k == 1:
            # not intersection  outside for sure
            return 'outside'
        elif k == 2:
            tk = [x - poi.array[1] for x in y_connet_list]
            if tk[0] * tk[1] > 0:
                return 'outside'
            elif tk[0] * tk[1] < 0:
                return 'inside'
        else:
            tk = [x - poi.array[1] for x in y_connet_list]
            if len(tk) % 2 == 1:
                return 'intersection'
            elif 0 in tk:
                return 'intersection'
            else:
                neg_num = 0
                pos_num = 0
                for it in tk:
                    if it < 0:
                        neg_num += 1
                    elif it > 0:
                        pos_num += 1
                if neg_num != 0 and pos_num != 0:
                    return 'inside'
                else:
                    return 'outside'
            print('three dots for this region?imp')
            return True

    def touch_boundary_or_not(self, poi):
        return inter_or_not(self.bound, poi)

    def add_to_inside_point(self, poi):
        self.inside_point_list.append(poi)

    def apply_rotate(self, x, y, rotate_center, theta):
        # shift to (0,0)
        tx = x - rotate_center[0]
        ty = y - rotate_center[1]
        # rotate_theta
        new_x = tx * np.cos(theta) - ty * np.sin(theta)
        new_y = tx * np.sin(theta) + ty * np.cos(theta)
        # shift to new center
        final_x = new_x + rotate_center[0]
        final_y = new_y + rotate_center[1]
        return final_x, final_y




def get_direction(vector):
    n = np.linalg.norm(vector)
    v = vector / n
    return v


def small_scale_random(k, small=False):
    if small:
        return (np.random.rand(1)[0] * 2 + (k - 2)) / k
    else:
        return (np.random.rand(1)[0] * 2 + (k - 1)) / k


class poly_convex_hull(object):
    def __init__(self, c, aera_size, fig_boundary=(fig_min_edge, fig_max_edge)):
        self.pos_range = fig_boundary
        self.center_point = point(c)
        self.center_array = self.center_point.array
        self.creat_bounds(c, aera_size)
        self.inside_point_list = []

    def creat_bounds(self, c, aera_size):
        self.bound_point_list = []
        # origional four points
        self.lup = point([self.pos_range[0], self.pos_range[1]])
        self.rup = point([self.pos_range[1], self.pos_range[1]])
        self.lbp = point([self.pos_range[0], self.pos_range[0]])
        self.rbp = point([self.pos_range[1], self.pos_range[0]])
        d_p = [self.lup, self.lbp, self.rbp, self.rup]
        cd_dis = [self.center_point.distance(poi) for poi in d_p]
        min_cd_dis = min(cd_dis)
        sp_id = cd_dis.index(min_cd_dis)
        dia = 2 * np.sqrt(aera_size / np.pi)
        rad = dia / 2
        if rad < 3:
            small = True
        else:
            small = False
        for try_init in range(1000):
            temp_list = []
            # start_point =d_p[sp_id]
            start_vector = d_p[sp_id].array - self.center_point.array
            r1 = min(rad, min_cd_dis) * small_scale_random(5, small)
            start_point = r1 * get_direction(start_vector) + self.center_point.array
            if not self.can_add_edge_point(start_point, temp_list): continue
            temp_list.append(start_point)
            # pp2-3
            alpha = (2 + 0.5 * np.random.rand(1)[0]) / 3 * np.pi / 2
            belta = (4 + 0.5 * np.random.rand(1)[0]) / 3 * np.pi / 2
            p_lsp2_dir = get_direction(
                rotate_point(start_point, theta=alpha, center=self.center_point) - self.center_point.array)
            pr2 = rad * small_scale_random(5, small)
            pp2 = pr2 * p_lsp2_dir + self.center_point.array
            if not self.can_add_edge_point(pp2, temp_list): continue
            temp_list.append(pp2)
            sp1 = np.sin(alpha) * r1 * pr2 / 2

            p_lsp3_dir = get_direction(
                rotate_point(start_point, theta=belta, center=self.center_point) - self.center_point.array)
            pr3 = rad * small_scale_random(5, small)
            pp3 = pr3 * p_lsp3_dir + self.center_point.array
            if not self.can_add_edge_point(pp3, temp_list): continue
            temp_list.append(pp3)
            sp2 = np.sin(belta - alpha) * pr2 * pr3 / 2

            # np_2-3
            alpha = (2 + 0.5 * np.random.rand(1)[0]) / 3 * np.pi / 2
            belta = (4 + 0.5 * np.random.rand(1)[0]) / 3 * np.pi / 2
            n_lsp2_dir = get_direction(
                rotate_point(start_point, theta=-alpha, center=self.center_point) - self.center_point.array)
            nr2 = rad * small_scale_random(5, small)
            np2 = nr2 * n_lsp2_dir + self.center_point.array
            if not self.can_add_edge_point(np2, temp_list): continue
            temp_list.append(np2)

            sn1 = np.sin(alpha) * r1 * nr2 / 2
            n_lsp3_dir = get_direction(
                rotate_point(start_point, theta=-belta, center=self.center_point) - self.center_point.array)
            nr3 = rad * small_scale_random(5, small)
            np3 = nr3 * n_lsp3_dir + self.center_point.array
            if not self.can_add_edge_point(np3, temp_list): continue
            temp_list.append(np3)
            sn2 = np.sin(belta - alpha) * nr2 * nr3 / 2

            s_left = aera_size - (sp1 + sp2 + sn1 + sn2)
            r_ep = 2 * s_left / (np.sin(np.pi - belta) * (pr3 + nr3))
            end_point_array = r_ep * get_direction(-start_vector) + self.center_point.array
            if not self.can_add_edge_point(end_point_array, temp_list): continue

            self.bound_point_list.append(point(start_point))
            self.bound_point_list.append(point(np2))
            self.bound_point_list.append(point(np3))
            self.bound_point_list.append(point(end_point_array))
            self.bound_point_list.append(point(pp3))
            self.bound_point_list.append(point(pp2))
            break
        if self.bound_point_list == []:
            raise cannot_init_poly
        else:
            self.bound_line = []
            for i in range(len(self.bound_point_list) - 1):
                self.bound_line.append(line(self.bound_point_list[i], self.bound_point_list[i + 1]))
            self.bound_line.append(line(self.bound_point_list[-1], self.bound_point_list[0]))
            self.x_bound_list = []
            self.x_bound_data = []
            self.y_bound_list = []
            self.y_bound_data = []
            for aline in self.bound_line:
                aline.create_line_data(100)
                self.x_bound_list.append(aline.x_data)
                self.y_bound_list.append(aline.y_data)
            self.x_bound_data = np.concatenate(self.x_bound_list)
            self.y_bound_data = np.concatenate(self.y_bound_list)
            self.bound = [self.x_bound_data, self.y_bound_data]

    def can_add_edge_point(self, poi, te_list, df=default_radius):
        for ip in poi:
            if ip > self.pos_range[1] or ip < self.pos_range[0]:
                return False
        for d in te_list:
            dis_off = np.linalg.norm(poi - d)
            if dis_off < extro_object_dis:
                print('dot too close')
                return False
        dis_off = np.linalg.norm(poi - self.center_point.array)
        if dis_off < df:
            return False
        return True

    def get_value_from_bound(self, ax1, pax1, ax2):
        t = ax1 - pax1
        ind = []
        if t[0] == 0:
            ind.append(0)
        for i in range(1, len(ax1) - 1):
            if t[i - 1] * t[i + 1] < 0:
                ind.append(i)
            if t[i] == 0 and t[i + 1] == 0:
                print('special continue values')
        return [ax2[i] for i in ind]

    def pos_relationship(self, poi):
        y_connet_list = get_value_from_bound(self.bound[0], poi.array[0], self.bound[1])
        x_connet_list = get_value_from_bound(self.bound[1], poi.array[1], self.bound[0])
        for yc in y_connet_list:
            if abs(poi.array[1] - yc) < poi.r + extro_intersection_dis:
                return 'intersection'
        for xc in x_connet_list:
            if abs(poi.array[0] - xc) < poi.r + extro_intersection_dis:
                return 'intersection'
        k = len(y_connet_list)
        if k == 0:
            return 'outside'
        elif k == 1:
            # not intersection  outside for sure
            return 'outside'
        elif k == 2:
            tk = [x - poi.array[1] for x in y_connet_list]
            if tk[0] * tk[1] > 0:
                return 'outside'
            elif tk[0] * tk[1] < 0:
                return 'inside'
        else:
            tk = [x - poi.array[1] for x in y_connet_list]
            if len(tk) % 2 == 1:
                return 'intersection'
            elif 0 in tk:
                return 'intersection'
            else:
                neg_num = 0
                pos_num = 0
                for it in tk:
                    if it < 0:
                        neg_num += 1
                    elif it > 0:
                        pos_num += 1
                if neg_num != 0 and pos_num != 0:
                    return 'inside'
                else:
                    return 'outside'
            return True

    def touch__boundary_or_not(self, poi):
        return inter_or_not(self.bound, poi)

    def add_to_inside_point(self, poi):
        self.inside_point_list.append(poi)


#
#
# class parallelogram(object):
#     def __init__(self, c,move_hor,dis, r=4.4, fig_boundary=(0, 10), apply_change=None):
#         self.creat_bounds(move_hor,dis)
#         self.c = self.define_c(c)
#         self.r = r
#         self.bound_range = fig_boundary
#         self.inside_point_list = []
#         self.creat_bounds()
#         if apply_change is not None:
#             self.apply_change(apply_change)
#
#     def define_c(self, c):
#         x = sum([poi.x for poi in self.bound_point_list])/4
#         y = sum([poi.y for poi in self.bound_point_list])/4
#         self.c = point([x,y])
#
#     def change_shape(self,move_hor,dis):
#         # if move_hor=1, means dis = array(x,0) delta y=0 delta x can be positive or negative
#         if move_hor:
#             self.lup = point(self.lup.array + dis)
#             self.rup = point(self.rup.array + dis)
#             self.lbp = point(self.lbp.array - dis)
#             self.rbp = point(self.rbp.array - dis)
#         else:
#             self.lup = point(self.lup.array + dis)
#             self.lbp = point(self.lbp.array + dis)
#             self.rup = point(self.rup.array - dis)
#             self.rbp = point(self.rbp.array - dis)
#
#         self.bound_point_list = [self.lup,self.lbp,self.rbp,self.rup]
#         self.bound_line = [line(self.lup,self.lbp), line(self.lbp, self.rbp),
#                            line(self.rbp, self.rup), line(self.rup, self.lup)]
#         self.x_bound_list = []
#         self.x_bound_data = []
#         self.y_bound_list = []
#         self.y_bound_data = []
#         for aline in self.bound_line:
#             aline.create_line_data(100)
#             self.x_bound_list.append(aline.x_data)
#             self.y_bound_list.append(aline.y_data)
#         self.x_bound_data = np.concatenate(self.x_bound_list)
#         self.y_bound_data = np.concatenate(self.y_bound_list)
#         self.bound = [self.x_bound_data,self.y_bound_data]
#
#     def creat_bounds(self,move_hor,dis):
#         # origional four points
#         self.lup = point([1, 9])
#         self.rup = point([9,9])
#         self.lbp = point([1,1])
#         self.rbp = point([9,1])
#         self.change_shape(move_hor,dis)
#     def apply_change(self, change_paras):
#         xshift, yshift, xscale, yscale = change_paras[0], change_paras[1], change_paras[2], change_paras[3]
#         # self.x_bound_list = [ t[int(len(t)/2)](t-t[int(len(t)/2)])*xscale for t in self.x_bound_list]
#         # self.center_array
#         self.x_bound_list = [(t) * xscale for t in self.x_bound_list]
#         self.y_bound_list = [(t) * yscale for t in self.y_bound_list]
#         self.bound[0] = (self.bound[0]) * xscale
#         self.bound[1] = (self.bound[1]) * yscale
#         new_tx = sum(self.bound[0]) / len(self.bound[0])
#         new_ty = sum(self.bound[1]) / len(self.bound[1])
#         self.c = self.define_c(self.center_array + np.array([xshift, yshift]))
#         delta_x = self.c[0] - new_tx
#         delta_y = self.c[1] - new_ty
#         self.x_bound_list = [t + delta_x for t in self.x_bound_list]
#         self.y_bound_list = [t + delta_y for t in self.y_bound_list]
#         self.bound[0] = self.bound[0] + delta_x
#         self.bound[1] = self.bound[1] + delta_y
#
#     def apply_shift_rotate(self, x, y, xshift, yshift, theta):
#         new_x = x + xshift
#         new_y = y + yshift
#         # new_center
#         # rotate_center = (new_x[int(len(new_x)/2)],new_y[int(len(new_y)/2)])
#         rotate_center = (np.mean(new_x), np.mean(new_y))
#         # shift to (0,0)
#         tx = new_x - rotate_center[0]
#         ty = new_y - rotate_center[1]
#         # rotate_theta
#         new_x = tx * np.cos(theta) - ty * np.sin(theta)
#         new_y = tx * np.sin(theta) + ty * np.cos(theta)
#         # shift to new center
#         final_x = new_x + rotate_center[0]
#         final_y = new_y + rotate_center[1]
#         return final_x, final_y
#
#     def get_value_from_bound(self, ax1, pax1, ax2):
#         t = ax1 - pax1
#         ind = []
#         if t[0] == 0:
#             ind.append(0)
#         for i in range(1, len(ax1) - 1):
#             if t[i - 1] * t[i + 1] < 0:
#                 ind.append(i)
#             if t[i] == 0 and t[i + 1] == 0:
#                 print('special continue values')
#         return [ax2[i] for i in ind]
#
#     def pos_relationship(self, poi):
#         y_connet_list = get_value_from_bound(self.bound[0], poi.array[0], self.bound[1])
#         x_connet_list = get_value_from_bound(self.bound[1], poi.array[1], self.bound[0])
#         for yc in y_connet_list:
#             if abs(poi.array[1] - yc) < poi.r + extro_intersection_dis:
#                 return 'intersection'
#         for xc in x_connet_list:
#             if abs(poi.array[0] - xc) < poi.r + extro_intersection_dis:
#                 return 'intersection'
#         k = len(y_connet_list)
#         if k == 0:
#             return 'outside'
#         elif k == 1:
#             # not intersection  outside for sure
#             return 'outside'
#         elif k == 2:
#             tk = [x - poi.array[1] for x in y_connet_list]
#             if tk[0] * tk[1] > 0:
#                 return 'outside'
#             elif tk[0] * tk[1] < 0:
#                 return 'inside'
#         else:
#             tk = [x - poi.array[1] for x in y_connet_list]
#             if len(tk) % 2 == 1:
#                 return 'intersection'
#             elif 0 in tk:
#                 return 'intersection'
#             else:
#                 neg_num = 0
#                 pos_num = 0
#                 for it in tk:
#                     if it < 0:
#                         neg_num += 1
#                     elif it > 0:
#                         pos_num += 1
#                 if neg_num != 0 and pos_num != 0:
#                     return 'inside'
#                 else:
#                     return 'outside'
#             print('three dots for this region?imp')
#             return True
#
#     def touch__boundary_or_not(self, poi):
#         return inter_or_not(self.bound, poi)
#
#     def add_to_inside_point(self, poi):
#         self.inside_point_list.append(poi)

def get_value_from_bound(ax1, pax1, ax2):
    t = ax1 - pax1
    ind = []
    if t[0] == 0:
        ind.append(0)
    for i in range(1, len(ax1) - 1):
        if t[i - 1] * t[i] < 0:
            if abs(t[i - 1]) < abs(t[i]):
                if i - 1 not in ind:
                    ind.append(i - 1)
            else:
                if i not in ind:
                    ind.append(i)
        if t[i] == 0 and t[i + 1] == 0:
            print('special continue values')
    return [ax2[i] for i in ind]


def inter_or_not(bound_xy, poi):
    # return True if interconnect
    # extro enter dis
    y_connet_list = get_value_from_bound(bound_xy[0], poi.array[0], bound_xy[1])
    x_connet_list = get_value_from_bound(bound_xy[1], poi.array[1], bound_xy[0])
    for yc in y_connet_list:
        if abs(poi.array[1] - yc) < poi.r + extro_intersection_dis:
            return True
    for xc in x_connet_list:
        if abs(poi.array[0] - xc) < poi.r + extro_intersection_dis:
            return True
    if np.linalg.norm(poi.array - np.array([bound_xy[0][0], bound_xy[1][0]])) < poi.r + extro_intersection_dis:
        return True
    if np.linalg.norm(poi.array - np.array([bound_xy[0][-1], bound_xy[1][-1]])) < poi.r + extro_intersection_dis:
        return True
    return False


def rotate_point(poi, theta=None, center=None):
    # input an array or a list, or a point. return an array
    if center is None:
        x2 = 0
        y2 = 0
    else:
        if isinstance(center, point):
            x2 = center.x
            y2 = center.y
        else:
            x2 = center[0]
            y2 = center[1]
    if theta is None:
        theta = np.pi * np.random.rand(1)
    if isinstance(poi, point):
        x1 = poi.x
        y1 = poi.y
    else:
        x1 = poi[0]
        y1 = poi[1]
    x = (x1 - x2) * np.cos(theta) - (y1 - y2) * np.sin(theta) + x2
    y = (y1 - y2) * np.cos(theta) + (x1 - x2) * np.sin(theta) + y2
    return np.array((x, y))


class point(object):
    def __init__(self, p, radius=default_radius, shape=default_shape, color=default_color):
        # p is (x,y) or [x,y]
        # p = [int(p[0]),int(p[1])]
        self.array = np.array(p)
        self.position = (p[0], p[1])
        self.x = self.array[0]
        self.y = self.array[1]
        self.r = radius
        self.shape = shape
        self.color = color
        # self.size = np.pi* np.square(psa.convert_to_pixel(self.r))
        self.size = np.square(2 * psa.convert_to_pixel(self.r))

    def __add__(self, other):
        return self.array + other

    def add_to_new(self, other):
        return point(self + other)

    def distance(self, p):
        return np.linalg.norm(self.array - p.array)
        # return vector(self, p).norm()

    def point_plot(self, size=None, color=None, shape=None):
        size_p = self.size if size is None else size
        color = self.color if color is None else color
        shape = self.shape if shape is None else shape
        plt.scatter(self.x, self.y, color=color, s=size_p, marker=shape)

        # plt.scatter(self.x,self.y,c=self.color, s=size_p, marker=self.shape,edgecolors='r')


class item(point):
    def __init__(self, p, size, radius=default_radius, shape=default_shape, color=default_color):
        super().__init__(p, radius, shape, color)
        self.size = size


def produce_pos_for_dot(shift_center_dis_ratio=1.0):
    rp = 1 - 2 * np.random.rand(2)
    rp = np.array([5, 5]) + shift_center_dis_ratio * (5 - bound_empty) * rp
    return rp


def produce_pos_for_line_dot():
    rp = 1 - 2 * np.random.rand(2)
    r = (1 + 3 * np.random.rand(1)) / 4
    rp = np.array([5, 5]) + (r * 3.5) * rp
    return rp


class graph(object):
    def __init__(self, ):
        # np.random.seed(seed=seed)
        self.fig_size = [fig_edge, fig_edge]
        self.max_boundary = fig_max_edge
        self.min_boundary = fig_min_edge
        # about line
        self.line_list = []
        self.line_dots = []
        # about dots
        self.common_dots = []
        self.item_list = []
        # about
        self.pairs_list = []
        self.inside_dots = []
        self.outside_dots = []
        self.region_list = []
        self.dot_pair_num = 0
        self.dot_avg_distance = 0
        self.oc_dots = []
        self.oc_paired = []
        self.graph_pair_length = default_line_lenth
        self.min_cost = None
        self.all_pair_dots = []
        self.para_line_list = []
    def add_region(self, r):
        self.region_list.append(r)

    def can_add_broken_dots(self, poi,bk_cp='bk'):
        for it in [poi.x, poi.y]:
            if it < self.min_boundary or it > self.max_boundary:
                return False
        if bk_cp == 'bk':
            for reg in self.region_list:
                if reg.is_intersection_with_pices(poi):
                    return False
        else:
            for reg in self.region_list:
                if reg.touch_boundary_or_not(poi):
                    return False
        for do in self.outside_dots:
            dis = poi.distance(do)
            if dis < do.r + poi.r + extro_object_dis:
                return False
        for do in self.inside_dots:
            # inside dots are still in
            dis = poi.distance(do)
            if dis < do.r + poi.r + extro_object_dis:
                return False
        return True

    # def add_region_broken_dots(self, num, broken_pices):
    #     # only use for once
    #     self.region_broken_dots = []
    #     for reg in self.region_list:
    #         reg.broken_into_pices(broken_pices)
    #     loop_num = 0
    #     k = num
    #     while k != 0:
    #         loop_num += 1
    #         # 0.2-9.8
    #         temp_c_array = 10 * np.random.rand(2)
    #         temp_dot = point(temp_c_array)
    #         if self.can_add_broken_dots(temp_dot):
    #             self.region_broken_dots.append(temp_dot)
    #             k = k - 1
    #         if k > 1000000:
    #             print('hard to find enough position to place dot')
    #             raise too_small_fig

    def slight_broken_reg_and_add_dots(self,theta):
        for reg in self.region_list:
            reg.slightly_broken(theta=theta)

    def add_out_region_dots_for_slight_broken_reg(self, num):
        loop_num = 0
        k = num
        while k != 0:
            loop_num += 1
            temp_c_array = 10 * np.random.rand(2)
            temp_dot = point(temp_c_array)
            if self.can_add_point(temp_dot):
                tag = True
                # produce outside dot
                for reg in self.region_list:
                    if reg.pos_relationship(temp_dot) != 'outside':
                        tag = False
                if not self.can_add_broken_dots(temp_dot,bk_cp='bk'):
                    tag = False
                if tag:
                    self.item_list.append(temp_dot)
                    self.outside_dots.append(temp_dot)
                    k = k - 1
            if k > 1000000:
                print('hard to find enough position to place dot')
                raise too_small_fig
    def add_out_region_dots_for_complete_reg(self, num):
        loop_num = 0
        k = num
        while k != 0:
            loop_num += 1
            temp_c_array = 10 * np.random.rand(2)
            temp_dot = point(temp_c_array)
            if self.can_add_point(temp_dot):
                tag = True
                # produce outside dot
                for reg in self.region_list:
                    if reg.pos_relationship(temp_dot) != 'outside':
                        tag = False
                if not self.can_add_broken_dots(temp_dot, bk_cp='cp'):
                    tag = False
                if tag:
                    self.item_list.append(temp_dot)
                    self.outside_dots.append(temp_dot)
                    k = k - 1
            if k > 1000000:
                print('hard to find enough position to place dot')
                raise too_small_fig
    def add_out_region_dots_for_bk_cp_condition(self, num):
        loop_num = 0
        k = num
        while k != 0:
            loop_num += 1
            temp_c_array = 10 * np.random.rand(2)
            temp_dot = point(temp_c_array)
            if self.can_add_point(temp_dot):
                tag = True
                # produce outside dot
                for reg in self.region_list:
                    if reg.pos_relationship(temp_dot) != 'outside':
                        tag = False
                if not self.can_add_broken_dots(temp_dot,bk_cp='bk'):
                    tag = False
                if tag:
                    self.item_list.append(temp_dot)
                    self.outside_dots.append(temp_dot)
                    k = k - 1
            if k > 1000000:
                print('hard to find enough position to place dot')
                raise too_small_fig
    def add_out_region_pairs_for_bk_cp_condition(self,pair_num,far_dis=default_radius*3, attemp_num=1000000):
        self.graph_pair_length = far_dis
        line_id = 1
        while line_id <= pair_num:
            # need how many paired dots
            start_point = None
            try_sp = 0
            while start_point == None:
                print('init_start_point_for_line:', line_id)
                temp_start_poi = point(normal_postion())
                if self.can_add_point(temp_start_poi):
                    tag = True
                    # produce outside dot
                    for reg in self.region_list:
                        if reg.pos_relationship(temp_start_poi) != 'outside':
                            tag = False
                    if not self.can_add_broken_dots(temp_start_poi, bk_cp='bk'):
                        tag = False
                    if tag:
                        end_point = None
                        try_ep = 0
                        while end_point == None:
                            try_ep += 1
                            s_to_e_vector = self.shift_direction()
                            temp_end_point_pos = temp_start_poi.array + s_to_e_vector * self.graph_pair_length
                            temp_end_point = point(temp_end_point_pos)

                            if self.can_add_point(temp_end_point):
                                temp_line = line(temp_start_poi, temp_end_point)
                                if not temp_line.is_intersected_with_mul(self.line_list):
                                    if self.can_add_line(temp_line):
                                        start_point = temp_start_poi
                                        end_point = temp_end_point
                                        self.item_list.append(start_point)
                                        self.item_list.append(end_point)
                                        self.line_dots.append((start_point, end_point))
                                        self.line_list.append(temp_line)
                                        print('line_find', line_id)
                                        break
                            if try_ep > attemp_num:
                                break
                try_sp += 1
                if try_sp > attemp_num:
                    raise too_small_fig
            line_id += 1

    def add_in_region_dots_for_slight_broken_reg(self, num):
        loop_num = 0
        for reg in self.region_list:
            k = num
            while k != 0:
                loop_num += 1
                reg_center = reg.center_array
                dis = reg.r * np.random.random(1)  # random dis of 0-1 r
                theta = np.random.random(1) * 2 * np.pi
                new_center = dis * np.array([np.cos(theta[0]), np.sin(theta[0])]) + reg_center  # array
                # new_center = np.array((5,5))  # array
                temp_dot = point(new_center)
                if self.can_add_point(temp_dot):
                    # produce outside dot
                    if reg.pos_relationship(temp_dot) == 'inside':
                        if self.can_add_broken_dots(temp_dot,bk_cp='cp'):
                            self.item_list.append(temp_dot)
                            self.inside_dots.append(temp_dot)
                            reg.add_to_inside_point(temp_dot)
                            k = k - 1
                if loop_num > 10000:
                    print('hard to find enough position to place dot')
                    raise too_small_fig

    def add_inside_oval_dots_for_region(self,reg,):
        loop_num = 0
        tag = True
        while tag:
            loop_num += 1
            reg_center = reg.center_array
            theta = np.random.random(1) * np.pi/6
            dx =  reg.a * np.cos(theta ) * np.cos(reg.dir) - reg.b * np.sin(reg.dir) * np.sin(theta )
            x = reg.c[0] + (np.random.rand(1)+0.5)/2 * dx
            dy = reg.a * np.cos(theta ) * np.sin(reg.dir) + reg.b * np.cos(reg.dir) * np.sin(theta )
            y = reg.c[1] + (np.random.rand(1)+0.5)/2 * dy

            new_center = np.array((x[0],y[0]))  # array
            # new_center = np.array((5,5))  # array
            d1 = point(new_center)
            if self.can_add_point(d1):
                # produce outside dot
                if reg.pos_relationship(d1) == 'inside':
                    second_dot = True
                    l2count = 0
                    while second_dot:
                        theta2 = theta + np.pi
                        dx = reg.a * np.cos(theta2) * np.cos(reg.dir) - reg.b * np.sin(reg.dir) * np.sin(theta2)
                        x = reg.c[0] + (np.random.rand(1) + 0.5) / 2 * dx
                        dy = reg.a * np.cos(theta2) * np.sin(reg.dir) + reg.b * np.cos(reg.dir) * np.sin(theta2)
                        y = reg.c[1] + (np.random.rand(1) + 0.5) / 2 * dy
                        new_center = np.array((x[0], y[0]))
                        d2 = point(new_center)
                        dis = d1.distance(d2)
                        if dis > d2.r + d2.r + extro_object_dis:
                            if self.can_add_point(d2):
                                # produce outside dot
                                if reg.pos_relationship(d2) == 'inside':
                                    tag = False
                                    break
                        l2count+=0
                        if l2count>50:
                            break
            if loop_num > 1000:
                print('hard to find enough position to place dot')
                raise too_small_fig
        self.item_list.append(d1)
        self.inside_dots.append(d1)
        reg.add_to_inside_point(d1)
        self.item_list.append(d2)
        self.inside_dots.append(d2)
        reg.add_to_inside_point(d2)

    def clear_all_dots(self):
        self.item_list = []
        self.outside_dots = []
        self.inside_dots = []
    def clear_outside_dots(self):
        self.item_list = []
        self.outside_dots = []
        for dot in self.inside_dots:
            self.item_list.append(dot)

    def add_out_region_dots(self, num):
        loop_num = 0
        k = num
        while k != 0:
            loop_num += 1
            temp_c_array = 10 * np.random.rand(2)
            temp_dot = point(temp_c_array)
            if self.can_add_point(temp_dot):
                tag = True
                # produce outside dot
                for reg in self.region_list:
                    if reg.pos_relationship(temp_dot) != 'outside':
                        tag = False
                if tag:
                    self.item_list.append(temp_dot)
                    self.outside_dots.append(temp_dot)
                    k = k - 1
            if k > 1000000:
                print('hard to find enough position to place dot')
                raise too_small_fig

    def add_in_region_dots(self, num):
        loop_num = 0
        for reg in self.region_list:
            k = num
            while k != 0:
                loop_num += 1
                reg_center = reg.center_array
                dis = reg.r * np.random.random(1)  # random dis of 0-1 r
                theta = np.random.random(1) * 2 * np.pi
                new_center = dis * np.array([np.cos(theta[0]), np.sin(theta[0])]) + reg_center  # array
                # new_center = np.array((5,5))  # array
                temp_dot = point(new_center)
                if self.can_add_point(temp_dot):
                    # produce outside dot
                    if reg.pos_relationship(temp_dot) == 'inside':
                        self.item_list.append(temp_dot)
                        self.inside_dots.append(temp_dot)
                        reg.add_to_inside_point(temp_dot)
                        k = k - 1
            if loop_num > 10000:
                print('hard to find enough position to place dot')
                raise too_small_fig

    def add_convex_hull_reg(self, reg):
        self.region_list.append(reg)
        self.item_list.extend(reg.bound_point_list)

    def add_in_convex_hull_dots(self, num):
        self.grid_on()
        pos_list = self.pos_list.copy()
        loop_num = 0
        reg = self.region_list[0]
        k = num
        np.random.shuffle(pos_list)
        lp = len(pos_list)
        while k != 0:
            pos = pos_list[loop_num]
            temp_dot = point(pos)
            if self.can_add_point(temp_dot):
                # produce outside dot
                if reg.pos_relationship(temp_dot) == 'inside':
                    self.item_list.append(temp_dot)
                    self.inside_dots.append(temp_dot)
                    reg.add_to_inside_point(temp_dot)
                    k = k - 1
            loop_num += 1
            if loop_num == lp:
                print('hard to find enough position to place dot')
                # init_fig()
                # for d in self.item_list:
                #     d.point_plot()
                # print(len(self.item_list))
                # plt.show()
                raise too_small_fig
        # print('stop')

    def add_dots(self, num, radius_list=None, shape_list=None):
        if radius_list is None:
            size = [default_radius] * num
            radius_list = np.array(size)
        elif len(radius_list) == 1:
            radius_list = radius_list * num
        if shape_list is None:
            shape = ['o']
            shape_list = shape * num
        # radius_list = sorted(radius_list, reverse=True)
        loop_num = 0
        k = num
        while k != 0:
            loop_num += 1
            temp_c_array = produce_pos_for_dot()
            temp_dot = point(temp_c_array, radius=radius_list[num - k], shape=shape_list[num - k])
            if self.can_add_point(temp_dot):
                self.item_list.append(temp_dot)
                self.common_dots.append(temp_dot)
                k = k - 1
            if loop_num % 100000 == 0:
                ln = int(loop_num / 100000)
                print(ln, '-hk-trying')
                if ln > 100:
                    print('hard to find enough position to place dot')
                    raise too_small_fig

    def shift_direction(self):
        theta = 2 * np.random.random() * np.pi
        return np.array([np.cos(theta), np.sin(theta)])

    def add_lines(self, num, line_length=default_line_lenth, attemp_num=1000000):
        line_id = 1
        while line_id <= num:
            start_point = None
            try_sp = 0
            while start_point == None:
                # print('init_start_point_for_line:', line_id)
                temp_start_poi = point(produce_pos_for_line_dot())
                if self.can_add_point(temp_start_poi):
                    end_point = None
                    try_ep = 0
                    while end_point == None:
                        try_ep += 1
                        s_to_e_vector = self.shift_direction()
                        temp_end_point_pos = temp_start_poi.array + s_to_e_vector * line_length
                        temp_end_point = point(temp_end_point_pos)
                        if self.can_add_point(temp_end_point):
                            temp_line = line(temp_start_poi, temp_end_point)

                            if not temp_line.is_intersected_with_mul(self.line_list):
                                if self.can_add_line(temp_line):
                                    start_point = temp_start_poi
                                    end_point = temp_end_point
                                    self.item_list.append(start_point)
                                    self.item_list.append(end_point)
                                    self.line_dots.append((start_point, end_point))
                                    self.line_list.append(temp_line)
                                    print('line_find', line_id)
                                    break
                        if try_ep > attemp_num:
                            break
                try_sp += 1
                if try_sp > attemp_num:
                    raise too_small_fig
            line_id += 1
    def add_para_lines(self, num, line_length=default_line_lenth, attemp_num=1000000):
        line_id = 1
        while line_id <= num:
            start_point = None
            try_sp = 0
            while start_point == None:
                # print('init_start_point_for_line:', line_id)
                temp_start_poi = point(produce_pos_for_line_dot())
                if self.can_add_point(temp_start_poi):
                    end_point = None
                    try_ep = 0
                    while end_point == None:
                        try_ep += 1
                        s_to_e_vector = self.shift_direction()
                        temp_end_point_pos = temp_start_poi.array + s_to_e_vector * line_length
                        temp_end_point = point(temp_end_point_pos)
                        if self.can_add_point(temp_end_point):
                            temp_line = line(temp_start_poi, temp_end_point)

                            if not temp_line.is_intersected_with_mul(self.line_list):
                                if self.can_add_line(temp_line):
                                    para = self.add_para(temp_line)
                                    if para is not False:
                                        start_point = temp_start_poi
                                        end_point = temp_end_point
                                        self.item_list.append(start_point)
                                        self.item_list.append(end_point)
                                        self.line_dots.append((start_point, end_point))
                                        self.line_list.append(temp_line)
                                        self.item_list.append(para.p1)
                                        self.item_list.append(para.p2)
                                        self.line_dots.append((para.p1, para.p2))
                                        self.line_list.append(para)
                                        self.para_line_list.append((temp_line,para))
                                        print('line_find', line_id)
                                        break
                        if try_ep > attemp_num:
                            break
                try_sp += 1
                if try_sp > attemp_num:
                    raise too_small_fig
            line_id += 1
    def add_para(self,temp_line):
        ldir = temp_line.dir
        fdir = np.array((1,-ldir.dx/ldir.dy))
        fdir = fdir/np.linalg.norm(fdir)
        for direc in [1,-1]:
            fdir = fdir*direc
            np1 = point(temp_line.p1.array + fdir)
            np2 = point(temp_line.p2.array + fdir)
            if self.can_add_point(np1) and self.can_add_point(np2):
                ntl = line(np1,np2)
                if not ntl.is_intersected_with_mul(self.line_list):
                    if self.can_add_line(ntl):
                        return ntl
        return False


        dirs = []

        pass
    def add_lines_paired(self, pair_num, pair_distance_list=None, attemp_num=1000000):
        self.graph_pair_length = max(pair_distance_list)
        line_id = 1
        while line_id <= pair_num:
            start_point = None
            try_sp = 0
            while start_point == None:
                print('init_start_point_for_line:', line_id)
                temp_start_poi = point(produce_pos_for_line_dot())
                if self.can_add_far_dot(temp_start_poi):
                    end_point = None
                    try_ep = 0
                    while end_point == None:
                        try_ep += 1
                        s_to_e_vector = self.shift_direction()
                        temp_end_point_pos = temp_start_poi.array + s_to_e_vector * self.graph_pair_length
                        temp_end_point = point(temp_end_point_pos)
                        if self.can_add_far_dot(temp_end_point):
                            temp_line = line(temp_start_poi, temp_end_point)
                            if not temp_line.is_intersected_with_mul(self.line_list):
                                if self.can_add_line(temp_line):
                                    start_point = temp_start_poi
                                    end_point = temp_end_point
                                    self.item_list.append(start_point)
                                    self.item_list.append(end_point)
                                    self.line_dots.append((start_point, end_point))
                                    self.line_list.append(temp_line)
                                    print('line_find', line_id)
                                    break
                        if try_ep > attemp_num[-1]:
                            break
                try_sp += 1
                if try_sp > attemp_num:
                    raise too_small_fig
            line_id += 1

    def add_non_pair_dot(self, num, radius_list=None, shape_list=None, return_pos=False):
        pos_list = []
        self.grid_on()
        pos_list = self.pos_list.copy()
        np.random.shuffle(pos_list)
        if radius_list is None:
            size = [default_radius] * num
            radius_list = np.array(size)
        elif len(radius_list) == 1:
            radius_list = radius_list * num
        if shape_list is None:
            shape = ['o']
            shape_list = shape * num
        # radius_list = sorted(radius_list, reverse=True)
        loop_num = -1
        k = num
        while k != 0:
            loop_num += 1
            temp_c_array = pos_list[loop_num]
            temp_dot = point(temp_c_array, radius=radius_list[num - k], shape=shape_list[num - k])
            if self.can_add_far_dot(temp_dot):
                self.item_list.append(temp_dot)
                self.common_dots.append(temp_dot)
                pos_list.append(temp_c_array)
                k = k - 1
        if return_pos:
            return pos_list

    def add_in_ch_paired(self, pair_num, pair_distance_list=None, attemp_num=1000000):
        reg = self.region_list[0]
        pos_list = self.grid_on(reg.center_array)

        try_sp = 0
        np.random.shuffle(pos_list)
        lp = len(pos_list)
        self.graph_pair_length = max(pair_distance_list)
        line_id = 1
        while line_id <= pair_num:
            start_point = None
            while start_point == None:
                print('init_start_point_for_line:', line_id)
                temp_start_poi = point(pos_list[try_sp])
                if reg.pos_relationship(temp_start_poi) == 'inside':
                    if self.can_add_far_dot(temp_start_poi):
                        end_point = None
                        try_ep = 0
                        while end_point == None:
                            try_ep += 1
                            s_to_e_vector = self.shift_direction()
                            temp_end_point_pos = temp_start_poi.array + s_to_e_vector * self.graph_pair_length
                            temp_end_point = point(temp_end_point_pos)
                            if reg.pos_relationship(temp_end_point) == 'inside':
                                if self.can_add_far_dot(temp_end_point):
                                    temp_line = line(temp_start_poi, temp_end_point)
                                    if not temp_line.is_intersected_with_mul(self.line_list):
                                        if self.can_add_line(temp_line):
                                            start_point = temp_start_poi
                                            end_point = temp_end_point
                                            self.item_list.append(start_point)
                                            self.item_list.append(end_point)
                                            self.line_dots.append((start_point, end_point))
                                            self.line_list.append(temp_line)
                                            self.all_pair_dots.append(start_point)
                                            self.all_pair_dots.append(end_point)
                                            print('line_find', line_id)
                                            break
                            if try_ep > attemp_num:
                                break
                try_sp += 1
                if try_sp == lp:
                    raise too_small_fig
            line_id += 1

    def add_in_ch_non_pair(self, num, radius_list=None, shape_list=None):
        pos_list = self.pos_list.copy()
        np.random.shuffle(pos_list)
        reg = self.region_list[0]
        lp = len(pos_list)
        if radius_list is None:
            size = [default_radius] * num
            radius_list = np.array(size)
        elif len(radius_list) == 1:
            radius_list = radius_list * num
        if shape_list is None:
            shape = ['o']
            shape_list = shape * num
        # radius_list = sorted(radius_list, reverse=True)
        loop_num = 0
        k = num
        while k != 0:
            temp_c_array = pos_list[loop_num]
            temp_dot = point(temp_c_array, radius=radius_list[num - k], shape=shape_list[num - k])
            if reg.pos_relationship(temp_dot) == 'inside':
                if self.can_add_far_dot(temp_dot):
                    self.item_list.append(temp_dot)
                    self.common_dots.append(temp_dot)
                    k = k - 1
            loop_num += 1
            if loop_num == lp:
                print('hard to find enough position to place dot')
                raise too_small_fig

    def can_add_line(self, line, dis_limit=0):
        for poi in self.item_list:
            if line.is_too_close(poi, dis_limit):
                return False
        return True

    def can_add_far_dot(self, poi):
        for it in [poi.x, poi.y]:
            if it < self.min_boundary or it > self.max_boundary:
                return False
        for item in self.item_list:
            dis = poi.distance(item)
            if dis < item.r + poi.r + extro_object_dis:
                return False
        for aline in self.line_list:
            # only judge from poi to line dis in line range.
            if aline.is_too_close(poi, dis_limit=self.graph_pair_length):
                return False

        for pair in self.line_dots:
            for dot in pair:
                dis = poi.distance(dot)
                # judge_dis = poi.r+dot.r if poi.r+dot.r > self.graph_pair_length else self.graph_pair_length
                # if dis < extro_object_dis + judge_dis:
                if dis < extro_object_dis + poi.r + dot.r:
                    return False
        return True

    def can_add_point(self, poi):
        for it in [poi.x, poi.y]:
            if it < self.min_boundary or it > self.max_boundary:
                return False
        for item in self.item_list:
            dis = poi.distance(item)
            if dis < item.r + poi.r + extro_object_dis:
                return False
        for aline in self.line_list:
            if aline.is_too_close(poi):
                return False
        return True

    def grid_on(self, near_ct_grid=None):
        x_grid = np.linspace(self.min_boundary, self.max_boundary, 224)
        np.random.shuffle(x_grid)
        y_grid = np.linspace(self.min_boundary, self.max_boundary, 224)
        np.random.shuffle(y_grid)
        self.pos_list = []
        for i in range(len(x_grid)):
            self.pos_list.extend([(x_grid[i], y) for y in y_grid])
        if near_ct_grid is not None:
            xc = near_ct_grid[0]
            yc = near_ct_grid[1]
            if xc > 5:
                x_grid = np.linspace(xc - 3, xc + 25, 140)
            else:
                x_grid = np.linspace(xc - 2, xc + 3, 140)
            if yc > 5:
                y_grid = np.linspace(yc - 3, yc + 2, 140)
            else:
                y_grid = np.linspace(yc - 2, yc + 3, 140)
            np.random.shuffle(x_grid)
            np.random.shuffle(y_grid)
            pos_list = []
            for i in range(len(x_grid)):
                pos_list.extend([(x_grid[i], y) for y in y_grid])

            return pos_list

    def can_add_avg_dis_point(self, poi, dis_range):
        for it in [poi.x, poi.y]:
            if it < self.min_boundary or it > self.max_boundary:
                return False
        new_add_num = len(self.item_list) + self.dot_pair_num
        if new_add_num == 0:
            return True
        else:
            total_dis = self.dot_pair_num * self.dot_avg_distance
            for item in self.item_list:
                dis = poi.distance(item)
                # extro_object_dis=0
                if dis < item.r + poi.r + extro_object_dis:
                    return False
                else:
                    total_dis += dis
            new_avg_dis = total_dis / new_add_num
            if new_avg_dis >= dis_range[0] and new_avg_dis <= dis_range[1]:
                self.dot_pair_num += len(self.item_list)
                self.dot_avg_distance = new_avg_dis
                return True
            else:
                return False

    def add_avg_dis_point(self, num, dis_range, radius_list=None, shape_list=None):
        self.grid_on()
        pos_list = self.pos_list.copy()
        if radius_list is None:
            size = [default_radius] * num
            radius_list = np.array(size)
        elif len(radius_list) == 1:
            radius_list = radius_list * num
        if shape_list is None:
            shape = ['o']
            shape_list = shape * num
        # radius_list = sorted(radius_list, reverse=True)
        k = num
        while k != 0:
            # loop_num+=1
            np.random.shuffle(pos_list)
            use_pos = 0
            while True:
                temp_c = pos_list[use_pos]
                temp_dot = point(temp_c, radius=radius_list[num - k], shape=shape_list[num - k])
                # if self.can_add_point(temp_dot):
                if self.can_add_avg_dis_point(temp_dot, dis_range):
                    self.item_list.append(temp_dot)
                    self.common_dots.append(temp_dot)
                    k = k - 1
                    break
                else:
                    use_pos += 1
                    if use_pos == 10000:
                        print('reach-highest-num:', num - k)
                        raise too_small_fig

    def add_an_avg_dis_point(self, num, dis_range, radius_list=None, shape_list=None):
        # need to activate grid first
        pos_list = self.pos_list.copy()
        if radius_list is None:
            size = [default_radius] * num
            radius_list = np.array(size)
        elif len(radius_list) == 1:
            radius_list = radius_list * num
        if shape_list is None:
            shape = ['o']
            shape_list = shape * num
        # radius_list = sorted(radius_list, reverse=True)
        k = num
        while k != 0:
            # loop_num+=1
            np.random.shuffle(pos_list)
            use_pos = 0
            while True:
                temp_c = pos_list[use_pos]
                temp_dot = point(temp_c, radius=radius_list[num - k], shape=shape_list[num - k])
                # if self.can_add_point(temp_dot):
                if self.can_add_avg_dis_point(temp_dot, dis_range):
                    self.item_list.append(temp_dot)
                    self.common_dots.append(temp_dot)
                    k = k - 1
                    break
                else:
                    use_pos += 1
                    if use_pos == 10000:
                        print('reach-highest-num:', num - k)
                        raise too_small_fig

    def can_add_oc_point(self, poi):
        for it in [poi.x, poi.y]:
            if it < self.min_boundary or it > self.max_boundary:
                return False
        for item in self.oc_dots:
            dis = poi.distance(item)
            if dis < oc_dis:
                return False
        # for aline in self.line_list:
        #     if aline.is_too_close(poi):
        #         return False
        return True

    def add_oc_dots(self, num, oc_distance):
        oc_ext = []
        anti_or_not = [1, -1]
        if num < 2:
            return False
        else:
            temp_c_array = produce_pos_for_dot(shift_center_dis_ratio=np.random.rand(1) * 0.5)
            theta = np.random.rand(1) * np.pi * 2
            c1 = temp_c_array + oc_distance * np.array([np.cos(theta)[0], np.sin(theta)[0]])
            c2 = temp_c_array + oc_distance * np.array([np.cos(theta + np.pi)[0], np.sin(theta + np.pi)[0]])
            tc1 = point(c1)
            tc2 = point(c2)
            if self.can_add_oc_point(tc1) and self.can_add_oc_point(tc2):
                self.oc_dots.append(tc1)
                self.oc_dots.append(tc2)
                num = num - 2
                oc_ext.append((tc1, tc2))
            else:
                print('wrong init')
        # if radius_list is None:
        #     size = [default_radius] * num
        #     radius_list = np.array(size)
        # elif len(radius_list) == 1:
        #     radius_list = radius_list*num
        # if shape_list is None:
        #     shape = ['o']
        #     shape_list = shape * num
        # radius_list = sorted(radius_list, reverse=True)
        k = num
        while k != 0:
            # loop_num += 1
            np.random.shuffle(oc_ext)
            new_oc_dot = False
            for rot_line in oc_ext:
                np.random.shuffle(anti_or_not)
                for at_or_not in anti_or_not:
                    th_rt = at_or_not * np.pi / 3
                    temp_c = rotate_point(rot_line[0], th_rt, rot_line[1])
                    temp_c = point(temp_c)
                    if self.can_add_oc_point(temp_c):
                        k -= 1
                        new_oc_dot = True
                        self.oc_dots.append(temp_c)
                        oc_ext.append((rot_line[0], temp_c))
                        oc_ext.append((rot_line[1], temp_c))
                        break
                if new_oc_dot:
                    break
            if not new_oc_dot:
                raise fail_to_extend

    def cal_min_cost(self):
        self.edge_list = []
        l = len(self.item_list)
        for i1 in range(l):
            for i2 in range(i1 + 1, l):
                self.edge_list.append(line(self.item_list[i1], self.item_list[i2]))
        self.min_tree, self.min_cost = prim(self.item_list, self.edge_list)


def init_fig():
    plt.figure(figsize=(4, 4), facecolor='black', edgecolor='black', dpi=56)
    plt.axis('off')
    plt.xlim(0, 10)
    plt.ylim(0, 10)
    # point((0,0)).point_plot()
    # point((10,10)).point_plot()
    plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)


def save_temp_fig(sp, id):
    name = os.path.join(sp, str(id) + '.png')
    plt.savefig(name, edgecolor='black', facecolor='black')
    id += 1
    return id


def choose_dir():
    dir1 = [(1, 1), (-1, -1)]
    dir2 = [(1, -1), (-1, 1)]
    dir = dir1 if np.random.rand(1) > 0.5 else dir2
    return dir


def exp_inout_influence_version_0(exp_name='exp_inout_in', inside_num=2, max_dot_num=2, img_num=2):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    img_id = 0
    region_num = 2
    while img_id < img_num:
        temp = graph()
        try:
            dirs = choose_dir()
            for dir_se in dirs[:region_num]:
                nrr_x = rd.rand(1)[0] * 2.75
                nrr_y = rd.rand(1)[0] * 1 + 1.75
                shift_p = [nrr_x * dir_se[0], nrr_y * dir_se[1]]
                c_arr = 5 + np.array(shift_p)
                ct = (c_arr[0], c_arr[1])
                r1 = four_bounds_region(ct, apply_change=(0, 0, 0.6, 0.6))
                print('add region')
                temp.add_region(r1)
            temp.add_in_region_dots(inside_num)
            # temp.add_in_region_dots(1)
            print('add inside')
            temp.add_out_region_dots(max_dot_num)
            # temp.add_out_region_dots(2)
            print('add outside')

        except:
            continue
        else:
            succeed_broken_tag = True
            region_name = str(region_num) + 'reg'
            in_dot_num = [0, 1, 2, 3]
            ##plot topo first
            ##part_I #ont part
            broken_pices = [1, 2, 3]
            # while succeed_broken_tag:
            for bp in broken_pices[:]:
                try_broken_trails = 0
                try:
                    print(bp, 'broken_pices')
                    temp.add_region_broken_dots(max_dot_num, broken_pices=bp)
                    print('add broken')
                except:
                    try_broken_trails += 1
                    if try_broken_trails > 1000:
                        print(int(try_broken_trails / 1000), 'k-trial')
                        succeed_broken_tag = False
                        raise broken_fail
                else:
                    for idn in in_dot_num:
                        init_fig()
                        idc = 0
                        for reg in temp.region_list:
                            for indbound in range(len(reg.broken_bound_x)):
                                plt.plot(reg.broken_bound_x[indbound], reg.broken_bound_y[indbound], c=default_color)
                            for id in reg.inside_point_list[:idn]:
                                plt.scatter(id.x, id.y, s=id.size, c=id.color, marker=id.shape)
                                idc += 1
                        for odn in range(max_dot_num + 1):
                            if odn == 0:
                                group_name = region_name + str(bp) + 'dp' + str(idn) + 'id'
                                gp = psa.make_dir(data_path, group_name)
                                f2_num = idc + odn
                                f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                                plt.savefig(f_name, edgecolor='black', facecolor='black')
                                save_num = save_temp_fig(save_temp, save_num)
                            else:
                                d = temp.region_broken_dots[odn - 1]
                                plt.scatter(d.x, d.y, s=d.size, c=d.color, marker=d.shape)
                                f2_num = idc + odn
                                f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                                plt.savefig(f_name, edgecolor='black', facecolor='black')
                                save_num = save_temp_fig(save_temp, save_num)
                        plt.close()

            # plot 0-parts
            for idn in in_dot_num:
                init_fig()
                # plot region
                # temp.region_list[0]
                idc = 0
                for reg in temp.region_list:
                    plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                    for id in reg.inside_point_list[:idn]:
                        plt.scatter(id.x, id.y, s=id.size, c=id.color, marker=id.shape)
                        idc += 1
                for odn in range(max_dot_num + 1):
                    if odn == 0:
                        group_name = region_name + '0dp' + str(idn) + 'id'
                        gp = psa.make_dir(data_path, group_name)
                        f2_num = idc + odn
                        f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        save_num = save_temp_fig(save_temp, save_num)
                    else:
                        d = temp.outside_dots[odn - 1]
                        plt.scatter(d.x, d.y, s=d.size, c=d.color, marker=d.shape)
                        f2_num = idc + odn
                        f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        save_num = save_temp_fig(save_temp, save_num)
                plt.close()

            if succeed_broken_tag:
                print('--------------------finished', img_id, 'figs----------------')
                img_id = img_id + 1
            else:
                print('this round again:', img_id)
                continue


def exp_inout_influence_version_2(exp_name='exp_in_out_exp', inside_num=2, max_dot_num=2, img_num=2):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    img_id = 0
    region_num = 1
    while img_id < img_num:
        temp = graph()
        try:
            nrr_x = (2 * rd.rand(1)[0] - 1) * 2
            nrr_y = (2 * rd.rand(1)[0] - 1) * 2
            c_arr = 5 + np.array([nrr_x, nrr_y])
            ct = (c_arr[0], c_arr[1])
            r1 = four_bounds_region(ct, apply_change=(0, 0, 0.7, 0.7))
            print('add region')
            temp.add_region(r1)
            temp.add_in_region_dots(inside_num)
            # temp.add_in_region_dots(1)
            print('add inside')
            temp.add_out_region_dots(max_dot_num)
            # temp.add_out_region_dots(2)
            print('add outside')

        except:
            continue
        else:
            succeed_broken_tag = True
            region_name = str(region_num) + 'reg'
            in_dot_num = [0, 1, 2, 3]
            ##plot topo first
            ##part_I #ont part
            broken_pices = [1, 2, 3]
            # while succeed_broken_tag:
            for bp in broken_pices[:]:
                try_broken_trails = 0
                try:
                    print(bp, 'broken_pices')
                    temp.add_region_broken_dots(max_dot_num, broken_pices=bp)
                    print('add broken')
                except:
                    try_broken_trails += 1
                    if try_broken_trails > 1000:
                        print(int(try_broken_trails / 1000), 'k-trial')
                        succeed_broken_tag = False
                        raise broken_fail
                else:
                    for idn in in_dot_num:
                        init_fig()
                        idc = 0
                        for reg in temp.region_list:
                            for indbound in range(len(reg.broken_bound_x)):
                                plt.plot(reg.broken_bound_x[indbound], reg.broken_bound_y[indbound], c=default_color)
                            for id in reg.inside_point_list[:idn]:
                                plt.scatter(id.x, id.y, s=id.size, c=id.color, marker=id.shape)
                                idc += 1
                        for odn in range(max_dot_num + 1):
                            if odn == 0:
                                group_name = region_name + str(bp) + 'dp' + str(idn) + 'id'
                                gp = psa.make_dir(data_path, group_name)
                                f2_num = idc + odn
                                f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                                plt.savefig(f_name, edgecolor='black', facecolor='black')
                                save_num = save_temp_fig(save_temp, save_num)
                            else:
                                d = temp.region_broken_dots[odn - 1]
                                plt.scatter(d.x, d.y, s=d.size, c=d.color, marker=d.shape)
                                f2_num = idc + odn
                                f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                                plt.savefig(f_name, edgecolor='black', facecolor='black')
                                save_num = save_temp_fig(save_temp, save_num)
                        plt.close()

            # plot 0-parts
            for idn in in_dot_num:
                init_fig()
                # plot region
                # temp.region_list[0]
                idc = 0
                for reg in temp.region_list:
                    plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                    for id in reg.inside_point_list[:idn]:
                        plt.scatter(id.x, id.y, s=id.size, c=id.color, marker=id.shape)
                        idc += 1
                for odn in range(max_dot_num + 1):
                    if odn == 0:
                        group_name = region_name + '0dp' + str(idn) + 'id'
                        gp = psa.make_dir(data_path, group_name)
                        f2_num = idc + odn
                        f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        save_num = save_temp_fig(save_temp, save_num)
                    else:
                        d = temp.outside_dots[odn - 1]
                        plt.scatter(d.x, d.y, s=d.size, c=d.color, marker=d.shape)
                        f2_num = idc + odn
                        f2_path = psa.make_dir(gp, str(f2_num).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        save_num = save_temp_fig(save_temp, save_num)
                plt.close()

            if succeed_broken_tag:
                print('--------------------finished', img_id, 'figs----------------')
                img_id = img_id + 1
            else:
                print('this round again:', img_id)
                continue


def set_1(exp_name='rep_nasr', max_dot_num=2, img_num=2):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    set_path = psa.make_dir(data_path, 'cd0')
    for i in range(1, 31):
        idname = str(i).zfill(2)
        _ = psa.make_dir(set_path, idname)
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            avg_r = 0.25
            shift_radius = (1 - 2 * np.random.rand(max_dot_num)) * 0.05 + avg_r
            radius = [x for x in shift_radius]
            print('add inside')
            temp.add_dots(max_dot_num, radius_list=radius)
        except:
            continue
        else:
            for f2_num in range(1, max_dot_num + 1):
                init_fig()
                np.random.shuffle(temp.common_dots)
                for dot in temp.common_dots[:f2_num]:
                    plt.scatter(dot.x, dot.y, s=dot.size, c=dot.color, marker=dot.shape)
                f2_path = os.path.join(set_path, str(f2_num).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                save_num = save_temp_fig(save_temp, save_num)
                plt.close()
            print('finished-image', img_id)
            img_id = img_id + 1


# def set_2(exp_name='size_incongruent', max_dot_num=2, img_num=2):
#     global save_num, save_temp
#     cp = os.getcwd()
#     data_path = os.path.join(cp, 'data')
#     data_path = psa.make_dir(data_path, exp_name)
#     set_path = psa.make_dir(data_path, 'cd1')
#     for i in range(1, 31):
#         idname = str(i).zfill(2)
#         _ = psa.make_dir(set_path, idname)
#     img_id = 0
#     sizeall = []
#     while img_id < img_num:
#         temp = graph()
#         try:
#             avg_r = 0.25
#             shift_radius = (1 - 2 * np.random.rand(max_dot_num)) * 0.05 + avg_r
#             radius = [x for x in shift_radius]
#             print('add inside')
#             temp.add_dots(max_dot_num, radius_list=radius)
#             tk
#
#         except:
#             continue
#         else:
#             for f2_num in range(1, max_dot_num + 1):
#                 init_fig()
#                 np.random.shuffle(temp.common_dots)
#                 for dot in temp.common_dots[:f2_num]:
#                     plt.scatter(dot.x, dot.y, s=dot.size, c=dot.color, marker=dot.shape)
#                 f2_path = os.path.join(set_path, str(f2_num).zfill(2))
#                 f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
#                 plt.savefig(f_name, edgecolor='black', facecolor='black')
#                 save_num = save_temp_fig(save_temp, save_num)
#                 plt.close()
#             print('finished-image', img_id)
#             img_id = img_id + 1

def exp_line_influence_version_1(exp_name='exp_line_inf', max_dot_num=5, img_num=30):
    # line 0--1-2-3 connect
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['tp' + str(i) for i in range(5)]

    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(4)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            # without line dot
            for tp_num in range(5):
                group_name = psa.make_dir(data_path, tp_groups[tp_num])
                for f2 in range(2 * tp_num, 31):
                    init_fig()
                    for line in temp.line_list:
                        line.line_plot()
                    np.random.shuffle(temp.line_dots)
                    for dot_pair in temp.line_dots[:tp_num]:
                        for dot in dot_pair:
                            dot.point_plot()
                    out_num = f2 - 2 * tp_num
                    np.random.shuffle(temp.common_dots)
                    for dot in temp.common_dots[:out_num]:
                        dot.point_plot()
                    f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    save_num = save_temp_fig(save_temp, save_num)
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1


def exp_line_influence_version_2_1v1(exp_name='new_exp_line_1v1_no_cv', max_tp_num=3, max_dot_num=24, img_num=100):
    # line 0--1-2-3 connect
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['tp' + str(i) for i in range(max_tp_num + 1)]

    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            # without line dot
            seq_dots = []
            for p in temp.line_list:
                seq_dots.append(p.p1)
                seq_dots.append(p.p2)
            seq_dots.extend(temp.common_dots)
            for tp_num in range(len(tp_groups)):
                group_name = psa.make_dir(data_path, tp_groups[tp_num])
                for f2 in range(2 * tp_num, 31):
                    init_fig()
                    # for line in temp.line_list:
                    #     line.line_plot()
                    for line in temp.line_list[:tp_num]:
                        line.line_plot()
                    for dot in seq_dots[:f2]:
                        dot.point_plot()
                    f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    # save_num = save_temp_fig(save_temp, save_num)
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1


def exp_line_influence_version_3_1v1(exp_name='new_exp_line_1v1_with_cv', max_tp_num=3, max_dot_num=30, img_num=100):
    # line 0--1-2-3 connect
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['tp' + str(i) for i in range(max_tp_num + 1)]

    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            # without line dot
            # seq_dots = []
            # for p in temp.line_list:
            #     seq_dots.append(p.p1)
            #     seq_dots.append(p.p2)
            # seq_dots.extend(temp.common_dots)
            for tp_num in range(len(tp_groups)):
                group_name = psa.make_dir(data_path, tp_groups[tp_num])
                init_fig()
                for line in temp.line_list:
                    line.line_plot()
                for ld in temp.line_dots[:tp_num]:
                    for dot in ld:
                        dot.point_plot()
                f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                plt.savefig(fig_name, edgecolor='black', facecolor='black')
                for f2_id in range(0, max_dot_num - 2 * tp_num):
                    dot = temp.common_dots[f2_id]
                    dot.point_plot()
                    f2_name = psa.make_dir(group_name, str(f2_id + 1 + 2 * tp_num).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    # save_num = save_temp_fig(save_temp, save_num)
                    # plt.show()
                plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1


def exp_line_influence_version_3_1v1_color(exp_name='new_exp_line_with_color', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, max_dot_num=30, img_num=100):
    # line 0--1-2-3 connect

    en = ['without_color', 'with_color']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    color_control_groups = [psa.make_dir(data_path, en[0]), psa.make_dir(data_path, en[1])]
    tp_groups = ['tp' + str(i) for i in range(max_tp_num + 1)]

    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            # without line dot
            # seq_dots = []
            # for p in temp.line_list:
            #     seq_dots.append(p.p1)
            #     seq_dots.append(p.p2)
            # seq_dots.extend(temp.common_dots)
            for color_id in range(len(color_control_groups)):
                color = control_color if color_id else 'white'
                cdp = color_control_groups[color_id]
                for tp_num in range(len(tp_groups)):
                    group_name = psa.make_dir(cdp, tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.line_plot(color=color, inter=False)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color)
                    f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, 30 - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2_name = psa.make_dir(group_name, str(f2_id + 1 + 2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
                # plt.show()
            print('finished-figure-id', img_id)
            img_id = img_id + 1


def exp_pair_color_1v1(exp_name='new_exp_paired_color', control_color=(0.9, 0.2, 0.4), max_tp_num=3, max_dot_num=24,
                       img_num=100):
    # line 0--1-2-3 connect
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['tp' + str(i) for i in range(max_tp_num + 1)]

    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            # without line dot
            seq_dots = []
            for p in temp.line_list:
                seq_dots.append(p.p1)
                seq_dots.append(p.p2)
            seq_dots.extend(temp.common_dots)
            for tp_num in range(len(tp_groups)):
                group_name = psa.make_dir(data_path, tp_groups[tp_num])
                init_fig()
                for dot in seq_dots[:2 * tp_num]:
                    dot.point_plot(color=control_color)
                f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                plt.savefig(fig_name, edgecolor='black', facecolor='black')
                for f2_id in range(2 * tp_num, 30):
                    seq_dots[f2_id].point_plot()
                    f2_name = psa.make_dir(group_name, str(f2_id + 1).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    # save_num = save_temp_fig(save_temp, save_num)
                # plt.show()
                plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1


def avg_disance_plot(exp_name='avg_dis_define_1_all_pairs', max_dot_num=100, img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # set_names = [(60,80),(90,100)] # need to scale
    sns = []
    for i in range(9):
        t = 3 + i * 0.5
        sns.append((t, t + 0.5))
    # set_names = [(4.0,4.5),(4.5,5),(5,5.5)]
    # set_paths = ['sds','mds','lds']
    set_names = sns
    set_paths = [str(x[0]) + str(x[1]) for x in set_names]
    for set_path in set_paths:
        sp = psa.make_dir(data_path, set_path)
        for i in range(1, 31):
            idname = str(i).zfill(2)
            _ = psa.make_dir(sp, idname)
    max_dot_nums = [30, 30, 30, 30, 30, 30, 30, 20]
    for sp_id in range(len(set_names)):
        set_path = psa.make_dir(data_path, set_paths[sp_id])
        max_dn = max_dot_nums[sp_id]
        # max_dn = max_dot_num
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                print(set_names[sp_id])
                temp.add_avg_dis_point(max_dn, dis_range=set_names[sp_id])
                # temp.add_avg_dis_point(max_dot_num,dis_range = set_names[sp_id])
            except:
                continue
                # init_fig()
                # for dot in temp.item_list:
                #     dot.point_plot()
                # for i in range(1,len(temp.item_list)):
                #     line(temp.item_list[i-1], temp.item_list[i]).line_plot()
                # # a = temp.item_list[5]
                # # dis = [a.distance(dot) for dot in temp.item_list ]
                # # dt = sorted(dis)
                # # k = dis.index(dt[1])
                # # line(a,temp.item_list[k]).line_plot()
                # plt.show()
                # break
            else:
                init_fig()
                for f2_num in range(1, max_dn + 1):
                    # np.random.shuffle(temp.common_dots)
                    # for dot in temp.common_dots[:f2_num]:
                    dot = temp.item_list[f2_num - 1]
                    dot.point_plot()
                    f2_path = os.path.join(set_path, str(f2_num).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    save_num = save_temp_fig(save_temp, save_num)
                plt.close()
                print(set_paths[sp_id], 'finished-image', img_id)
                img_id = img_id + 1


def plot_near(p_list):
    dis1 = p_list[0].distance(p_list[-1])
    dis2 = p_list[1].distance(p_list[-1])
    if dis1 > dis2:
        line(p_list[1], p_list[-1]).line_plot()
    else:
        line(p_list[0], p_list[-1]).line_plot()


def connect_avg_disance_plot(exp_name='connect_avg_dis', max_dot_num=21, img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # set_names = [(60,80),(90,100)] # need to scale
    set_names = [(4.0, 4.5), (4.5, 5), (5, 5.5)]
    # set_paths = ['sds','mds','lds']
    # for set_path in set_paths:
    #     sp = psa.make_dir(data_path,set_path)
    #     for i in range(1,31):
    #         idname = str(i).zfill(2)
    #         _ = psa.make_dir(sp,idname)
    img_id = 0
    # max_dot_nums = [17,22,25]
    # for sp_id in range(3):
    #     set_path = psa.make_dir(data_path,set_paths[sp_id])
    #     max_dn = max_dot_nums[sp_id]
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_avg_dis_point(max_dot_num, dis_range=set_names[1])
        except:
            continue
            # init_fig()
            # for dot in temp.item_list:
            #     dot.point_plot()
            # a = temp.item_list[5]
            # dis = [a.distance(dot) for dot in temp.item_list ]
            # dt = sorted(dis)
            # k = dis.index(dt[1])
            # line(a,temp.item_list[k]).line_plot()
            # plt.show()
        else:
            init_fig()
            gp_name = psa.make_dir(data_path, 'tp0')
            for f2_num in range(1, max_dot_num + 1):
                # np.random.shuffle(temp.common_dots)
                # for dot in temp.common_dots[:f2_num]:
                dot = temp.item_list[f2_num - 1]
                dot.point_plot()
                f2_path = psa.make_dir(gp_name, str(f2_num).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                save_num = save_temp_fig(save_temp, save_num)
            plt.close()
            # one_line
            gp_name = psa.make_dir(data_path, 'tp1')
            init_fig()
            line(temp.item_list[0], temp.item_list[1]).line_plot()
            temp.item_list[0].point_plot()
            for f2_num in range(2, max_dot_num + 1):
                # np.random.shuffle(temp.common_dots)
                # for dot in temp.common_dots[:f2_num]:
                dot = temp.item_list[f2_num - 1]
                dot.point_plot()
                f2_path = psa.make_dir(gp_name, str(f2_num).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                save_num = save_temp_fig(save_temp, save_num)
            plt.show()
            plt.close()

            # one_line three point
            gp_name = psa.make_dir(data_path, 'tp2')
            init_fig()
            line(temp.item_list[0], temp.item_list[1]).line_plot()
            plot_near(temp.item_list[:3])
            # line(temp.item_list[0],temp.item_list[1]).line_plot()
            temp.item_list[0].point_plot()
            temp.item_list[1].point_plot()
            for f2_num in range(3, max_dot_num + 1):
                # np.random.shuffle(temp.common_dots)
                # for dot in temp.common_dots[:f2_num]:
                dot = temp.item_list[f2_num - 1]
                dot.point_plot()
                f2_path = psa.make_dir(gp_name, str(f2_num).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                save_num = save_temp_fig(save_temp, save_num)
            plt.show()
            plt.close()

            print('finished-image', img_id)
            img_id = img_id + 1


def constant_dis_example(exp_name='constant_dis', max_dot_num=30, oc_dis=0.5, img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    img_id = 0
    set_name = str(int(1000 * oc_dis))
    gp_name = psa.make_dir(data_path, set_name)
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_oc_dots(max_dot_num, oc_distance=oc_dis)
        except:
            continue
            # init_fig()
            # for dot in temp.item_list:
            #     dot.point_plot()
            # a = temp.item_list[5]
            # dis = [a.distance(dot) for dot in temp.item_list ]
            # dt = sorted(dis)
            # k = dis.index(dt[1])
            # line(a,temp.item_list[k]).line_plot()
            # plt.show()
        else:
            init_fig()
            for f2_num in range(max_dot_num):
                dot = temp.oc_dots[f2_num]
                dot.point_plot()
                f2_path = psa.make_dir(gp_name, str(f2_num + 1).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                # plt.show()
                # save_num = save_temp_fig(save_temp, save_num)
            plt.show()
            plt.close()
            print('finished-image', img_id)
            img_id = img_id + 1


def prim(points, edge_list):
    poi_list = points.copy()
    min_cost_of_tree = []
    cost_of_tree = 0
    v_list = []
    v_list.append(poi_list[0])
    del poi_list[0]

    def f(x):
        return x.length

    edge_list.sort(key=f)
    # list().sort()
    for edg in edge_list:
        if (edg.p1 in v_list and edg.p2 in poi_list):
            v_list.append(edg.p2)
            poi_list.remove(edg.p2)
            cost_of_tree += edg.length
            min_cost_of_tree.append(edg)
        elif (edg.p1 in poi_list and edg.p2 in v_list):
            v_list.append(edg.p1)
            poi_list.remove(edg.p1)
            cost_of_tree += edg.length
            min_cost_of_tree.append(edg)
    if len(poi_list) > 0:
        print('bug????')
    return min_cost_of_tree, cost_of_tree


def between_ith_range(x, r_list):
    for ir in range(len(r_list)):
        if x > r_list[ir][0] and x <= r_list[ir][1]:
            return ir + 1
    return 0


# def min_cos_tree_graph(exp_name='connect_avg_dis',max_dot_num = 21,img_num=30):
#     global save_num, save_temp
#     cp = os.getcwd()
#     data_path = os.path.join(cp, 'data')
#     data_path = psa.make_dir(data_path, exp_name)
#     avg_cost_range = [(4.0, 4.5), (4.5, 5), (5, 5.5)]
#     img_id = 0
#     while img_id < img_num:
#         temp = graph()
#         try:
#             temp.add_an_avg_dis_point(max_dot_num, dis_range=set_names[1])
#         except:
#             continue
#             # init_fig()
#             # for dot in temp.item_list:
#             #     dot.point_plot()
#             # a = temp.item_list[5]
#             # dis = [a.distance(dot) for dot in temp.item_list ]
#             # dt = sorted(dis)
#             # k = dis.index(dt[1])
#             # line(a,temp.item_list[k]).line_plot()
#             # plt.show()
#         else:
#             init_fig()
#             gp_name = psa.make_dir(data_path, 'tp0')
#             for f2_num in range(1, max_dot_num + 1):
#                 # np.random.shuffle(temp.common_dots)
#                 # for dot in temp.common_dots[:f2_num]:
#                 dot = temp.item_list[f2_num - 1]
#                 dot.point_plot()
#                 f2_path = psa.make_dir(gp_name, str(f2_num).zfill(2))
#                 f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
#                 plt.savefig(f_name, edgecolor='black', facecolor='black')
#                 save_num = save_temp_fig(save_temp, save_num)
#             plt.close()
#             # one_line
#             gp_name = psa.make_dir(data_path, 'tp1')
#             init_fig()
#             line(temp.item_list[0], temp.item_list[1]).line_plot()
#             temp.item_list[0].point_plot()
#             for f2_num in range(2, max_dot_num + 1):
#                 # np.random.shuffle(temp.common_dots)
#                 # for dot in temp.common_dots[:f2_num]:
#                 dot = temp.item_list[f2_num - 1]
#                 dot.point_plot()
#                 f2_path = psa.make_dir(gp_name, str(f2_num).zfill(2))
#                 f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
#                 plt.savefig(f_name, edgecolor='black', facecolor='black')
#                 save_num = save_temp_fig(save_temp, save_num)
#             plt.show()
#             plt.close()
#
#             # one_line three point
#             gp_name = psa.make_dir(data_path, 'tp2')
#             init_fig()
#             line(temp.item_list[0], temp.item_list[1]).line_plot()
#             plot_near(temp.item_list[:3])
#             # line(temp.item_list[0],temp.item_list[1]).line_plot()
#             temp.item_list[0].point_plot()
#             temp.item_list[1].point_plot()
#             for f2_num in range(3, max_dot_num + 1):
#                 # np.random.shuffle(temp.common_dots)
#                 # for dot in temp.common_dots[:f2_num]:
#                 dot = temp.item_list[f2_num - 1]
#                 dot.point_plot()
#                 f2_path = psa.make_dir(gp_name, str(f2_num).zfill(2))
#                 f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
#                 plt.savefig(f_name, edgecolor='black', facecolor='black')
#                 save_num = save_temp_fig(save_temp, save_num)
#             plt.show()
#             plt.close()
#
#             print('finished-image', img_id)
#             img_id = img_id + 1
def avg_disance_plot_calculate_min_cost(exp_name='min_cos_tree_11_groups_unlimit'):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    m = 0.25
    dis_range = [(m, 3.5), (m, 4.5), (m, 6), (m, 14), (m, 4.5), (m, 6), (m, 14)]
    cost_range = [(0, 1.5), (1.5, 1.75), (1.75, 2), (2, 2.25), (2.25, 2.5), (2.5, 2.75), (2.75, 3), (3, 3.25),
                  (3.25, 3.5), (3.5, 4), (4, 9.99)]
    set_paths = [str(int(x[1] * 100)) for x in cost_range]
    for set_path in set_paths:
        sp = psa.make_dir(data_path, set_path)
        for i in range(5, 26):
            idname = str(i).zfill(2)
            _ = psa.make_dir(sp, idname)
    gf_id = np.zeros((len(cost_range), 21))
    all_figure_num = 0
    fig_max = 30 * 21 * len(cost_range)
    fig_max_8 = 0.7 * fig_max
    c = 0
    while True:
        for dis in range(len(dis_range)):
            for dn in range(5, 26):
                temp = graph()
                try:
                    temp.add_avg_dis_point(dn, dis_range=dis_range[dis])
                except:
                    continue
                else:
                    tag = True
                    temp.cal_min_cost()
                    min_cost = temp.min_cost / (dn - 1)
                    i_th = between_ith_range(min_cost, cost_range)
                    if i_th:
                        gn = i_th - 1
                        gp_name = set_paths[gn]
                    else:
                        tag = False
                    if tag:
                        id = int(gf_id[gn][dn - 5])
                        if id < 30:
                            set_path = os.path.join(data_path, gp_name)
                            f2_path = os.path.join(set_path, str(dn).zfill(2))
                            init_fig()
                            for dot in temp.item_list:
                                dot.point_plot()
                            f_name = os.path.join(f2_path, str(id).zfill(3) + '.png')
                            print(f_name[-15:])
                            plt.savefig(f_name, edgecolor='black', facecolor='black')
                            # save_num = save_temp_fig(save_temp, save_num)
                            gf_id[gn][dn - 5] += 1
                            plt.close()
                            all_figure_num += 1
        if all_figure_num > fig_max_8:
            c += 1
            if all_figure_num > fig_max:
                break
            else:
                if c > 1000000:
                    break


def plot_pair(pair, dis):
    # plot a pair of dot from the center, dis off the center
    p1 = pair[0].array
    p2 = pair[1].array
    mid = (p1 + p2) / 2
    p1_new = mid + dis / 2 * get_direction(p1 - mid)
    p2_new = mid + dis / 2 * get_direction(p2 - mid)
    point(p1_new).point_plot()
    point(p2_new).point_plot()


def plot_pair_one(pair, dis):
    # plot a pair of dot from the center, dis off the center
    p1 = pair[0].array
    p2 = pair[1].array
    mid = (p1 + p2) / 2
    p1_new = mid + dis * get_direction(p1 - mid)
    # p2_new = mid + dis * get_direction(p2 - mid)
    point(p1_new).point_plot()
    # point(p2_new).point_plot()


def paired_experiment(exp_name='paired_distance_new', pair_dis_range_list=None, img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    set_names = ['tp0', 'tp1', 'tp2', 'tp3']
    min_dot_num = 6
    max_dot_num = 26
    for g_name in set_names:
        tp_num = int(g_name[-1])

        for non_pair_num in range(min_dot_num - tp_num * 2, max_dot_num - tp_num * 2):
            img_id = 0
            while img_id < img_num:
                temp = graph()
                try:
                    temp.add_lines_paired(pair_num=tp_num, pair_distance_list=pair_dis_range_list)
                    temp.add_non_pair_dot(non_pair_num)
                except:
                    continue
                    # init_fig()
                    # for dot in temp.item_list:
                    #     dot.point_plot()
                    # a = temp.item_list[5]
                    # dis = [a.distance(dot) for dot in temp.item_list ]
                    # dt = sorted(dis)
                    # k = dis.index(dt[1])
                    # line(a,temp.item_list[k]).line_plot()
                    # plt.show()
                else:
                    for dis in pair_dis_range_list:
                        init_fig()
                        dis_path = psa.make_dir(data_path, str(int(dis * 100)).zfill(3))
                        for dot in temp.common_dots:
                            dot.point_plot()
                        for pair in temp.line_dots:
                            plot_pair(pair, dis)
                        g_path = psa.make_dir(dis_path, g_name)
                        f_p = psa.make_dir(g_path, str(tp_num * 2 + non_pair_num).zfill(2))
                        fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        plt.close()
                    print('finished-image', img_id)
                    img_id = img_id + 1


def paired_experiment_513(exp_name='paired_distance_new', pair_dis_range_list=None, img_num=1, id_start=0):
    if max(pair_dis_range_list) < 4 * default_radius:
        pair_dis_range_list.append(4 * default_radius)
    standard_dis = 4 * default_radius
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    set_names = ['pair_group0', 'pair_group1', 'pair_group2', 'pair_group3']
    max_dot_num = 30
    # for g_name in set_names:
    #     tp_num = int(g_name[-1])
    #
    #     for non_pair_num in range(min_dot_num - tp_num * 2, max_dot_num - tp_num * 2):
    img_id = id_start
    img_num = id_start + img_num
    tp_num = 3
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines_paired(pair_num=tp_num, pair_distance_list=pair_dis_range_list)
            temp.add_non_pair_dot(max_dot_num - 2 * tp_num)
            print('find non dot')
        except:
            continue
            # init_fig()
            # for dot in temp.item_list:
            #     dot.point_plot()
            # a = temp.item_list[5]
            # dis = [a.distance(dot) for dot in temp.item_list ]
            # dt = sorted(dis)
            # k = dis.index(dt[1])
            # line(a,temp.item_list[k]).line_plot()
            # plt.show()
        else:
            for g_name in set_names:
                tp_num = int(g_name[-1])
                for dis in pair_dis_range_list:
                    dis_path = psa.make_dir(data_path, str(int(dis * 100)).zfill(3))
                    for f2 in [2, 4]:
                        init_fig()
                        if 2 * tp_num <= f2:
                            for pair in temp.line_dots[:tp_num]:
                                plot_pair(pair, dis)
                            remain_dn_pair = int(f2 / 2)
                            for pair in temp.line_dots[tp_num:remain_dn_pair]:
                                plot_pair(pair, standard_dis)
                            g_path = psa.make_dir(dis_path, g_name)
                            f_p = psa.make_dir(g_path, str(f2).zfill(2))
                            fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                            # save_num = save_temp_fig(save_temp, save_num)
                            plt.savefig(fig_name, edgecolor='black', facecolor='black', figsize=(4, 4), dpi=56)
                            # plt.figure(figsize=(4, 4), facecolor='black', edgecolor='black', dpi=56)

                            # plt.axis('on')
                            # plt.show()
                            plt.close()
                    for f2 in [1, 3, 5]:
                        init_fig()
                        if 2 * tp_num <= f2:
                            for pair in temp.line_dots[:tp_num]:
                                plot_pair(pair, dis)
                            remain_dn_pair = int(f2 / 2)
                            for pair in temp.line_dots[tp_num:remain_dn_pair]:
                                plot_pair(pair, standard_dis)
                            for p in temp.line_dots[remain_dn_pair:remain_dn_pair + 1]:
                                plot_pair_one(p, standard_dis)
                            g_path = psa.make_dir(dis_path, g_name)
                            f_p = psa.make_dir(g_path, str(f2).zfill(2))
                            fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                            # save_num = save_temp_fig(save_temp, save_num)
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                            plt.close()
                    for f2 in range(6, max_dot_num):
                        init_fig()
                        for pair in temp.line_dots[:tp_num]:
                            plot_pair(pair, dis)
                        for pair in temp.line_dots[tp_num:]:
                            plot_pair(pair, standard_dis)
                        remain_dn = f2 - 6
                        for dot in temp.common_dots[:remain_dn]:
                            dot.point_plot()
                        g_path = psa.make_dir(dis_path, g_name)
                        f_p = psa.make_dir(g_path, str(f2).zfill(2))
                        fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                        # save_num = save_temp_fig(save_temp, save_num)
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        plt.close()

            print('finished-image', img_id)
            img_id = img_id + 1


def paired_experiment_518(exp_name='paired_distance_new', pair_dis_range_list=None, img_num=1, id_start=0):
    if max(pair_dis_range_list) < 4 * default_radius:
        pair_dis_range_list.append(4 * default_radius)
    standard_dis = 4 * default_radius
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    set_names = ['pair_group1']
    max_dot_num = 30
    # for g_name in set_names:
    #     tp_num = int(g_name[-1])
    #
    #     for non_pair_num in range(min_dot_num - tp_num * 2, max_dot_num - tp_num * 2):
    img_id = id_start
    img_num = id_start + img_num
    tp_num = 1
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines_paired(pair_num=tp_num, pair_distance_list=pair_dis_range_list)
            temp.add_non_pair_dot(max_dot_num - 2 * tp_num)
            print('find non dot')
        except:
            continue

        else:
            for g_name in set_names:
                tp_num = int(g_name[-1])
                for dis in pair_dis_range_list:
                    dis_path = psa.make_dir(data_path, str(int(dis * 100)).zfill(3))
                    for f2 in range(2, max_dot_num):
                        init_fig()
                        for pair in temp.line_dots[:tp_num]:
                            plot_pair(pair, dis)
                        for pair in temp.line_dots[tp_num:]:
                            plot_pair(pair, standard_dis)
                        remain_dn = f2 - 2
                        for dot in temp.common_dots[:remain_dn]:
                            dot.point_plot()
                        g_path = psa.make_dir(dis_path, g_name)
                        f_p = psa.make_dir(g_path, str(f2).zfill(2))
                        fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                        # save_num = save_temp_fig(save_temp, save_num)
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # print(fig_name)
                        plt.close()
            print('finished-image', img_id)
            img_id = img_id + 1


def paired_experiment_527(exp_name='pair', pair_dis_range_list=None, img_num=1, id_start=0):
    if max(pair_dis_range_list) < 4 * default_radius:
        pair_dis_range_list.append(4 * default_radius)
    standard_dis = 4 * default_radius
    global save_num, save_temp
    cp = os.getcwd()
    exp_f2 = [2, 4, 6, 8, 10, 12, 14, 15, 16, 18, 20, 24, 28, 30]
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    ctr_group = [6, 8]
    max_dot_num = 30
    img_id = id_start
    img_num = id_start + img_num
    tp_num = 1
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines_paired(pair_num=tp_num, pair_distance_list=pair_dis_range_list)
            temp.add_non_pair_dot(max_dot_num - 2 * tp_num)
            print('find non dot')
        except:
            continue

        else:
            tp_num = 1
            for dis in pair_dis_range_list:
                dis_path = psa.make_dir(data_path, str(int(dis * 100)).zfill(3))
                # for f2 in range(2,max_dot_num):
                for f2 in exp_f2:
                    init_fig()
                    for pair in temp.line_dots[:tp_num]:
                        plot_pair(pair, dis)
                    for pair in temp.line_dots[tp_num:]:
                        plot_pair(pair, standard_dis)
                    remain_dn = f2 - 2
                    for dot in temp.common_dots[:remain_dn]:
                        dot.point_plot()
                    f_p = psa.make_dir(dis_path, str(f2).zfill(2))
                    fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                    # save_num = save_temp_fig(save_temp, save_num)
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    plt.close()
            for ctrn in ctr_group:
                g_name = 'ctr' + str(ctrn) + 'r'
                tp_num = 1
                dis = default_radius * ctrn
                cd = temp.common_dots.copy()
                for f2 in range(2, max_dot_num):
                    init_fig()
                    for pair in temp.line_dots[:tp_num]:
                        plot_pair(pair, dis)
                    remain_dn = f2 - 2
                    np.random.shuffle(cd)
                    for dot in cd[:remain_dn]:
                        dot.point_plot()
                    g_path = psa.make_dir(data_path, g_name)
                    f_p = psa.make_dir(g_path, str(f2).zfill(2))
                    fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                    # save_num = save_temp_fig(save_temp, save_num)
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    plt.close()

            print('finished-image', img_id)
            img_id = img_id + 1


def control_con_region_comp(exp_name='control_cv', cv_size=46, img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    dirs = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    gp_name = str(cv_size)
    for inside_dot_num in range(21):
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                np.random.shuffle(dirs)
                d = np.array(dirs[0])
                c = np.array([5, 5]) + np.random.rand(1)[0] * d
                r1 = poly_convex_hull(c=c, aera_size=cv_size)
                temp.add_convex_hull_reg(r1)
                print('success_add_region')
                temp.add_in_convex_hull_dots(inside_dot_num)
                # init_fig()
                # for d in temp.item_list:
                #     d.point_plot()
                # plt.show()
            except:
                continue
            else:
                init_fig()
                for d in temp.item_list:
                    d.point_plot()
                g_path = psa.make_dir(data_path, gp_name)
                f_p = psa.make_dir(g_path, str(6 + inside_dot_num).zfill(2))
                fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                plt.savefig(fig_name, edgecolor='black', facecolor='black')
                plt.close()
                print('finished-image', img_id)
                img_id = img_id + 1


def control_con_region_ref(cv_size_list, exp_name='control_cv', img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    dirs = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    for cv_size in cv_size_list:
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                np.random.shuffle(dirs)
                d = np.array(dirs[0])
                c = np.array([5, 5]) + np.random.rand(1)[0] * d
                r1 = poly_convex_hull(c=c, aera_size=cv_size)
                temp.add_convex_hull_reg(r1)
                print('success_add_region')
                temp.add_in_convex_hull_dots(6)
                # init_fig()
                # for d in temp.item_list:
                #     d.point_plot()
                # plt.show()
            except:
                continue
            else:
                init_fig()
                plt.plot(r1.bound[0],r1.bound[1],color='white')
                for d in temp.item_list:
                    d.point_plot()
                g_path = psa.make_dir(data_path, str(int(cv_size)))
                f_p = psa.make_dir(g_path, str(12).zfill(2))
                fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                plt.savefig(fig_name, edgecolor='black', facecolor='black')
                plt.close()
                print('finished-image', img_id)
                img_id = img_id + 1


def pair_exp_in_control_cv_comp(pair_dis_range_list, cv_size, exp_name='paired_in_control_cv', img_num=30):
    global save_num, save_temp
    reg_dot_num = 6
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    set_names = ['tp0', ]
    min_dot_num = 6 - reg_dot_num
    max_dot_num = 26 - reg_dot_num
    dirs = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    for g_name in set_names:
        tp_num = int(g_name[-1])
        for non_pair_num in range(min_dot_num - tp_num * 2, max_dot_num + 1 - tp_num * 2):
            img_id = 0
            while img_id < img_num:
                temp = graph()
                try:
                    np.random.shuffle(dirs)
                    d = np.array(dirs[0])
                    c = np.array([5, 5]) + np.random.rand(1)[0] * d
                    r1 = poly_convex_hull(c=c, aera_size=cv_size)
                    temp.add_convex_hull_reg(r1)
                    print('success_add_region')
                    temp.add_in_ch_paired(pair_num=tp_num, pair_distance_list=pair_dis_range_list)
                    temp.add_in_ch_non_pair(non_pair_num)
                except:
                    continue
                    # init_fig()
                    # for dot in temp.item_list:
                    #     dot.point_plot()
                    # a = temp.item_list[5]
                    # dis = [a.distance(dot) for dot in temp.item_list ]
                    # dt = sorted(dis)
                    # k = dis.index(dt[1])
                    # line(a,temp.item_list[k]).line_plot()
                    # plt.show()
                else:
                    for dis in pair_dis_range_list:
                        init_fig()
                        dis_path = psa.make_dir(data_path, str(int(dis * 100)).zfill(3))
                        for dot in r1.bound_point_list:
                            dot.point_plot()
                        for dot in temp.common_dots:
                            dot.point_plot()
                        for pair in temp.line_dots:
                            plot_pair(pair, dis)
                        g_path = psa.make_dir(dis_path, g_name)
                        f_p = psa.make_dir(g_path, str(len(temp.item_list)).zfill(2))
                        fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        plt.close()
                    print('finished-image', img_id)
                    img_id = img_id + 1


def save_example(temp, save_temp, save_num):
    init_fig()
    for dot in temp.item_list:
        dot.point_plot()
    for a in temp.region_list[0].bound_point_list:
        a.point_plot(color='r')
    for dot in temp.all_pair_dots:
        dot.point_plot(color='b')
    save_num = save_temp_fig(save_temp, save_num)
    # plt.show()
    plt.close()
    return save_num


def pair_exp_in_control_cv(cv_size, pair_dis_range_list=None, max_dot_num=30, exp_name='paired_in_control_cv',
                           img_num=30):
    def plot_exp_figs(img_id):
        for dis in pair_dis_range_list:
            dis_name = str(int(dis * 100)).zfill(3)
            dis_path = psa.make_dir(data_path, dis_name)
            for g_id in range(len(set_names)):
                init_fig()  # for a certain tp group. new tp group need new fig since the pair had change
                g_num = int(set_names[g_id][-1])
                gp_name = set_names[g_id]
                g_path = psa.make_dir(dis_path, gp_name)
                for dot in reg.bound_point_list:
                    dot.point_plot()
                # dots nu from 6 - 26, 6 for bounds, for tp-x the min dot num are 6+2*x
                # X=4 means 14 is the min for tp4
                # for tp0 draw bound point first, then draw the tp point. then random draw the free point
                # tp plot
                for pair in temp.line_dots[:g_num]:  # the other dot are use as the free dots
                    plot_pair(pair, dis)
                if True:
                    f2 = 6 + 2 * g_num  # plot without free num
                    f_p = psa.make_dir(g_path, str(f2).zfill(2))
                    fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')

                free_dots = [x[0] for x in temp.line_dots[g_num:]]
                free_dots.extend([x[1] for x in temp.line_dots[g_num:]])
                free_dots.extend(temp.common_dots)
                for free_num in range(len(free_dots)):
                    # we have plot 6+2*x dots
                    # so here we start to draw the figs f2 = 6+2*x+ free_num
                    f2 = 6 + 2 * g_num + free_num + 1  # because free_num is the index
                    free_dots[free_num].point_plot()
                    f_p = psa.make_dir(g_path, str(f2).zfill(2))
                    fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                plt.close()
        print('finished-image', img_id)
        img_id = img_id + 1
        return img_id

    reg_dot_num = 6
    global save_num, save_temp
    dirs = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # set_names = ['tp0','tp1', 'tp2','tp3','tp4','tp5']
    tp_nums = [0, 1, 2, 3]
    max_tp = max(tp_nums)
    set_names = ['tp' + str(x) for x in tp_nums]
    non_pair_num = max_dot_num - 2 * max_tp - reg_dot_num
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            np.random.shuffle(dirs)
            d = np.array(dirs[0])
            c = np.array([5, 5]) + np.random.rand(1)[0] * d
            reg = poly_convex_hull(c=c, aera_size=cv_size)
            temp.add_convex_hull_reg(reg)
            print('success_add_region')
            temp.add_in_ch_paired(pair_num=max_tp, pair_distance_list=[1.2])
            print('succeed add paired')
            temp.add_in_ch_non_pair(non_pair_num)
        except:
            if len(temp.item_list) >= 28:
                img_id = plot_exp_figs(img_id)
                save_num = save_example(temp, save_temp, save_num)
            continue

            # print(len(temp.item_list))
            # plt.show()
        else:
            img_id = plot_exp_figs(img_id)
            save_num = save_example(temp, save_temp, save_num)


def exp_color_pair_influence(cv_size, max_dot_num=30, exp_name='paired_color_influence', img_num=30):
    global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    dirs = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    gp_name = str(cv_size)
    for inside_dot_num in range(21):
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                np.random.shuffle(dirs)
                d = np.array(dirs[0])
                c = np.array([5, 5]) + np.random.rand(1)[0] * d
                r1 = poly_convex_hull(c=c, aera_size=cv_size)
                temp.add_convex_hull_reg(r1)
                print('success_add_region')
                temp.add_in_convex_hull_dots(inside_dot_num)
                # init_fig()
                # for d in temp.item_list:
                #     d.point_plot()
                # plt.show()
            except:
                continue
            else:
                init_fig()
                for d in temp.item_list:
                    d.point_plot()
                g_path = psa.make_dir(data_path, gp_name)
                f_p = psa.make_dir(g_path, str(6 + inside_dot_num).zfill(2))
                fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                plt.savefig(fig_name, edgecolor='black', facecolor='black')
                plt.close()
                print('finished-image', img_id)
                img_id = img_id + 1


def test_color_pn(max_dot_num=30, exp_name='color_test', img_num=30):
    # global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    color_rgb = [(0, 0, 0), (1, 1, 1)]
    color_more = np.random.randint(1, 255, (2, 3)) / 255
    color_more = color_more.tolist()
    color = ['rdcolor', 'bwcolor']
    for cid in range(2):
        gn = color[cid]
        g_path = psa.make_dir(data_path, gn)
        choose_color = [color_more, color_rgb][cid]
        for f2 in range(1, 31):
            img_id = 0
            f_p = psa.make_dir(g_path, str(f2).zfill(2))
            while img_id < img_num:
                temp = graph()
                try:
                    temp.add_dots(f2)
                    # init_fig()
                    # for d in temp.item_list:
                    #     d.point_plot()
                    # plt.show()
                except:
                    continue
                else:
                    plt.figure(figsize=(4, 4), facecolor='gray', edgecolor='gray', dpi=56)
                    plt.axis('off')
                    plt.xlim(0, 10)
                    plt.ylim(0, 10)
                    plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
                    half_dn = int(f2 / 2)
                    for dot in temp.item_list[:half_dn]:
                        # dot.point_plot(color='black')
                        dot.point_plot(color=choose_color[0])
                    for dot in temp.item_list[half_dn:]:
                        dot.point_plot(color=choose_color[1])
                    fig_name = os.path.join(f_p, str(img_id).zfill(3) + '.png')
                    # plt.show()
                    plt.savefig(fig_name, edgecolor='gray', facecolor='gray', dpi=56, figsize=(4, 4))
                    plt.close()
                    print('finished-image', img_id)
                    img_id = img_id + 1


def test_color_pn_516(max_dot_num=30, exp_name='color_test_516', img_num=30):
    # global save_num, save_temp
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    color_rgb = [(0, 0, 0), (1, 1, 1)]
    color_more = np.random.randint(1, 255, (2, 3)) / 255
    color_more = color_more.tolist()

    g_path_1 = psa.make_dir(data_path, 'hui')
    g_path_2 = psa.make_dir(data_path, 'hei')

    for f2 in range(1, 31):
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                temp.add_dots(f2)
            except:
                continue
            else:
                f_1 = psa.make_dir(g_path_1, str(f2).zfill(2))

                plt.figure(figsize=(4, 4), facecolor='gray', edgecolor='gray', dpi=56)
                plt.axis('off')
                plt.xlim(0, 10)
                plt.ylim(0, 10)
                plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
                half_dn = int(f2 / 2)
                for dot in temp.item_list[:half_dn]:
                    # dot.point_plot(color='black')
                    dot.point_plot(color='white')
                for dot in temp.item_list[half_dn:]:
                    dot.point_plot(color='black')
                fig_name = os.path.join(f_1, str(img_id).zfill(3) + '.png')
                # plt.show()
                plt.savefig(fig_name, edgecolor='gray', facecolor='gray', dpi=56, figsize=(4, 4))
                plt.close()

                #
                f_2 = psa.make_dir(g_path_2, str(f2).zfill(2))
                plt.figure(figsize=(4, 4), facecolor='black', edgecolor='black', dpi=56)
                plt.axis('off')
                plt.xlim(0, 10)
                plt.ylim(0, 10)
                plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0, wspace=0)
                half_dn = int(f2 / 2)
                for dot in temp.item_list:
                    # dot.point_plot(color='black')
                    dot.point_plot(color='white')

                fig_name = os.path.join(f_2, str(img_id).zfill(3) + '.png')
                # plt.show()
                plt.savefig(fig_name, edgecolor='black', facecolor='black', dpi=56, figsize=(4, 4))
                plt.close()

                print('finished-image', img_id)
                img_id = img_id + 1


def easy_inout(exp_name='easy_inout', inside_num=2, max_dot_num=24, img_num=2):
    global save_num, save_temp
    exp_dn = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24]
    axis_dn = [i for i in range(2, 25)]
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
            r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.6, 0.6))
            print('add region')
            temp.add_region(r1)
            # broken and outside add at one time!
            temp.slight_broken_reg_and_add_dots()
            temp.add_in_region_dots_for_slight_broken_reg(inside_num)
            temp.add_out_region_dots_for_slight_broken_reg(max_dot_num - inside_num)
            # temp.add_in_region_dots(1)
            print('add inside')
        except:
            print('fail broken')
            continue
        else:
            m1 = 'fix_dot'
            method_sp = psa.make_dir(data_path, m1)
            out_side_dots = temp.outside_dots.copy()
            idn = len(temp.inside_dots)
            for f2 in exp_dn:
                init_fig()
                for reg in temp.region_list:
                    plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                for dot in temp.inside_dots:
                    dot.point_plot()
                odn = f2 - idn
                # np.random.shuffle(out_side_dots)
                for i in range(odn):
                    out_side_dots[i].point_plot()
                group_name = 'cp_' + str(idn) + 'id'  # cp= complete
                gp = psa.make_dir(method_sp, group_name)
                f2_path = psa.make_dir(gp, str(f2).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                plt.close()
            for f2 in axis_dn:
                init_fig()
                for reg in temp.region_list:
                    for i in range(2):
                        plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                for dot in temp.inside_dots:
                    dot.point_plot()
                odn = f2 - idn
                np.random.shuffle(out_side_dots)
                for i in range(odn):
                    out_side_dots[i].point_plot()
                group_name = 'bk_' + str(idn) + 'id'  # bk==broken
                gp = psa.make_dir(method_sp, group_name)
                f2_path = psa.make_dir(gp, str(f2).zfill(2))
                f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                plt.savefig(f_name, edgecolor='black', facecolor='black')
                plt.close()
            m2 = 'ran_dot'
            method_sp = psa.make_dir(data_path, m2)
            for f2 in exp_dn:
                try_broken_trails = 0
                while True:
                    try:
                        temp.clear_outside_dots()
                        temp.add_out_region_dots_for_slight_broken_reg(f2 - idn)
                        print('add rd_dot')
                    except:
                        try_broken_trails += 1
                        if try_broken_trails > 1000:
                            print(int(try_broken_trails / 1000), 'k-trial')
                            raise broken_fail
                    else:
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.inside_dots:
                            dot.point_plot()
                        for dot in temp.outside_dots:
                            dot.point_plot()
                        group_name = 'complete' + str(idn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        plt.close()
                        break
            for f2 in axis_dn:
                try_broken_trails = 0
                while True:
                    try:
                        temp.clear_outside_dots()
                        temp.add_out_region_dots_for_slight_broken_reg(f2 - idn)
                        print('add rd_dot')
                    except:
                        try_broken_trails += 1
                        if try_broken_trails > 1000:
                            print(int(try_broken_trails / 1000), 'k-trial')
                            raise broken_fail
                    else:
                        init_fig()
                        for reg in temp.region_list:
                            for i in range(2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots:
                            dot.point_plot()
                        for dot in temp.outside_dots:
                            dot.point_plot()
                        group_name = 'broken' + str(idn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        plt.close()
                        break

            print('--------------------finished', img_id, 'figs----------------')
            img_id = img_id + 1

def IO_EXP2(exp_name='IO_EXP2', inside_num=2, img_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,1,-1)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
            r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.7, 0.7))
            print('add region')
            temp.add_region(r1)
            # broken and outside add at one time!
            temp.add_in_region_dots_for_slight_broken_reg(inside_num)
            # temp.add_in_region_dots(1)
            print('add inside')
        except:
            print('fail broken')
            continue
        else:
            m2 = 'ran_dot'
            method_sp = psa.make_dir(data_path, m2)
            for f2 in dot_nums:
                try_broken_trails = 0
                while True:
                    try:
                        temp.clear_outside_dots()
                        temp.add_out_region_dots_for_complete_reg(f2)
                        print('+0 add cp outside dot')
                    except:
                        try_broken_trails += 1
                        if try_broken_trails > 1000:
                            print(int(try_broken_trails / 1000), 'k-trial')
                            raise broken_fail
                    else:
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.outside_dots:
                            dot.point_plot()
                        gp = psa.make_dir(method_sp, 'cp_0id')
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        plt.close()
                        break

                try_broken_trails = 0
                while True:
                    try:
                        temp.clear_outside_dots()
                        temp.add_out_region_dots_for_complete_reg(f2 -inside_num)
                        print('+2 add cp outside dots ')
                    except:
                        try_broken_trails += 1
                        if try_broken_trails > 1000:
                            print(int(try_broken_trails / 1000), 'k-trial')
                            raise broken_fail
                    else:
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.inside_dots:
                            dot.point_plot()
                        for dot in temp.outside_dots:
                            dot.point_plot()
                        gp = psa.make_dir(method_sp, 'cp_2id')
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        plt.close()
                        break

                try_broken_trails = 0
                temp.slight_broken_reg_and_add_dots()
                while True:
                    try:
                        temp.clear_outside_dots()
                        temp.add_out_region_dots_for_slight_broken_reg(f2 - inside_num)
                        print('add rd_dot')
                    except:
                        try_broken_trails += 1
                        if try_broken_trails > 1000:
                            print(int(try_broken_trails / 1000), 'k-trial')
                            raise broken_fail
                    else:
                        init_fig()
                        for reg in temp.region_list:
                            for i in range(2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots:
                            dot.point_plot()
                        for dot in temp.outside_dots:
                            dot.point_plot()
                        gp = psa.make_dir(method_sp, 'bk_2id')
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        plt.close()
                        break
            print('--------------------finished', img_id, 'figs----------------')
            img_id = img_id + 1


def IO_EXP1(exp_name='IO_EXP1', inside_num=4, img_num=2):
    # do not have similar distribution when number increasing
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,3,-1)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    for f2 in dot_nums:
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
                r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.78, 0.78))
                print('add region')
                temp.add_region(r1)
                # broken and outside add at one time!
                temp.add_in_region_dots_for_slight_broken_reg(inside_num)
                # temp.add_in_region_dots(1)
                print('add 4 inside')
                temp.slight_broken_reg_and_add_dots()
                temp.add_out_region_dots_for_bk_cp_condition(f2)
                print('add cp outside dot')
            except:
                print('fail broken')
                continue
            else:
                m2 = 'fixed_pos'
                method_sp = psa.make_dir(data_path, m2)
                inside_dns = [4,3,2,1,0]
                for inside_dn in inside_dns:
                    # cp_X id
                    init_fig()
                    for reg in temp.region_list:
                        plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                    for dot in temp.inside_dots[:inside_dn]:
                        dot.point_plot()
                    for dot in temp.outside_dots[:f2 - inside_dn]:
                        dot.point_plot()
                    group_name = 'cp_'+str(inside_dn)+'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()
                    # bk_0id
                    # bk_2id
                    # bk_4id
                    init_fig()
                    for reg in temp.region_list:
                        for i in range(2):
                            plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                    for dot in temp.inside_dots[:inside_dn]:
                        dot.point_plot()
                    for dot in temp.outside_dots[:f2 - inside_dn]:
                        dot.point_plot()
                    group_name = 'bk_'+str(inside_dn)+'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()
                print('--------------------finished', img_id, 'figs----------------')
                img_id = img_id + 1

def IO_EXP1_constant_pos(exp_name='for_curves', inside_num=4, img_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,3,-1)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    # for f2 in dot_nums:
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
            r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.75, 0.75))
            print('add region')
            temp.add_region(r1)
            # broken and outside add at one time!
            temp.add_in_region_dots_for_slight_broken_reg(inside_num)
            # temp.add_in_region_dots(1)
            print('add 4 inside')
            temp.slight_broken_reg_and_add_dots()
            temp.add_out_region_dots_for_bk_cp_condition(max(dot_nums))
            print('add cp outside dot')
        except:
            print('fail broken')
            continue
        else:
            m2 = 'fixed_pos'
            method_sp = psa.make_dir(data_path, m2)
            inside_dns = [4,3,2,1,0]
            for inside_dn in inside_dns:
                for f2 in dot_nums:
                    if f2 < inside_dn:
                        continue
                    else:
                        # cp_X id
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'cp_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
                        # bk_0id
                        # bk_2id
                        # bk_4id
                        init_fig()
                        for reg in temp.region_list:
                            for i in range(2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'bk_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
            print('--------------------finished', img_id, 'figs----------------')
            img_id = img_id + 1

def produce_oval_pos():
    long_a = 1.75
    short_b = 1.25
    tag = True
    while tag:
        c1 = np.array([5, 5]) + 2.5*(1 - 2 * np.random.rand(2))
        c2 = np.array([5, 5]) + 2.5*(1 - 2 * np.random.rand(2))
        if np.linalg.norm(c1-c2)>2*long_a+0.5:
            tag = False
    d1 = np.random.rand(1) * 2 * np.pi
    d2 = np.random.rand(1) * 2 * np.pi
    r1 = oval(c=c1, a=long_a,b=short_b,dir=1.6)
    r2 = oval(c=c2, a=long_a,b=short_b,dir=0.8)
    return r1,r2

def ovals_controlled_pos(exp_name='for_ovals',  img_num=2,region_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(4,25)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            o1,o2 = produce_oval_pos()
            temp.add_region(o1)
            temp.add_region(o2)
            # init_fig()
            # for reg in temp.region_list:
            #     plt.plot(reg.bound[0], reg.bound[1], c=default_color)
            # plt.show()
            temp.add_inside_oval_dots_for_region(o1)
            temp.add_inside_oval_dots_for_region(o2)
            print('add region')
            temp.add_out_region_dots_for_complete_reg(max(dot_nums))

        except:
            print('fail broken')
            continue
        else:
            ## group 0 1 2 circle
            # pi_Xoval
            xoval = [2,1,0]
            for xo in xoval:
                group_name = str(2*xo)+'_inside'
                gp = psa.make_dir(data_path,group_name)
                init_fig()
                for reg in temp.region_list:
                    plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                if xo == 1:
                    for dot in o1.inside_point_list:
                        dot.point_plot()
                elif xo == 2:
                    for dot in o1.inside_point_list:
                        dot.point_plot()
                    for dot in o2.inside_point_list:
                        dot.point_plot()
                idn = 2*xo
                for f2 in dot_nums:
                    if f2<idn:
                        continue
                    else:
                        for dot in temp.outside_dots[:f2 - 2*xo]:
                            dot.point_plot()
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')

                    # plt.show()
                plt.close()
            print('--------------------finished', img_id, 'figs----------------')
            img_id = img_id + 1

def count_total_dis(pos_list):
    def dis(a, b):
        return np.sqrt(np.square(a[0] - b[0]) + np.square(a[1] - b[1]))

    total_dis = 0
    for i in range(len(pos_list) - 1):
        for j in range(i + 1, len(pos_list)):
            total_dis += dis(pos_list[i], pos_list[j])
    return total_dis
def exp_line_influence_aug(exp_name='random_line_dot', max_tp_num=3, img_num=100):
    # line 0--1-2-3 connect
    global save_num, save_temp
    cp = os.getcwd()
    dot_nums = [i for i in range(6,25)]
    dot_nums.sort(reverse=True)
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['tp' + str(i) for i in range(max_tp_num + 1)]

    for f2 in dot_nums:
        img_id=0
        while img_id < img_num:
            temp = graph()
            try:
                temp.add_lines(max_tp_num)
                temp.add_dots(f2)
            except:
                continue
            else:
                for tp_num in range(len(tp_groups)):
                    group_name = psa.make_dir(data_path, tp_groups[tp_num])
                    init_fig()
                    for line in temp.line_list:
                        line.line_plot()
                    for ld in temp.line_dots[:tp_num]:
                        for dot in ld:
                            dot.point_plot()

                    ref2 = f2 - 2*tp_num
                    for dot in temp.common_dots[:ref2]:
                        dot.point_plot()
                    f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()
                print('finished-figure-id', img_id)
                img_id = img_id + 1



def exp_line_influence_aug_constant_pos_random_line_length(exp_name='test', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, min_dn=5,max_dot_num=24, img_num=100):
    # line 0--1-2-3 connect
    line_lengths=[6]
    # en = ['without_color', 'with_color']
    line_styles = ['normal line','dash line','sigmoid curve','dash_curve','colored','colored_pair','no_line']
    line_styles = ['nl','dl','sc','dc','cl','cp','ps']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            line_length = np.ones(max_tp_num)*7+ (6*np.random.rand(max_tp_num) - 3)
            line_length = line_length*default_radius
            for ll in line_length:
                temp.add_lines(1,line_length=ll,attemp_num=10000)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None],['white','--']]
            for i in range(2):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color,linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()

            dct = [[control_color, None], ['white', None], ['white', '--'],['white', None],['white', '--']]
            for i in range(2,4):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):

                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:

                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list:
                        pl.curve_plot(color=color, linestyle=ls,cr=0.2)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()

            dct = [['white', None], ['white', '--'], ['white', None], ['white', '--'],[control_color, None]]
            for i in range(4,5):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path,gn+ tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color,linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            dct = [['white', None], ['white', '--'], ['white', None], ['white', '--'], [control_color, None],
                   [control_color,0],['white',0]]
            for i in range(5, 6):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                    # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        # pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot(color=color)
                        pl.p2.point_plot(color=color)
                    for pl in temp.line_list[tp_num:]:
                        pl.p1.point_plot(color='white')
                        pl.p2.point_plot(color='white')
                        # pl.line_plot(color=color, linestyle=ls)

                    f2_name = psa.make_dir(group_name, str(6).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 6):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + max_tp_num*2
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            for i in range(6, 7):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                    # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        # pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot(color=color)
                        pl.p2.point_plot(color=color)
                    # for pl in temp.line_list[tp_num:]:
                    #     pl.line_plot(color=color, linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1
def exp_line_influence_aug_constant_pos_random_line_length_without_control(exp_name='test', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, min_dn=6,max_dot_num=24, img_num=100):
    # line 0--1-2-3 connect
    line_lengths=[6]
    # en = ['without_color', 'with_color']
    line_styles = ['normal line',]
    line_styles = ['lc','ls']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            line_length = np.ones(max_tp_num)*7+ (6*np.random.rand(max_tp_num) - 3)
            line_length = line_length*default_radius
            for ll in line_length:
                temp.add_lines(1,line_length=ll,attemp_num=10000)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None],['white','--']]
            for i in range(1):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        # pl.line_plot(color=color,linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    if 2 * max_tp_num == min_dn:
                        # return
                        f2_name = psa.make_dir(group_name, str(2 * max_tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * max_tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * max_tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            for i in range(1):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[1]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        # pl.p1.point_plot()
                        # pl.p2.point_plot()
                    # for pl in temp.line_list[tp_num:]:
                        # pl.line_plot(color=color,linestyle=ls)
                        # pl.p1.point_plot()
                        # pl.p2.point_plot()
                    # if 2 * max_tp_num == min_dn:
                    #     # return
                    #     f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                    #     fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    #     plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()

            print('finished-figure-id', img_id)
            img_id = img_id + 1
def exp_line_influence_add_line(exp_name='test', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, min_dn=6,max_dot_num=24, img_num=100):
    # line 0--1-2-3 connect
    line_lengths=[6]
    # en = ['without_color', 'with_color']
    line_styles = ['normal line',]
    line_styles = ['nl',]
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            line_length = np.ones(max_tp_num)*7+ (6*np.random.rand(max_tp_num) - 3)
            line_length = line_length*default_radius
            for ll in line_length:
                temp.add_lines(1,line_length=ll,attemp_num=10000)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None],['white','--']]
            for i in range(1):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        # pl.p1.point_plot()
                        # pl.p2.point_plot()
                    # for pl in temp.line_list[tp_num:]:
                        # pl.line_plot(color=color,linestyle=ls)
                        # pl.p1.point_plot()
                        # pl.p2.point_plot()
                    # if 2 * max_tp_num == min_dn:
                    #     # return
                    #     f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                    #     fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    #     plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1
def exp_line_influence_aug_constant_pos(exp_name='test', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, min_dn=5,max_dot_num=24, img_num=100):
    # line 0--1-2-3 connect
    line_lengths=[1,2,3,4,5,6]
    # en = ['without_color', 'with_color']
    line_styles = ['normal line','dash line','sigmoid curve','dash_curve','colored','colored_pair','no_line']
    line_styles = ['nl','dl','sc','dc','cl','cp','ps']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None],['white','--']]
            for i in range(2):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color,linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()

            dct = [[control_color, None], ['white', None], ['white', '--'],['white', None],['white', '--']]
            for i in range(2,4):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):

                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:

                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list:
                        pl.curve_plot(color=color, linestyle=ls,cr=0.2)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()

            dct = [['white', None], ['white', '--'], ['white', None], ['white', '--'],[control_color, None]]
            for i in range(4,5):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path,gn+ tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color,linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            dct = [['white', None], ['white', '--'], ['white', None], ['white', '--'], [control_color, None],
                   [control_color,0],['white',0]]
            for i in range(5, 6):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                    # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        # pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot(color=color)
                        pl.p2.point_plot(color=color)
                    for pl in temp.line_list[tp_num:]:
                        pl.p1.point_plot(color='white')
                        pl.p2.point_plot(color='white')
                        # pl.line_plot(color=color, linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 6):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            for i in range(6, 7):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                gn = line_styles[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                    # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, gn+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        # pl.special_line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot(color=color)
                        pl.p2.point_plot(color=color)
                    # for pl in temp.line_list[tp_num:]:
                    #     pl.line_plot(color=color, linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1
def exp_line_influence_aug_constant_pos_longline(exp_name='test', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, min_dn=5,max_dot_num=24, img_num=100):
    # en = ['long_line', 'petro_line']
    line_styles = ['ll','pl']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num,line_length=2*default_line_lenth)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None]]
            pl_style =line_styles[0]
            for i in range(1):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                # s_path = stimuli_path[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, pl_style+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color,linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1

def plot_pair_ratio(pair, ratio):
    # plot a pair of dot from the center, dis off the center
    dis = pair[0].distance(pair[1])
    p1 = pair[0].array
    p2 = pair[1].array
    mid = (p1 + p2) / 2
    p1_new = mid + dis / 2 * get_direction(p1 - mid)*ratio
    p2_new = mid + dis / 2 * get_direction(p2 - mid)*ratio
    point(p1_new).point_plot()
    point(p2_new).point_plot()
def exp_line_influence_aug_constant_pos_longline_pt_line(exp_name='test', control_color=(0.9, 0.2, 0.4),
                                           max_tp_num=3, min_dn=5,max_dot_num=24, img_num=100):
    # en = ['long_line', 'petro_line']
    line_styles = ['ll','pl']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            line_length = np.ones(max_tp_num) * 8 + (4 * np.random.rand(max_tp_num) )
            line_length = line_length * default_radius
            for ll in line_length:
                temp.add_lines(1, line_length=ll, attemp_num=10000)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None]]
            pl_style =line_styles[0]
            for i in range(1):
            # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                # s_path = stimuli_path[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, pl_style+tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.line_plot(color=color, linestyle=ls)
                        pl.p1.point_plot()
                        pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color,linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()

            pl_style = line_styles[1]
            for i in range(1):
                # colored,normal,dash
                color = dct[i][0]
                ls = dct[i][1]
                # s_path = stimuli_path[i]
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                    # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(data_path, pl_style + tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.line_plot(color=color, linestyle=ls)
                        plot_pair_ratio(pair=(pl.p1, pl.p2), ratio=0.7)
                        # pl.p1.point_plot()
                        # pl.p2.point_plot()
                    for pl in temp.line_list[tp_num:]:
                        pl.line_plot(color=color, linestyle=ls)
                    if 2 * tp_num > min_dn:
                        f2_name = psa.make_dir(group_name, str(2 * tp_num).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + 2 * tp_num
                        if f2 > min_dn:
                            f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                            fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                            plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    plt.show()
                    plt.close()
            img_id = img_id + 1
def exp_line_influence_aug_near_pos_longline(exp_name='test', max_tp_num=3,max_dot_num=24, img_num=50):
    # en = ['without_color', 'with_color']
    control_dot_num = 2*max_tp_num
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['Clines' + str(i) for i in range(max_tp_num + 1)]
    img_id = 0
    larger_length = 1.8*default_line_lenth
    larger_plot_length = 1.5*default_line_lenth
    small_line_length = 0.8*default_line_lenth
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num,line_length=larger_length)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            dct = [['white',None]]
            for i in range(1):
            # colored,normal,dash
                s_path = data_path
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(s_path, tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.whole_special_line_plot(length=small_line_length,point_dis=small_line_length)
                    for pl in temp.line_list[tp_num:]:
                        pl.whole_special_line_plot(length=small_line_length, point_dis=larger_plot_length)

                    f2_name = psa.make_dir(group_name, str(control_dot_num).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - control_dot_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + control_dot_num

                        f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1
def exp_line_influence_aug_ww_line(exp_name='test', max_tp_num=3,max_dot_num=24, img_num=50):
    # en = ['without_color', 'with_color']
    control_dot_num = 2*max_tp_num
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    tp_groups = ['Clines' + str(i) for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num,line_length=default_line_lenth)
            temp.add_dots(max_dot_num)
        except:
            continue
        else:
            ww = []
            for i in range(1):
            # colored,normal,dash
                s_path = data_path
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(s_path, tp_groups[tp_num])
                    init_fig()
                    for pl in temp.line_list[:tp_num]:
                        pl.whole_special_line_plot(length=small_line_length,point_dis=small_line_length)
                    for pl in temp.line_list[tp_num:]:
                        pl.whole_special_line_plot(length=small_line_length, point_dis=larger_plot_length)

                    f2_name = psa.make_dir(group_name, str(control_dot_num).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - control_dot_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 + control_dot_num

                        f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1
def exp_line_influence_para_line(exp_name='test',max_tp_num=2, max_dot_num=24, img_num=50):
    # en = ['without_color', 'with_color']
    # line_styles = ['normal_line','no_line']
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['Clines' + str(i) for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_para_lines(max_tp_num,)
            temp.add_dots(max_dot_num-2*max_tp_num)
        except:
            continue
        else:
            dct = [['white',None]]
            for i in range(1):
            # colored,normal,dash
                s_path = data_path
                for tp_num in range(len(tp_groups)):
                    # for ll in line_lengths:
                        # group_name = psa.make_dir(s_path, 'len' + str(ll) + tp_groups[tp_num])
                    group_name = psa.make_dir(s_path, tp_groups[tp_num])
                    init_fig()
                    if tp_num==0:
                        for plp in temp.para_line_list:
                            plp[0].p1.point_plot()
                            plp[0].p2.point_plot()
                            plp[1].line_plot()
                    elif tp_num==1:
                        temp.para_line_list[0][0].p1.point_plot()
                        temp.para_line_list[0][0].p2.point_plot()
                        temp.para_line_list[0][0].line_plot()

                        temp.para_line_list[1][0].p1.point_plot()
                        temp.para_line_list[1][0].p2.point_plot()
                        temp.para_line_list[1][1].line_plot()
                    elif tp_num==2:
                        for plp in temp.para_line_list:
                            plp[0].p1.point_plot()
                            plp[0].p2.point_plot()
                            plp[0].line_plot()
                    else:
                        print('more than three lines--to be write')

                    f2_name = psa.make_dir(group_name, str(2*max_tp_num).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')
                    for f2_id in range(0, max_dot_num - 2 * max_tp_num):
                        dot = temp.common_dots[f2_id]
                        dot.point_plot()
                        f2 = f2_id + 1 +2*max_tp_num
                        f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                        fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                        plt.savefig(fig_name, edgecolor='black', facecolor='black')
                        # save_num = save_temp_fig(save_temp, save_num)
                        # plt.show()
                    # plt.show()
                    plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1

def IO_EXP_ALL_controlled_pos(exp_name='for_curves', inside_num=4, img_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,3,-1)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
            # r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.78, 0.78))  # 0.78,0.85
            r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.85, 0.85))
            print('add region')
            temp.add_region(r1)
            # broken and outside add at one time!
            temp.add_in_region_dots_for_slight_broken_reg(inside_num)
            # temp.add_in_region_dots(1)
            print('add 4 inside')
            temp.slight_broken_reg_and_add_dots(theta = np.pi / 6)
            temp.add_out_region_dots_for_bk_cp_condition(max(dot_nums))
            print('add cp outside dot')
        except:
            print('fail broken')
            continue
        else:
            # m2 = 'fixed_pos'
            # method_sp = psa.make_dir(data_path, m2)
            method_sp = data_path
            inside_dns = [4,3,2,1,0]

            for inside_dn in inside_dns:
                for f2 in dot_nums:
                    if f2 < inside_dn:
                        continue
                    else:
                        # cp_X id
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'it_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
                        # bk_0id
                        # bk_2id
                        # bk_4id
                        init_fig()
                        for reg in temp.region_list:
                            for i in range(2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'op_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()

                        init_fig()
                        for reg in temp.region_list:
                            for i in range(1,2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'us_' + str(inside_dn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()

                        init_fig()
                        # for reg in temp.region_list:
                        #     for i in range(1, 2):
                        #         plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'nc_' + str(inside_dn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
            print('--------------------finished', img_id, 'figs----------------')
            img_id = img_id + 1

def IO_EXP_ALL_controlled_pos_from_proximity_to_common_region(exp_name='PS_2_CR', inside_num=4, img_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,5,-1)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
            r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.78, 0.78))
            print('add region')
            temp.add_region(r1)
            # broken and outside add at one time!
            temp.add_in_region_dots_for_slight_broken_reg(inside_num)
            # temp.add_in_region_dots(1)
            print('add 4 inside')
            temp.slight_broken_reg_and_add_dots(theta = np.pi / 6)
            temp.add_out_region_pairs_for_bk_cp_condition(pair_num=3)
            temp.add_out_region_dots_for_bk_cp_condition(max(dot_nums)-6)
            print('add cp outside dot')
        except:
            print('fail broken')
            continue
        else:
            # m2 = 'fixed_pos'
            # method_sp = psa.make_dir(data_path, m2)
            method_sp = data_path
            inside_dns = [i for i in range(inside_num,-1,-1)]

            for inside_dn in inside_dns:
                for f2 in dot_nums:
                    if f2 < inside_dn:
                        continue
                    else:
                        # cp_X id
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        # 0-6 1-1+4 2-1+1+2 3-1+1+1
                        lp = 3 - inside_dn
                        for ps_line in temp.line_dots[:inside_dn]:
                            ps_line[0].point_plot()
                        for ps_line in temp.line_dots[inside_dn:]:
                            ps_line[0].point_plot()
                            ps_line[1].point_plot()
                        remain_dn = f2 - 6
                        for dot in temp.outside_dots[:remain_dn]:
                            dot.point_plot()
                        group_name = 'it_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
                        # bk_0id
                        # bk_2id
                        # bk_4id
                        init_fig()
                        for reg in temp.region_list:
                            for i in range(2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        # 0-6 1-1+4 2-1+1+2 3-1+1+1
                        lp = 3 - inside_dn
                        for ps_line in temp.line_dots[:inside_dn]:
                            ps_line[0].point_plot()
                        for ps_line in temp.line_dots[inside_dn:]:
                            ps_line[0].point_plot()
                            ps_line[1].point_plot()
                        remain_dn = f2 - 6
                        for dot in temp.outside_dots[:remain_dn]:
                            dot.point_plot()
                        group_name = 'op_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()

                        init_fig()
                        for reg in temp.region_list:
                            for i in range(1,2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        # 0-6 1-1+4 2-1+1+2 3-1+1+1
                        lp = 3 - inside_dn
                        for ps_line in temp.line_dots[:inside_dn]:
                            ps_line[0].point_plot()
                        for ps_line in temp.line_dots[inside_dn:]:
                            ps_line[0].point_plot()
                            ps_line[1].point_plot()
                        remain_dn = f2 - 6
                        for dot in temp.outside_dots[:remain_dn]:
                            dot.point_plot()
                        group_name = 'us_' + str(inside_dn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()

                        init_fig()
                        # for reg in temp.region_list:
                        #     for i in range(1, 2):
                        #         plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        # 0-6 1-1+4 2-1+1+2 3-1+1+1
                        lp = 3 - inside_dn
                        for ps_line in temp.line_dots[:inside_dn]:
                            ps_line[0].point_plot()
                        for ps_line in temp.line_dots[inside_dn:]:
                            ps_line[0].point_plot()
                            ps_line[1].point_plot()
                        remain_dn = f2 - 6
                        for dot in temp.outside_dots[:remain_dn]:
                            dot.point_plot()
                        group_name = 'nc_' + str(inside_dn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
            print('--------------------finished', img_id, 'figs----------------')
            img_id = img_id + 1
def IO_EXP_ALL_shuffle_pos(exp_name='changed_when_number_increased', inside_num=4, img_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,3,-1)]
    # exp_dn = [12]
    # dot_nums = exp_dn
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    inside_dns = [4, 3, 2, 1, 0]
    # thetas = [1,2,3,4]
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    # fixed theta
    for f2 in dot_nums:
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
                r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.78, 0.78))
                print('add region')
                temp.add_region(r1)
                temp.slight_broken_reg_and_add_dots(theta=np.pi / 6)
                print('opened region')
                temp.add_in_region_dots_for_slight_broken_reg(max(inside_dns))
                print('add inside:' + str(max(inside_dns)))
                temp.add_out_region_dots_for_bk_cp_condition(f2)
                print('add cp outside dot',f2)
            except:
                temp = graph()
            else:
                method_sp = data_path
                for inside_dn in inside_dns:
                    # cp_X id
                    init_fig()
                    for reg in temp.region_list:
                        plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                    for dot in temp.inside_dots[:inside_dn]:
                        dot.point_plot()
                    for dot in temp.outside_dots[:f2 - inside_dn]:
                        dot.point_plot()
                    group_name = 'it_' + str(inside_dn) + 'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()
                    init_fig()
                    for reg in temp.region_list:
                        for i in range(2):
                            plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                    for dot in temp.inside_dots[:inside_dn]:
                        dot.point_plot()
                    for dot in temp.outside_dots[:f2 - inside_dn]:
                        dot.point_plot()
                    group_name = 'op_' + str(inside_dn) + 'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()

                    init_fig()
                    for reg in temp.region_list:
                        for i in range(1, 2):
                            plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                    for dot in temp.inside_dots[:inside_dn]:
                        dot.point_plot()
                    for dot in temp.outside_dots[:f2 - inside_dn]:
                        dot.point_plot()
                    group_name = 'us_' + str(inside_dn) + 'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()

                    init_fig()
                    for dot in temp.inside_dots[:inside_dn]:
                        dot.point_plot()
                    for dot in temp.outside_dots[:f2 - inside_dn]:
                        dot.point_plot()
                    group_name = 'nc_' + str(inside_dn) + 'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()

                print('--------------------finished',f2,'----', img_id, 'figs----------------')
                img_id = img_id + 1
def IO_EXP_ALL_re_random_pos(exp_name='changed_when_number_and_idn_increased_', inside_num=4, img_num=2):
    global save_num, save_temp
    # dot_nums = [4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,3,-1)]

    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    inside_dns = [4, 3, 2, 1, 0]
    # thetas = [1,2,3,4]
    # tp_groups = [str(i)+'part'+'2d' for i in [0,1,2,4]]
    # fixed theta
    for f2 in dot_nums:
        img_id = 0
        while img_id < img_num:
            temp = graph()
            try:
                ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
                r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.78, 0.78))
                print('add region')
                temp.add_region(r1)
                temp.slight_broken_reg_and_add_dots(theta=np.pi / 6)
                print('opened region')

            except:
                temp = graph()
                continue
            else:
                idn_count = 0
            for inside_dn in inside_dns:
                try:
                    temp.clear_all_dots()
                    temp.add_in_region_dots_for_slight_broken_reg(inside_dn)
                    print('add inside:' + str(inside_dn))
                    temp.add_out_region_dots_for_bk_cp_condition(f2 - inside_dn)
                    print('add cp outside dot')
                except:
                    print('fail broken')
                    break
                else:
                    idn_count +=1
                    method_sp = data_path

                    # cp_X id
                    init_fig()
                    for reg in temp.region_list:
                        plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                    for dot in temp.inside_dots:
                        dot.point_plot()
                    for dot in temp.outside_dots:
                        dot.point_plot()
                    group_name = 'it_'+str(inside_dn)+'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()
                    init_fig()
                    for reg in temp.region_list:
                        for i in range(2):
                            plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                    for dot in temp.inside_dots:
                        dot.point_plot()
                    for dot in temp.outside_dots:
                        dot.point_plot()
                    group_name = 'op_'+str(inside_dn)+'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()

                    init_fig()
                    for reg in temp.region_list:
                        for i in range(1,2):
                            plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                    for dot in temp.inside_dots:
                        dot.point_plot()
                    for dot in temp.outside_dots:
                        dot.point_plot()
                    group_name = 'us_'+str(inside_dn)+'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()

                    init_fig()
                    for dot in temp.inside_dots:
                        dot.point_plot()
                    for dot in temp.outside_dots:
                        dot.point_plot()
                    group_name = 'nc_'+str(inside_dn)+'id'
                    gp = psa.make_dir(method_sp, group_name)
                    f2_path = psa.make_dir(gp, str(f2).zfill(2))
                    f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                    plt.savefig(f_name, edgecolor='black', facecolor='black')
                    # plt.show()
                    plt.close()

            if idn_count == 5:
                print('--------------------finished', img_id, 'figs----------------')
                img_id = img_id + 1
            else:
                idn_count = 0

def IO_EXP_ALL_random_pos(exp_name='changed_when_idn_increased', inside_num=4, img_num=2):
    global save_num, save_temp
    # dot_nums = [2,3,4,5,6,7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,18, 19, 20, 21, 22, 23, 24]
    dot_nums = [i for i in range(24,3,-1)]
    # dot_nums.sort(reverse=True)
    cp = os.getcwd()
    data_path = os.path.join(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    img_id = 0
    inside_dns = [4,3,2,1,0]
    while img_id < img_num:
        temp = graph()
        try:
            ct = np.array([5, 5]) + (1 - 2 * np.random.rand(2))
            r1 = easy_broken_four_bounds_region(ct, apply_change=(0, 0, 0.78, 0.78))
            print('add region')
            temp.add_region(r1)
            temp.slight_broken_reg_and_add_dots(theta=np.pi / 6)
            print('opened region')
        except:
            temp = graph()
            continue
        else:
            idn_count = 0
        # got one temp graph
        for inside_dn in inside_dns:
            try:
                temp.clear_all_dots()
                temp.add_in_region_dots_for_slight_broken_reg(inside_dn)
                print('add inside:'+str(inside_dn))

                temp.add_out_region_dots_for_bk_cp_condition(max(dot_nums)-inside_dn)
                print('add cp outside dot')
            except:
                print('fail broken')
                break
            else:
                method_sp = data_path
                for f2 in dot_nums:
                    if f2 < inside_dn:
                        continue
                    else:
                        # cp_X id
                        init_fig()
                        for reg in temp.region_list:
                            plt.plot(reg.bound[0], reg.bound[1], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'it_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
                        # bk_0id
                        # bk_2id
                        # bk_4id
                        init_fig()
                        for reg in temp.region_list:
                            for i in range(2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'op_'+str(inside_dn)+'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()

                        init_fig()
                        for reg in temp.region_list:
                            for i in range(1,2):
                                plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'us_' + str(inside_dn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()

                        init_fig()
                        # for reg in temp.region_list:
                        #     for i in range(1, 2):
                        #         plt.plot(reg.broken_bound_x[i], reg.broken_bound_y[i], c=default_color)
                        for dot in temp.inside_dots[:inside_dn]:
                            dot.point_plot()
                        for dot in temp.outside_dots[:f2 - inside_dn]:
                            dot.point_plot()
                        group_name = 'nc_' + str(inside_dn) + 'id'
                        gp = psa.make_dir(method_sp, group_name)
                        f2_path = psa.make_dir(gp, str(f2).zfill(2))
                        f_name = os.path.join(f2_path, str(img_id).zfill(3) + '.png')
                        plt.savefig(f_name, edgecolor='black', facecolor='black')
                        # plt.show()
                        plt.close()
                print('--------------------finished', str(img_id)+'idn'+str(inside_dn), 'figs----------------')
                idn_count+=1
        if idn_count == 5:
            img_id = img_id + 1
def exp_line_influence_aug_with_without_line(exp_name='test', max_tp_num=3,max_dot_num=24, img_num=100):


    fix_dn = 2 *max_tp_num
    global save_num, save_temp
    cp = os.getcwd()
    data_path = psa.make_dir(cp, 'data/remake')
    data_path = psa.make_dir(data_path, exp_name)
    # stimuli_path = [psa.make_dir(data_path,line_styles[i]) for i in range(len(line_styles))]
    tp_groups = ['G' + str(2*i)  for i in range(max_tp_num + 1)]
    img_id = 0
    while img_id < img_num:
        temp = graph()
        try:
            temp.add_lines(max_tp_num,line_length=default_line_lenth)
            temp.add_dots(max_dot_num-fix_dn)
        except:
            continue
        else:

            for tp_num in range(len(tp_groups)):
                group_name = psa.make_dir(data_path, 'ww'+tp_groups[tp_num])
                init_fig()
                for pl in temp.line_list[:tp_num]:
                    pl.special_line_plot()
                    pl.p1.point_plot()
                    pl.p2.point_plot()
                for pl in temp.line_list[tp_num:]:
                    pl.p1.point_plot()
                    pl.p2.point_plot()
                f2_name = psa.make_dir(group_name, str(fix_dn).zfill(2))
                fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                plt.savefig(fig_name, edgecolor='black', facecolor='black')
                for f2_id in range(0, max_dot_num - fix_dn):
                    dot = temp.common_dots[f2_id]
                    dot.point_plot()
                    f2 = f2_id + 1 + fix_dn

                    f2_name = psa.make_dir(group_name, str(f2).zfill(2))
                    fig_name = os.path.join(f2_name, str(img_id).zfill(3) + '.png')
                    plt.savefig(fig_name, edgecolor='black', facecolor='black')

                # plt.show()
                plt.close()
            print('finished-figure-id', img_id)
            img_id = img_id + 1

def cp():
    import shutil
    tar = 'data/remake/ctp_lineremake'
    src = 'data/remake/rd_length_lineremake'
    ss = 'll'
    for i in range(5):
        tp = tar+str(i)
        sp = src+str(i)
        for g in os.listdir(tp):
            if g[:2]==ss:
                shutil.copytree(os.path.join(tp,g),os.path.join(sp,g))

if __name__ == '__main__':
    # used



    # a = np.array([3 + 0.1 * i for i in range(16)])
    # cvsize = np.ceil(np.square(a)*np.pi)
    # stand = 46
    # cp()
    # a = input('wait')
    np.random.seed(2048)
    print('seed2048')
    # exp_line_influence_aug_constant_pos_random_line_length(exp_name='rd_length_line', max_dot_num=24, img_num=50)

    # exp_line_influence_aug_with_without_line(exp_name='just_connect', max_tp_num=1, max_dot_num=2, img_num=50)
    # exp_line_influence_aug_near_pos_longline(exp_name='near_line_dots',img_num=50)
    # exp_line_influence_para_line(exp_name='line_pos_changed')

    # IO_EXP_ALL_shuffle_pos(exp_name='changed_when_number_increased', inside_num=4, img_num=50)
    # IO_EXP_ALL_re_random_pos(exp_name='IO_rd_pos_rd_in_num', inside_num=4, img_num=50)

    # a = input('start remake???')
    #
    # # IO_EXP_ALL_random_pos(exp_name='test_io_rd', inside_num=4, img_num=50)
    # # exp_line_influence_aug_constant_pos_longline(max_dot_num=15)
    # # control_con_region_ref(cv_size_list=[40,44,48,52,56,60,64],exp_name='ct',img_num=1)
    i = [0,1,2,3,4,5,6,7,8,9]
    rm = ['remake'+str(x) for x in i]
    # # exp_line_influence_aug()
    # a = input('start remake???')
    # print(a)
    # exp_line_influence_aug_constant_pos_longline(exp_name='2022_rd_length_line', max_dot_num=24, img_num=50)
    for r in rm:
        print('-----------------------'+r+'-------------------------')
        # IO_EXP_ALL_re_random_pos(exp_name='IO_all_rd'+r, inside_num=4, img_num=50)
        # IO_EXP_ALL_controlled_pos(exp_name='IO_ctp_ALL_bigger'+r, inside_num=4, img_num=50)
        # IO_EXP_ALL_controlled_pos_from_proximity_to_common_region(inside_num=3, img_num=50)

        # ovals_controlled_pos(exp_name='IO_ovals_'+r,img_num=50)
        # exp_line_influence_aug_constant_pos_longline_pt_line(exp_name='2022_rd_length_line' + r, max_dot_num=24, img_num=50)
        # exp_line_influence_aug_constant_pos_random_line_length(exp_name='2022_rd_length_line' + r, max_dot_num=24, img_num=50)
        exp_line_influence_aug_constant_pos_random_line_length_without_control(exp_name='2022_rd_length_line_lcls' + r, max_dot_num=24, img_num=50)
        # exp_line_influence_add_line(exp_name='2022_rd_length_line_without_control' + r, max_dot_num=24, img_num=50)


#     exp_line_influence_aug_constant_pos_random_line_length(exp_name='rd_length_line'+r, max_dot_num=24, img_num=50)
    #
    # #     IO_EXP_ALL_random_pos(exp_name='DIF_id_rd_pos'+r, inside_num=4, img_num=50)
    #     # exp_line_influence_aug_constant_pos(exp_name='ctp_line'+r,max_dot_num=24,img_num=50)
    #     # exp_line_influence_aug_constant_pos_longline(exp_name='ctp_lone_line'+r,max_dot_num=24,img_num=50)
    #     IO_EXP_ALL_controlled_pos(exp_name='IO_ctp_ALL'+r, inside_num=4, img_num=50)
    #     # IO_EXP_ALL_random_pos(exp_name='theta_6_rd_IO'+r,inside_num=4, img_num=50)
    #
    # exp_line_influence_version_1(img_num=30,max_dot_num=30)
    #
    # # for r in rm:
    # #     IO_EXP1_constant_pos(exp_name='IO_EXP1_'+r, img_num=50)
    # #     IO_EXP0_constant_pos(exp_name='IO_EXP0_'+r, img_num=50)
    # #
    # # IO_EXP2(exp_name='IO_EXP2', inside_num=2, img_num=50)
    # # easy_inout(exp_name='easy_IO_extro2r', img_num=50)
    # # test_color_pn()
    # # test_color_pn_516()
    #
    # # nd = [0, 5, 10, 15, 20]
    # # nd.extend([i for i in range(20, 31)])
    # # nd.extend([i for i in range(32, 41, 2)])
    # # nd.extend([i for i in range(45, 71, 5)])
    # # nd = [x * default_radius / 10 for x in nd]
    # # paired_experiment_513(pair_dis_range_list=nd)
    #
    # # csvl = [40 +i*4 for i in range(7)]
    # # for cvs in csvl:
    # #     control_con_region_comp(cv_size=cvs)
    # # # exp_line_influence_version_1()
    # # # dis_set = [0.2+i*0.025 for i in range(13)]
    # # # dis_set.extend([0.55+i*0.05 for i in range(10)])
    # # # for dis in dis_set:
    # # #     constant_dis_example(exp_name='constant_dis',max_dot_num = 30,oc_dis=dis,img_num=30)
    # # # set_1(exp_name='rep_nasr_data',max_dot_num = 30,img_num=30)
    # # exp_inout_influence_version_0(exp_name='exp_IO_INF_100',inside_num = 2,max_dot_num = 30,img_num=100)
    # # # avg_disance_plot_calculate_min_cost()
    # # # connect_avg_disance_plot()
    # # # pair_dis_range_list = [0.02*i for i in range(16)]
    # # # pair_dis_range_list.extend([0.31 + 0.01 * i for i in range(20)])
    # # # pair_dis_range_list.extend([0.55 + 0.05 * i for i in range(14)])
    # # # pair_exp_in_control_cv(pair_dis_range_list=pair_dis_range_list,cv_size=56,max_dot_num=33,exp_name='ccv_paired_f',img_num=500)
    # # # # pair_exp_in_control_cv_comp()
