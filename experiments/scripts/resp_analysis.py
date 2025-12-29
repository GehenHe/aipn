import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import datetime as dt
import pingouin as pg
import os
from scipy.stats import pearsonr as psr
from scipy.optimize import curve_fit
import numpy as np
import help_analysis_api as ha_api
import framework_api
def store_num_dis(d, x, y):
    dk = list(d.keys())
    for k in x:
        if k not in dk:
            d[k] = []
    for i in range(len(x)):
        d[x[i]].append(y[i])
    return d
def get_color(cpn):
    r = ['black','green','blue','red']
    if cpn<=4:
        return r[:cpn]
    elif cpn ==5:
        return ['black','green','blue','yellow','red']
def getnd(df, groups, columns=None, move_center=True):
    color = get_color(len(groups))
    # the input df is the avg for same unit's same numerosity, then the avg of each unit was normalised
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    norm_df = ha_api.normalize_in_group(df)
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}

    if move_center:
        for pn in columns:
            m = None
            mi = None
            pn_num = int(pn)
            mc = pn_num
            for group_name in groups:
                y_value = norm_df.loc[g_dict[group_name], pn]
                gnl = len(group_name)
                if mi is None:
                    mi = min(y_value)
                    m = max(y_value)
                    yv = list(y_value)
                    indmc = yv.index(m)
                    gf = g_dict[group_name][indmc]
                    mc = int(gf[gnl:])
                else:
                    mi = mi if mi < min(y_value) else min(y_value)
                    m = m if m > max(y_value) else max(y_value)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - mc for x in x_list]
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name], x_list, y_value)
    c = []
    i = 0
    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd]) / len(dis_dict[nd]))
        plt.plot(num_dis, y_list, label=group_name,color=color[i])
        i+=1
        c.append([num_dis,y_list,group_name])
    plt.plot([0, 0], [0, m], c='black', linestyle="--")
    return c
def arndploter(exp_df,groups,pn_dict=None,g = None,pn_decisive_group=None):
    ind_end_group_plus_factor = len(groups[0]) + 2
    mean_df = ha_api.mean_df(df=exp_df, ind_end=ind_end_group_plus_factor)
    norm_mean_df = ha_api.normalize_in_group(mean_df)
    if pn_dict is None:
        # need exp pn_dict
        new_pn_dict = framework_api.create_pn_dict_ad_group(norm_mean_df, group=pn_decisive_group)
    else:
        new_pn_dict = ha_api.update_pn_dict(pn_dict,list(norm_mean_df.columns))
    mda, _ = ha_api.mean_df(df=norm_mean_df, dim=0, return_se=False, pn_dict=new_pn_dict)
    c = getnd(mda, groups=groups)
    return c

def line_plot_df_mean_unit_num_dis_mul_groups(df,groups,columns=None,move_center =True,pf = 'alex'):
    pa = 'figures/lot/'
    color = get_color(len(groups))
    cid = 0
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    for pn in columns:
        cid= 0
        m = 0
        mi = None
        pn_num = int(pn)
        plt.figure()
        plt.title('pn-'+str(pn_num))
        for group_name in groups:

            y_value = df.loc[g_dict[group_name], pn]
            gnl = len(group_name)
            if mi is None:
                mi = min(y_value)
            else:
                mi = mi if mi < min(y_value) else min(y_value)
            m = m if m>max(y_value) else max(y_value)
            x_list = [int(x[gnl:]) for x in g_dict[group_name]]
            x_list = [x-pn_num for x in x_list]
            plt.plot(x_list, y_value, label=str(group_name),color=color[cid])
            cid+=1
        plt.plot([0,0],[mi,m],c='black',linestyle="--")
        plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
        # plt.savefig(pa+pf+'ori_pn-'+str(pn_num)+'.eps',format='eps',dpi=300)
        # plt.savefig(pa+pf+'ori_pn-'+str(pn_num)+'.png',dpi=300)
        plt.show()
    if move_center:
        for pn in columns:
            cid=0
            m = None
            mi = None
            pn_num = int(pn)
            plt.figure()
            plt.title('pn-' + str(pn_num))
            mc = pn_num
            for group_name in groups:
                y_value = df.loc[g_dict[group_name], pn]
                gnl = len(group_name)
                if mi is None:
                    mi = min(y_value)
                    m = max(y_value)
                    yv = list(y_value)
                    indmc = yv.index(m)
                    gf = g_dict[group_name][indmc]
                    mc = int(gf[gnl:])
                else:
                    mi = mi if mi < min(y_value) else min(y_value)
                    m = m if m > max(y_value) else max(y_value)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - mc for x in x_list]
                plt.plot(x_list, y_value, label=str(group_name),color=color[cid])
                cid+=1
            plt.plot([0, 0], [mi, m], c='black', linestyle="--")
            plt.legend()
            # plt.savefig(pa+pf+'shift_pn-'+str(pn_num)+'.eps',format='eps',dpi=300)
            # plt.savefig(pa+pf+'shift_pn-'+str(pn_num)+'.png',dpi=300)
            plt.show()

def group_sf(index,groups):
    ids = [x[len(groups[0]):] for x in index]
    ids = np.unique(ids)
    kn = []
    for i in ids:
        tag = True
        ckn = []
        for g in groups:
            gi = g+i
            if gi  not in index:
                tag = False
            ckn.append(gi)
        if tag:
            kn.extend(ckn)
        kn.sort()
    return kn
def new_NDS(mean_df,groups,pn_dict=None,save_fig_name=None,max_nd=30,min_nd=-30,
                                    pn_decisive_group=None,save_path=None,nor_in_group=False):
    # NDS did not care the Truth of PN, The truth of PN decide by pn_dict,set search pn in some group by using pn_decisive_group
    # use the original pn by input pn_dict.
    # mean df for each group each unit, avg the resp of the imgs of same numerosity.
    if pn_dict is None:
        # need exp pn_dict
        pn_dict = framework_api.create_pn_dict_ad_group(mean_df, group=pn_decisive_group)
    pns = list(pn_dict.keys())
    # normalise the df
    if nor_in_group:
        norm_df = ha_api.normalize_in_group(mean_df,groups=groups)
    else:
        norm_df = ha_api.normalize_in_group(mean_df)
    pn_dict = ha_api.update_pn_dict(pn_dict,list(norm_df.columns))
    g_dict = ha_api.group_dict(groups, norm_df.index.to_list())
    groups_nds_dict = {}
    for gn in groups:
        groups_nds_dict[gn] = {}
        for i in range(min_nd,max_nd+1):
            groups_nds_dict[gn][i] = []
    for group_name in groups:
        x_list = [int(x[len(group_name):]) for x in g_dict[group_name]]
        for pn in pns:
            pn_num = int(pn)
            x_axis = [x - pn_num for x in x_list]
            for unit in pn_dict[pn]:
                y =  norm_df.loc[g_dict[group_name], unit]
                for nid in range(len(x_axis)):
                    groups_nds_dict[group_name][x_axis[nid]].append(y[nid])
    g_curve = {}
    for group_name in groups:
        g_curve[group_name] = [[],[]]
        for i in range(min_nd,max_nd+1):
            gnd = groups_nds_dict[group_name][i]
            if gnd != []:
                avg = sum(gnd)/len(gnd)
                g_curve[group_name][0].append(i)
                g_curve[group_name][1].append(avg)
    for g in groups:
        plt.plot(g_curve[g][0],g_curve[g][1],label=g)
    plt.legend()
    return g_curve
def get_sub_dict(adict,keys):
    cd = {}
    for k in keys:
        cd[k]=adict[k]
    return cd
# sb = get_sub_dict(pn_dict,['12','14'])



