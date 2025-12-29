# _*_ coding:utf-8 _*_
import matplotlib.pyplot as plt
import numpy as np
import help_analysis_api as ha_api
import framework_api
from matplotlib.pyplot import MultipleLocator
from scipy.optimize import curve_fit
def fit_curves(curves):
    def gaussian(x,u,sigma,a):
        return np.exp(-np.square(x - u) / (2 * np.square(sigma))) * a
    asx = []
    cnum = len(curves)
    color = get_color(cnum)
    for i in range(cnum):
        cl = curves[i]
        x = cl[0]
        y = cl[1]
        p1,_ = curve_fit(gaussian,xdata=x,ydata=y)
        u=p1[0]
        y_pre = gaussian(x,u=p1[0],sigma=p1[1],a=p1[2])
        plt.scatter(x,y,marker='*',color=color[i])
        plt.plot(x,y_pre,color=color[i],label=cl[2])
        plt.plot([u,u],[0,max(y_pre)],linestyle='--',color=color[i],label='U='+str(u)[:4])
        asx.append(u)
    plt.legend()
    # plt.show()
    return asx

def population_tuning_curves(df, groups, pn_dict):
    color = get_color(len(groups))
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}
    pns = list(pn_dict.keys())
    for pn in pns:
        pn_num = int(pn)

        for unit in pn_dict[pn]:
            for group_name in groups:
                y_value = df.loc[g_dict[group_name], unit]
                gnl = len(group_name)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - pn_num for x in x_list]
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name], x_list, y_value)
    c = []
    i = 0
    max_y = -1
    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd]) / len(dis_dict[nd]))
        plt.plot(num_dis, y_list, label=group_name, color=color[i])
        max_y = max(max_y, max(y_list))
        i += 1
        c.append([num_dis, y_list, group_name])
    plt.plot([0, 0], [0, max_y], linestyle='--', color='gray')
    return c

def arndploter(exp_df, groups, pn_dict=None, g=None, pn_decisive_group=None):
    ind_end_group_plus_factor = len(groups[0]) + 2
    mean_df = ha_api.mean_df(df=exp_df, ind_end=ind_end_group_plus_factor)
    norm_mean_df = ha_api.normalize_in_group(mean_df)
    if pn_dict is None:
        # need exp pn_dict
        new_pn_dict = framework_api.create_pn_dict_ad_group(norm_mean_df, group=pn_decisive_group)
    else:
        new_pn_dict = ha_api.update_pn_dict(pn_dict, list(norm_mean_df.columns))
    mda, _ = ha_api.mean_df(df=norm_mean_df, dim=0, return_se=False, pn_dict=new_pn_dict)
    # c = plot_numerosity_all(mda,groups=groups)
    # line_plot_df_mean_unit_num_dis_mul_groups(mda, groups=groups)
    c = getnd(mda, groups=groups)
    return c


def arndploter_new(exp_df, groups, pn_dict=None, g=None, pn_decisive_group=None):
    ind_end_group_plus_factor = len(groups[0]) + 2
    mean_df = ha_api.mean_df(df=exp_df, ind_end=ind_end_group_plus_factor)
    norm_mean_df = ha_api.normalize_in_group(mean_df)
    if pn_dict is None:
        # need exp pn_dict
        new_pn_dict = framework_api.create_pn_dict_ad_group(norm_mean_df, group=pn_decisive_group)
    else:
        new_pn_dict = ha_api.update_pn_dict(pn_dict, list(norm_mean_df.columns))
    mda, _ = ha_api.mean_df(df=norm_mean_df, dim=0, return_se=False, pn_dict=new_pn_dict)
    c = plot_numerosity_all(mda, groups=groups)
    # line_plot_df_mean_unit_num_dis_mul_groups(mda, groups=groups)
    # c = getnd(mda, groups=groups)
    return c


def plot_numerosity(df, groups, columns=None):
    color = get_color(len(groups))
    if columns is None:
        columns = df.columns
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    for pn in columns:
        cid = 0
        m = 0
        mi = None
        pn_num = int(pn)
        plt.figure()
        plt.title('pn-' + str(pn_num))
        for group_name in groups:

            y_value = df.loc[g_dict[group_name], pn]
            gnl = len(group_name)
            if mi is None:
                mi = min(y_value)
            else:
                mi = mi if mi < min(y_value) else min(y_value)
            m = m if m > max(y_value) else max(y_value)
            x_list = [int(x[gnl:]) for x in g_dict[group_name]]
            plt.plot(x_list, y_value, label=str(group_name), color=color[cid])
            cid += 1
        plt.plot([pn_num, pn_num], [mi, m], c='black', linestyle="--", label='PN')
        plt.legend()
        x_locator = MultipleLocator(1)
        ax = plt.gca()
        ax.xaxis.set_major_locator(x_locator)
        plt.show()


def plot_numerosity_all(df, groups, columns=None):
    color = get_color(len(groups))
    if columns is None:
        columns = df.columns
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}
    for pn in columns:
        cid = 0
        m = 0
        mi = None
        pn_num = int(pn)
        plt.figure()
        plt.title('pn-' + str(pn_num))
        for group_name in groups:

            y_value = df.loc[g_dict[group_name], pn]
            gnl = len(group_name)
            if mi is None:
                mi = min(y_value)
            else:
                mi = mi if mi < min(y_value) else min(y_value)
            m = m if m > max(y_value) else max(y_value)
            x_list = [int(x[gnl:]) for x in g_dict[group_name]]
            plt.plot(x_list, y_value, label=str(group_name), color=color[cid])
            cid += 1

            x_list = [x - pn_num for x in x_list]
            groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name], x_list, y_value)

        plt.plot([pn_num, pn_num], [mi, m], c='black', linestyle="--", label='PN')
        plt.legend()
        x_locator = MultipleLocator(1)
        ax = plt.gca()
        ax.xaxis.set_major_locator(x_locator)
        # plt.show()
        plt.close()
    c = []
    i = 0
    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd]) / len(dis_dict[nd]))
        plt.plot(num_dis, y_list, label=group_name, color=color[i])
        i += 1
        c.append([num_dis, y_list, group_name])
    plt.plot([0, 0], [0, m], c='black', linestyle="--")
    # plt.legend()
    # plt.show()
    return c


def mean_df(df, dim=1, ind_start=1, return_se=0, return_std=0, ind_end=None, pn_dict=None):
    # dim = 1 , find the same index and calculate the avg
    # dim = 0 , input should include the dict of columns_list
    # ind_char use to dif the ind's
    # single index!
    # if ind_start is not given, start from 0, so default is 1.
    if dim:
        columns = df.columns
        avg_df = pd.DataFrame(columns=columns, dtype='float64')
        index_copy = df.index.copy()
        if ind_end is None:
            ind_end = len(index_copy[0])
        index = [x[ind_start - 1:ind_end] for x in df.index]
        df.index = index
        indexs = np.unique(index)
        for ind in indexs:
            avg_df.loc[ind, :] = df.loc[[ind], :].mean(axis=0)
        # re-store df's index
        df.index = index_copy
        return avg_df
    else:
        avg_df = pd.DataFrame(index=df.index, dtype='float64')
        pn_names = list(pn_dict.keys())
        for i in range(len(pn_names)):
            pn_name = pn_names[i]
            pn_units = pn_dict[pn_name]
            if len(pn_units) >= 1:
                dorig = df.loc[:][pn_units]
                columns = dorig.columns
                dorig['avg'] = dorig[columns].mean(axis=1)
                avg_df[pn_name] = dorig['avg']
        se = pd.DataFrame(index=df.index, dtype='float64')
        if return_se:
            for i in range(len(pn_names)):
                pn_name = pn_names[i]
                pn_units = pn_dict[pn_name]
                n_pu = len(pn_units)
                if len(pn_units) >= 1:
                    dorig = df.loc[:][pn_units]
                    columns = dorig.columns
                    dorig['std'] = dorig[columns].std(axis=1)
                    dorig['se'] = dorig['std'].div(np.sqrt(n_pu))
                    se[pn_name] = dorig['se']
        return avg_df, se


def plot_mean_all_numerosity(df, groups, pn_dict):
    color = get_color(len(groups))
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    groups_dis_dict = {}
    for gn in groups:
        groups_dis_dict[gn] = {}
    pns = list(pn_dict.keys())
    for pn in pns:
        pn_num = int(pn)

        for unit in pn_dict[pn]:
            for group_name in groups:
                y_value = df.loc[g_dict[group_name], unit]
                gnl = len(group_name)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x - pn_num for x in x_list]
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
        plt.plot(num_dis, y_list, label=group_name, color=color[i])
        i += 1
        c.append([num_dis, y_list, group_name])
    plt.plot([0, 0], [0, 1], c='black', linestyle="--")
    x_locator = MultipleLocator(1)
    ax = plt.gca()
    ax.xaxis.set_major_locator(x_locator)
    # plt.legend()
    # plt.show()
    return c


def line_plot_df_mean_unit_num_dis_mul_groups(df, groups, columns=None, move_center=True, pf='alex'):
    pa = 'figures/lot/'
    color = get_color(len(groups))
    cid = 0
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    for pn in columns:
        cid = 0
        m = 0
        mi = None
        pn_num = int(pn)
        plt.figure()
        plt.title('pn-' + str(pn_num))
        for group_name in groups:

            y_value = df.loc[g_dict[group_name], pn]
            gnl = len(group_name)
            if mi is None:
                mi = min(y_value)
            else:
                mi = mi if mi < min(y_value) else min(y_value)
            m = m if m > max(y_value) else max(y_value)
            x_list = [int(x[gnl:]) for x in g_dict[group_name]]
            x_list = [x - pn_num for x in x_list]
            plt.plot(x_list, y_value, label=str(group_name), color=color[cid])
            cid += 1
        plt.plot([0, 0], [mi, m], c='black', linestyle="--")
        plt.legend()
        x_locator = MultipleLocator(1)
        ax = plt.gca()
        ax.xaxis.set_major_locator(x_locator)
        # plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
        # plt.savefig(pa+pf+'ori_pn-'+str(pn_num)+'.eps',format='eps',dpi=300)
        # plt.savefig(pa+pf+'ori_pn-'+str(pn_num)+'.png',dpi=300)
        plt.show()
    if move_center:
        for pn in columns:
            cid = 0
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
                plt.plot(x_list, y_value, label=str(group_name), color=color[cid])
                cid += 1
            plt.plot([0, 0], [mi, m], c='black', linestyle="--")
            plt.legend()
            # plt.savefig(pa+pf+'shift_pn-'+str(pn_num)+'.eps',format='eps',dpi=300)
            # plt.savefig(pa+pf+'shift_pn-'+str(pn_num)+'.png',dpi=300)
            plt.show()


def get_color(cpn):
    r = ['black', 'green', 'blue', 'red']
    if cpn <= 4:
        return r[:cpn]
    elif cpn == 5:
        return ['black', 'green', 'blue', 'yellow', 'red']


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
        plt.plot(num_dis, y_list, label=group_name, color=color[i])
        i += 1
        c.append([num_dis, y_list, group_name])
    plt.plot([0, 0], [0, m], c='black', linestyle="--")
    return c


def group_sf(index, groups):
    ids = [x[len(groups[0]):] for x in index]
    ids = np.unique(ids)
    kn = []
    for i in ids:
        tag = True
        ckn = []
        for g in groups:
            gi = g + i
            if gi not in index:
                tag = False
            ckn.append(gi)
        if tag:
            kn.extend(ckn)
        kn.sort()
    return kn


def new_NDS(mean_df, groups, pn_dict=None, save_fig_name=None, max_nd=30, min_nd=-30,
            pn_decisive_group=None, save_path=None, nor_in_group=False):
    # NDS did not care the Truth of PN, The truth of PN decide by pn_dict,set search pn in some group by using pn_decisive_group
    # use the original pn by input pn_dict.
    # mean df for each group each unit, avg the resp of the imgs of same numerosity.
    if pn_dict is None:
        # need exp pn_dict
        pn_dict = framework_api.create_pn_dict_ad_group(mean_df, group=pn_decisive_group)
    pns = list(pn_dict.keys())
    # normalise the df
    if nor_in_group:
        norm_df = ha_api.normalize_in_group(mean_df, groups=groups)
    else:
        norm_df = ha_api.normalize_in_group(mean_df)
    pn_dict = ha_api.update_pn_dict(pn_dict, list(norm_df.columns))
    g_dict = ha_api.group_dict(groups, norm_df.index.to_list())
    groups_nds_dict = {}
    for gn in groups:
        groups_nds_dict[gn] = {}
        for i in range(min_nd, max_nd + 1):
            groups_nds_dict[gn][i] = []
    for group_name in groups:
        x_list = [int(x[len(group_name):]) for x in g_dict[group_name]]
        for pn in pns:
            pn_num = int(pn)
            x_axis = [x - pn_num for x in x_list]
            for unit in pn_dict[pn]:
                y = norm_df.loc[g_dict[group_name], unit]
                for nid in range(len(x_axis)):
                    groups_nds_dict[group_name][x_axis[nid]].append(y[nid])
    g_curve = {}
    for group_name in groups:
        g_curve[group_name] = [[], []]
        for i in range(min_nd, max_nd + 1):
            gnd = groups_nds_dict[group_name][i]
            if gnd != []:
                avg = sum(gnd) / len(gnd)
                g_curve[group_name][0].append(i)
                g_curve[group_name][1].append(avg)
    for g in groups:
        plt.plot(g_curve[g][0], g_curve[g][1], label=g)
    plt.legend()
    return g_curve


def get_sub_dict(adict, keys):
    cd = {}
    for k in keys:
        cd[k] = adict[k]
    return cd


# sb = get_sub_dict(pn_dict,['12','14'])
def store_num_dis(d, x, y):
    dk = list(d.keys())
    for k in x:
        if k not in dk:
            d[k] = []
    for i in range(len(x)):
        d[x[i]].append(y[i])
    return d


if __name__ == '__main__':
    import pandas as pd
    import pickle

    with open('ARND/alex_pn100_dict.pkl', 'rb') as f:
        pn_dict = pickle.load(f)
    curve_state = ['it', 'op', 'us', 'nc']

    ids = ['_0id', '_1id', '_2id', '_3id', '_4id']
    ac = []
    for i in range(4):
        exp_groups = [curve_state[i] + item for item in ids]
        cs_dp = 'ARND/' + curve_state[i] + 'IO_ctp_ALLremake1_alex_arnddf.csv'
        exp_df = pd.read_csv(cs_dp, index_col=0, header=0)
        curves = arndploter(exp_df=exp_df, groups=exp_groups, pn_dict=pn_dict)

        ac.append(curves)
    print(ac)

    # for i in range(len(curve_state)):
    #     exp_groups = [curve_state[i] + item for item in ids]
    #     exp_df = df[i]
    #     curves = arndploter(exp_df=exp_df, groups=exp_groups, pn_dict=pn_dict)