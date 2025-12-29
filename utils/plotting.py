import matplotlib.pyplot as plt
# 使用新模块导入，兼容性通过 compat_imports 处理
try:
    from core import analysis as ha_api
except ImportError:
    # 向后兼容：尝试旧导入
    try:
        import help_analysis_api as ha_api
    except ImportError:
        ha_api = None
import numpy as np
import matplotlib.colors as colors
import matplotlib.cm as cmx
def get_new_color(cpn,hp='hsv'):
    if cpn<=5:
        return ['gray','cyan','green','blue','red']
    else:
        scalarMap = init_color_map(0,cpn,hp)
        color = scalarMap.to_rgba([i for i in range(cpn)])
        return color
def get_color(cpn,hp='hsv'):
    r = ['black','green','blue','red']
    if cpn<=4:
        return r[:cpn]
    elif cpn ==5:
        return ['black','green','blue','yellow','red']
    else:
        scalarMap = init_color_map(0,cpn,hp)
        color = scalarMap.to_rgba([i for i in range(cpn)])
        return color
def init_color_map(vmin,vmax,cmap='gist_rainbow'):
    jet = cm = plt.get_cmap(cmap)
    cNorm = colors.Normalize(vmin=vmin, vmax=vmax)
    scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=jet)
    # c = scalarMap.to_rgba(i)
    return scalarMap
def init_gist_rainbow(vmin,vmax):
    jet = cm = plt.get_cmap('gist_rainbow')
    cNorm = colors.Normalize(vmin=vmin, vmax=vmax)
    scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=jet)
    # c = scalarMap.to_rgba(i)
    return scalarMap

def line_plot_df_unit_num_dis_mul_groups(df,pn_dict,groups,):
    # single unit's resp according to number distance
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    pns = list(pn_dict.keys())
    pns.sort()
    for pn in pns:
        pn_num = int(pn)
        units = pn_dict[pn]
        for unit in units:
            plt.figure()
            plt.title(unit+'-pn-'+str(pn_num))
            for group_name in groups:
                y_value = df.loc[g_dict[group_name], unit]
                gnl = len(group_name)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
                x_list = [x-pn_num for x in x_list]
                plt.plot(x_list, y_value, label=str(group_name))
            plt.legend()
            plt.show()

def line_plot_df_mean_unit_num_dis_mul_groups(df,groups,columns=None,move_center =True):
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    for pn in columns:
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
            plt.plot(x_list, y_value, label=str(group_name))
        plt.plot([0,0],[mi,m],c='black',linestyle="--")
        plt.legend(bbox_to_anchor=(1.05, 0), loc=3, borderaxespad=0)
        plt.show()
    if move_center:
        for pn in columns:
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
                plt.plot(x_list, y_value, label=str(group_name))
            plt.plot([0, 0], [mi, m], c='black', linestyle="--")
            plt.legend()
            plt.show()

def line_plot_df_mean_unit_num_dis_norm_mul_groups(df_input,groups,columns=None,move_center =True):
    ### move center , for ctrl group, the actually max numerosity could bedifferent from pnx, should shift the center to the max ind
    df = ha_api.normalize_in_group(df=df_input,groups=groups)
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    for pn in columns:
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
            plt.plot(x_list, y_value, label=str(group_name))
        plt.plot([0,0],[mi,m],c='black',linestyle="--")
        plt.legend()
        plt.show()
    if move_center:
        for pn in columns:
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
                plt.plot(x_list, y_value, label=str(group_name))
            plt.plot([0, 0], [mi, m], c='black', linestyle="--")
            plt.legend()
            plt.show()

def line_plot_df_mean_unit_all_num_dis_norm_mul_groups(df,groups,columns=None,move_center =True):
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
    norm_df = ha_api.normalize_in_group(df,groups=groups)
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
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name],x_list,y_value)

    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd])/len(dis_dict[nd]))
        plt.plot(num_dis,y_list,label=group_name)

        plt.title('numerical-distance')
        plt.plot([0, 0], [0, 1], c='black', linestyle="--")
        plt.legend()
        plt.show()
def store_num_dis(d,x,y):
    dk = list(d.keys())
    for k in x:
        if k not in dk:
            d[k] = []
    for i in range(len(x)):
        d[x[i]].append(y[i])
    return d

def line_plot_df_mean_unit_all_num_dis_mul_groups(df,groups,columns=None,move_center =True):
    if columns is None:
        columns = df.columns
    # the index group+factor ,or just factors(group=None)
    g_dict = ha_api.group_dict(groups, df.index.to_list())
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
                groups_dis_dict[group_name] = store_num_dis(groups_dis_dict[group_name],x_list,y_value)

    for group_name in groups:
        dis_dict = groups_dis_dict[group_name]
        num_dis = list(dis_dict.keys())
        num_dis.sort()
        y_list = []
        for nd in num_dis:
            y_list.append(sum(dis_dict[nd])/len(dis_dict[nd]))
        plt.plot(num_dis,y_list,label=group_name)

        plt.title('numerical-distance')
        plt.plot([0, 0], [0, 1], c='black', linestyle="--")
        plt.legend()
        plt.show()


def line_plot_df_unit_value_mul_groups(df, units=None, x_label=None, groups=None):
    if groups is None:
        groups = ['g0']
        g_dict = {}
        g_dict['g0'] = df.index.to_list()
    else:
        g_dict = ha_api.group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        plt.figure()
        plt.title(unit)
        for group_name in groups:
            y_value = df.loc[g_dict[group_name], unit]
            if x_label is None:
                gnl = len(group_name)
                x_list = [int(x[gnl:]) for x in g_dict[group_name]]
            else:
                x_list = x_label
            plt.plot(x_list, y_value, label=str(group_name))
        plt.legend()
        # plt.show()

def line_plot_df_unit_mul_trial_value_mul_groups(df, units=None, trial_num=30, groups=None):
    # 对一系列units，画出这些units的没trial unm作为gap的单张图的响应。

    if groups is None:
        groups = ['g0']
        g_dict = {}
        g_dict['g0'] = df.index.to_list()
    else:
        g_dict = ha_api.group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        plt.figure()
        plt.title(unit)
        for group_name in groups:
            y_value = df.loc[g_dict[group_name], unit]

            gl = len(group_name)
            x_factor = np.unique([int(x[gl:gl + 2]) for x in g_dict[group_name]])
            x_factor.sort()
            x_list = []
            for xfi in x_factor:
                xf = [i for i in range(xfi * trial_num, (xfi + 1) * trial_num)]
                x_list.extend(xf)
            plt.plot(x_list, y_value, label=str(group_name))
        plt.legend()
        plt.show()

def make_corr_df(df, groups, ):
    g_dict = ha_api.group_dict(groups, df.index)
    #     print(g_dict)
    gns = [len(g_dict[name]) for name in groups]
    ns = min(gns)
    se_ind = []
    for name in groups:
        gl = g_dict[name][:ns]
        se_ind.extend(gl)
    return df.loc[se_ind, :]

def scatter_plot_df_unit_value_mul_groups(df,units=None,x_label=None,groups=None):
    if groups is None:
        groups = ['g0']
        g_dict = {}
        g_dict['g0'] = df.index.to_list()
    else:
        g_dict = ha_api.group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        plt.figure()
        plt.title(unit)
        for group_name in groups:
            y_value = df.loc[g_dict[group_name],unit]
            if x_label is None:
                x_list = [int(x[-2:]) for x in g_dict[group_name]]
            else:
                x_list = x_label
            plt.scatter(x_list,y_value,label=str(group_name))
        plt.legend()
        plt.show()

def group_dict(groups,indexs):
    g_dict = {}
    for group_name in groups:
        t = len(group_name)
        g_dict[group_name] = [x for x in indexs if x[:t] == group_name]
    return g_dict
def scatter_plot_df_unit_value(df,units=None,x_label=None,groups=None):
    if groups is None:
        groups = ['g0']
        g_dict = {}
        g_dict['g0'] = df.index.to_list()
    else:
        g_dict = group_dict(groups, df.index.to_list())
    if units is None:
        units = list(df.columns)
    for unit in units:
        for group_name in groups:
            plt.figure()
            plt.title(unit)
            y_value = df.loc[g_dict[group_name],unit]
            if x_label is None:
                x_list = list(range(1, 1 + len(y_value)))
            else:
                x_list = x_label
            plt.scatter(x_list,y_value)
            plt.show()

