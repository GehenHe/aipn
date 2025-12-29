def io_exp_plot(ign_del,io1,exp_groups=None,esti_num=12,cty = True):
    cpn = len(exp_groups)
#     scalarMap = init_color_map(0-int(cpn/2),int(1.5*cpn)-1,'Set1')
#     scalarMap = init_color_map(0,cpn-1,'Set1')
    color = pla.get_color(cpn)
    gn = len(exp_groups)
    plt.figure(figsize=(16,5),dpi=300)
    plt.subplot(121)
    pses = []
    bn = []
    for i in range(len(exp_groups)):
        if exp_groups is None:
            curve_name  = 'Group'+str(i)
        else:
            curve_name = exp_groups[i]
        bn.append(curve_name)
        aline = io1[i][ign_del]
        pse = ai_bebavior_api.s_fit_for_aline(axis_nums,aline,curve_name,log_scale=True,
                                              color=color[i])
        pses.append(pse)
    xt = list(axis_nums)
    xt.append(12)
    xt.sort()
    plt.xticks(np.log2(xt),xt)
    stp = np.log2(esti_num)
    plt.plot([stp,stp],[0,1],linestyle='--',label='actual dot num')
    plt.legend(loc='best')
    plt.subplot(122)
    x = [i for i in range(1,1+cpn)]
    y = [round(x[1],3) for x in pses]
    plt.plot([0,5],[12,12],linestyle='--',label = 'actual dot num')
    plt.bar(x=x, height=y, width=0.5,color=color)
    for xx, yy in zip(x, y):
        plt.text(xx, yy + 0.1, str(yy), ha='center')
    plt.xticks(x,bn)
#     plt.ylim(5,15)
    xmin = x[0]-0.5
    xmax = 7 if x[-1]<=7.5 else x[-1]+0.5
    plt.xlim(xmin,xmax)
    if cty:
        ymin = int(min(y)) - 2
        ymax = int(max(y)) + 6
        plt.ylim(ymin,ymax)
    return y

# import pickle
# import os
# # # import help_api
# import os
# import shutil
# def make_dir(pa, d):
#     patht = os.path.join(pa, d)
#     if not os.path.exists(patht):
#         os.mkdir(patht)
#     return patht
# ps = ['1pairs','2pairs','3pairs']
# for i in range(5):
#     sp = '/data3/AI/projects/oct/data/pair_dis_remake/704_max6r_ctr6rremake'+str(i+1)
#     # 0-50 0
#     tp = make_dir('/data3/AI/projects/oct/data/pair_dis_remake/','704_6r6r_remake'+str(i))
#     for p in ps:
#         spp = os.path.join(sp,p)
#         tpp = make_dir(tp,p)
#         for g in os.listdir(spp):
#             sppg = os.path.join(spp, g)
#             sppg = os.path.join(sppg, '12')
#             tppg = make_dir(tpp, g)
#             tppg = make_dir(tppg, '12')
#             for fi in range(50):
#                 src = os.path.join(sppg,str(fi).zfill(3)+'.png')
#                 tar = os.path.join(tppg,str(fi).zfill(3)+'.png')
#                 shutil.copy(src,tar)
#     spp = os.path.join(sp,'ctr6r')
#     tpp = make_dir(tp,'ctr6r')
#     for fn in os.listdir(spp):
#         sppg = os.path.join(spp, fn)
#         tppg = make_dir(tpp, fn)
#         for fi in range(50):
#             src = os.path.join(sppg,str(fi).zfill(3)+'.png')
#             tar = os.path.join(tppg,str(fi).zfill(3)+'.png')
#             shutil.copy(src,tar)
#
#
#     tp = make_dir('/data3/AI/projects/oct/data/pair_dis_remake/','704_6r6r_remake'+str(5+i))
#     for p in ps:
#         spp = os.path.join(sp,p)
#         tpp = make_dir(tp,p)
#         for g in os.listdir(spp):
#             sppg = os.path.join(spp, g)
#             sppg = os.path.join(sppg, '12')
#             tppg = make_dir(tpp, g)
#             tppg = make_dir(tppg, '12')
#             for fi in range(50,100):
#                 src = os.path.join(sppg,str(fi).zfill(3)+'.png')
#                 tar = os.path.join(tppg,str(fi-50).zfill(3)+'.png')
#                 shutil.copy(src,tar)
#     spp = os.path.join(sp,'ctr6r')
#     tpp = make_dir(tp,'ctr6r')
#     for fn in os.listdir(spp):
#         sppg = os.path.join(spp, fn)
#         tppg = make_dir(tpp, fn)
#         for fi in range(50,100):
#             src = os.path.join(sppg,str(fi).zfill(3)+'.png')
#             tar = os.path.join(tppg,str(fi-50).zfill(3)+'.png')
#             shutil.copy(src,tar)
#
#
# # pa = '/data3/AI/projects/oct/2022_results'
# # for f in os.listdir(pa):
# #     print('------------',f,'-----------------')
# #     fp= os.path.join(pa,f)
# #     with open(fp, 'rb') as file:
# #
# #         comp_result = pickle.load(file)
# #     # print(comp_result)
# #     for k,v in comp_result.items():
# #         print(k)
# #         print(v)
# #     print('------------------')
#
#
#
# # # #
# # # # import help_api
# # import os
# # import shutil
# # def make_dir(pa, d):
# #     patht = os.path.join(pa, d)
# #     if not os.path.exists(patht):
# #         os.mkdir(patht)
# #     return patht
# # sp = '/data3/AI/projects/oct/data/00_download'
# #
# # tp = '/data3/AI/projects/oct/data/remake/2022_rd_length_lineremake0'
# #
# # for sub_dir in os.listdir(tp):
# #
# #     name = 'io-'+sub_dir+'-12.png'
# #     path = os.path.join(tp,sub_dir)
# #     path = os.path.join(path,'12/027.png')
# #     shutil.copy(path,dst=os.path.join(sp,name))
# #
# #
# # # # # ps_p = '/data3/AI/projects/may/data/704_maxp7_ctr6r/'
# # # # # os.listdir(ps_p)
# # # # sp = '/data3/AI/projects/oct/visualization/pair_dis_exp_data/1pairs'
# # # # set_path = make_dir('/data3/AI/projects/oct/visualization/pair_dis_exp_data','light_12_1pair_25f')
# # # # g_list = ['0000','0250','0375', '0400', '0450', '0475', '0500', '0525', '0550', '0625', '0750', '0875', '1000', '1250', '1500',
# # # #               '1750', ]
# # # # # ns.extend([str(x).zfill(2) for x in range(2, 31, 2)])
# # # # for dis in g_list:
# # # #     figid=0
# # # #     tar_dis_path = make_dir(set_path,dis)
# # # #     src_gpath =  os.path.join(sp,dis)
# # # #     numpath = os.path.join(src_gpath, '12')
# # # #
# # # #     for f in os.listdir(numpath)[:25]:
# # # #         ori = os.path.join(numpath,f)
# # # #         shutil.copy(ori,os.path.join(tar_dis_path,f))
# # #         # figid+=1
# # # # tp = 'visualization/data'
# # # # os.mkdir(tp)
# # # # sp = '/data3/AI/projects/oct/data/remake/ctp_lineremake0/'
# # # # tarf = ['nlG0','nlG2','nlG4','nlG6',]
# # # #
# # # # for tf in tarf:
# # # #     kp = os.path.join(sp,tf)
# # # #     kp = os.path.join(kp,'12')
# # # #     ms = os.path.join(tp,tf+'_12')
# # # #     shutil.copytree(src=kp,dst=ms)
# # # #
# # # # tp = 'visualization/data'
# # # # sp = '/data3/AI/projects/oct/data/remake/IO_ctp_ALLremake0/fixed_pos'
# # # # tarf = ['it_0id','it_1id','it_2id','it_3id','it_4id','nc_0id','nc_1id','nc_2id','nc_3id','nc_4id']
# # # #
# # # # for tf in tarf:
# # # #     kp = os.path.join(sp,tf)
# # # #     kp = os.path.join(kp,'12')
# # # #     ms = os.path.join(tp,tf+'_12')
# # # #     shutil.copytree(src=kp,dst=ms)
# # # #
# # # sp = '/data3/AI/projects/may/data/exp_f50_rep10/55'
# # # numerosity_sets = make_dir('/data3/AI/projects/oct/data/','rep200f')
# # # # ns = ['01']
# # # # ns.extend([str(x).zfill(2) for x in range(2, 31, 2)])
# # # for group in os.listdir(sp):
# # #     src_gp = os.path.join(sp,group)
# # #     tar_gp = make_dir(numerosity_sets,group)
# # #     for num in os.listdir(src_gp):
# # #         # figid=0
# # #         src_numpath = os.path.join(src_gp,num)
# # #         tar_numpath = make_dir(tar_gp,num)
# # #         figs = os.listdir(src_numpath)
# # #         for f in [:200]:
# # #             ori = os.path.join(src_numpath,f)
# # #             shutil.copy(ori,os.path.join(tar_numpath,f))
# # #             # figid+=1
# # # #
# # # #
# # # #
# # # #
