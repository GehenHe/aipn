import pickle
import matplotlib.pyplot as plt
import torchvision.models as models
import ai_bebavior_api
import help_api
from api_jupyter import *
import os
import framework_api
max_or_80 = [True,False]
# max_or_80 = [False]
num_classes = 10
p_paired_method = 1

# def exp_PO_NS(exp_name,feature_model_names=None,pre_dir = './'):
#     exp_path = pre_dir+'resp_output/' + exp_name
#     if feature_model_names is None:
#         feature_model_names = os.listdir(exp_path)
#         feature_model_names = sorted(feature_model_names)
#     print(feature_model_names)
#     para_names = '2022_AP_50img_64x16_units'
#     acc_all = []
#     for feature_model_name in feature_model_names:
#         mp = pre_dir + 'resp_output/' + exp_name + '/' + feature_model_name + '/' + para_names
#         tr_situation = mp + '/results_for_transfer.pkl'
#         if os.path.exists(tr_situation):
#             with open(tr_situation, 'rb') as f:
#                 tr_si = pickle.load(f)
#                 acc_all.append(tr_si['val_list'])
#                 plt.plot(tr_si['val_list'], label=feature_model_name)
#     plt.legend()
#     # plt.show()
#     plt.close()
#     selected_acc = []
#     max_acc = []
#     for i, acl in enumerate(acc_all):
#         kl = np.abs(np.array(acl) - 0.8)
#         idx = np.argwhere(kl == min(kl))[0]
#         selected_acc.append(acl[idx[0]])
#         max_acc.append(max(acl))
#     # plt.show()
#     plt.close()
#     ak = {} #acc =80 model_dict
#     for i in range(len(selected_acc)):
#         ak[feature_model_names[i]] = acc_all[i].index(selected_acc[i])
#     print('exp_name = ', '\'' + str(exp_name) + '\'')
#     print('used_model_names = ', ak)
#     print('feature_model_names = ', list(ak.keys()))
#     plt.scatter([i for i in range(len(selected_acc))], selected_acc)
#     # plt.show()
#     plt.close()
#
#     ak_max = {}  # acc_max model dict
#     for i in range(len(selected_acc)):
#         ak_max[feature_model_names[i]] = acc_all[i].index(max(acc_all[i]))
#     print('exp_name = ', '\'' + str(exp_name) + '\'')
#     print('used_model_names = ', ak_max)
#     print('feature_model_names = ', list(ak_max.keys()))
#     plt.scatter([i for i in range(len(max_acc))], max_acc)
#     # plt.show()
#     plt.close()
#     # init parameters
#     pm = p_paired_method
#     use_img_num = 50
#     first_hidden_num = 64
#     second_hidden_num = 16
#     para_names = '2022_AP_' + str(use_img_num) + 'img_' + str(first_hidden_num) + 'x' + str(
#         second_hidden_num) + '_units'
#     class classifier(nn.Module):
#         def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
#             super(classifier, self).__init__()
#             self.layers = nn.Sequential(
#                 nn.Linear(in_features=input_dim, out_features=first_hidden_num, bias=True),
#                 nn.Dropout(drop_out_rate),
#                 nn.ReLU(),
#                 nn.Linear(in_features=first_hidden_num, out_features=second_hidden_num, bias=True),
#                 nn.Dropout(drop_out_rate),
#                 nn.ReLU(),
#                 nn.Linear(second_hidden_num, output_dim),
#                 nn.Softmax(dim=-1)
#             )
#
#         def forward(self, x):
#             x = self.layers(x)
#             return x
#     for feature_model_name in feature_model_names[:]:
#         np.random.seed(15)
#
#         model_dir = pre_dir+'resp_output/'+exp_name+'/'+feature_model_name+'/'+para_names
#
#         used_80_p = str(ak[feature_model_name]) + '_epoch.pkl'
#         acc_80 = 'acc_80'
#         save_ac80_dict = {}
#         save_ac80_dict_path = os.path.join(model_dir, acc_80 + '_expn_save.pkl')
#         save_ac80_500_dict = {}
#         save_ac80_500_path = os.path.join(model_dir, acc_80 + '_500expn_save.pkl')
#         if os.path.exists(save_ac80_dict_path):
#             break
#         else:
#             with open(save_ac80_dict_path, 'wb') as f:
#                 pickle.dump(save_ac80_dict, f)
#             f.close()
#             with open(save_ac80_500_path, 'wb') as f:
#                 pickle.dump(save_ac80_500_dict, f)
#             f.close()
#
#         used_max_p = str(ak_max[feature_model_name]) + '_epoch.pkl'
#         acc_max = 'acc_max'
#         save_acmax_dict = {}
#         save_acmax_dict_path = os.path.join(model_dir, acc_max + '_expn_save.pkl')
#         save_acmax_500_dict = {}
#         save_acmax_500_path = os.path.join(model_dir, acc_max + '_500expn_save.pkl')
#         if os.path.exists(save_acmax_dict_path):
#             break
#         else:
#             with open(save_acmax_dict_path, 'wb') as f:
#                 pickle.dump(save_acmax_dict, f)
#             f.close()
#             with open(save_acmax_500_path, 'wb') as f:
#                 pickle.dump(save_acmax_500_dict, f)
#             f.close()
#
#         # load models
#         ger_path = model_dir + '/ger_test_df.csv'
#         if os.path.exists(ger_path):
#             ger_df = pd.read_csv(ger_path, index_col=0, header=0)
#         else:
#             ger_df = pd.read_csv(pre_dir + 'resp_output/' + exp_name + '/' + feature_model_name + '/' + 'nasr_50df.csv',
#                                  index_col=0, header=0)
#         pn_units = list(ger_df.columns)
#
#         model_ac80_path = os.path.join(model_dir, used_80_p)
#         compare_ac80_model = classifier(len(pn_units) * 2, 2)
#         compare_ac80_model.load_state_dict(torch.load(model_ac80_path, map_location='cpu'))
#         compare_ac80_model.eval()
#
#         model_acmax_path = os.path.join(model_dir, used_max_p)
#         compare_acmax_model = classifier(len(pn_units) * 2, 2)
#         compare_acmax_model.load_state_dict(torch.load(model_acmax_path, map_location='cpu'))
#         compare_acmax_model.eval()
#
#         # set feature models # for acc 80 or acc max ,use the same feature model
#         feature_model = models.alexnet(num_classes=num_classes)
#         fmp = os.path.join(pre_dir+'feature_models/'+exp_name+'/',feature_model_name+'.pkl')
#         feature_model.load_state_dict(torch.load(fmp, map_location='cpu'))
#         set_layer_want = 12
#         # mp
#         fig_path = help_api.make_dir(model_dir,'simulation_fig')
#
#
#
#         # css = ['it_', 'op_', 'us_', 'nc_']
#         css = ['it_']
#         ag = ['it_0id', 'it_1id', 'it_2id', 'it_3id', 'it_4id',
#               # 'op_0id', 'op_1id', 'op_2id', 'op_3id', 'op_4id',
#               # 'us_0id', 'us_1id', 'us_2id', 'us_3id', 'us_4id',
#               # 'nc_0id', 'nc_1id', 'nc_2id', 'nc_3id', 'nc_4id'
#               ]
#
#         agn = [x[0] + x[3] for x in ag]
#         fig_name = 'io'
#         ##  all group
#         expgroups = ag
#         color = pla.get_color(len(expgroups))
#         axis_df_list = []
#         esti_df_list = []
#
#
#         io_save_p0 = []
#         io_save_p1 = []
#         io_aps = []
#         excep_count = 0
#         exp_io_data = []
#         for rmid in range(10):
#             print('--------------------------enclosed',str(rmid),'-----------------')
#             io1_data_path = '/data3/AI/projects/oct/data/remake/IO_ctp_ALLremake' + str(rmid)
#             if rmid < 5:
#                 io1_data_path = os.path.join(io1_data_path, 'fixed_pos')
#             axis_groups = [x+'0id' for x in css ]
#             axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
#             esti_nums = [12]
#
#             reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                  data_path=io1_data_path, select_units=pn_units,
#                                                                                  set_layer_want=set_layer_want,
#                                                                                  groups=axis_groups, factors=axis_nums)
#             axis_df_list.append(reio_axis)
#             reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                  data_path=io1_data_path, select_units=pn_units,
#                                                                                  set_layer_want=set_layer_want,
#                                                                                  groups=expgroups,
#                                                                                  factors=esti_nums)
#             esti_df_list.append(reio_esti)
#             io_p0_save = []
#             io_p1_save = []
#             delta_save = []
#             io_ap = []
#             relist_p0 = []
#             for cs in css:
#                 axis_group = cs + '0id'
#                 simualations = [cs + gdn for gdn in ['0id', '1id', '2id', '3id', '4id']]
#                 reio_cp12_p0 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
#                                                                            axis_nums=axis_nums, axis_group_head=axis_group,
#                                                                            esti_df=reio_esti, esti_num=12,
#                                                                            exp_group_heads=simualations, paired_method=p_paired_method)
#                 relist_p0.append(reio_cp12_p0)
#                 # reio_cp12_p1 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
#                 #                                                            axis_nums=axis_nums, axis_group_head=axis_group,
#                 #                                                            esti_df=reio_esti, esti_num=12,
#                 #                                                            exp_group_heads=simualations, paired_method=1)
#                 # relist_p1.append(reio_cp12_p1)
#                 try:
#                     y = io_exp_plot(0, reio_cp12_p0, exp_groups=simualations)
#                 except Exception as e:
#                     print(e)
#                     excep_count += 1
#                 else:
#                     plt.savefig(fig_path + '/' + cs + str(rmid) + 'p0.eps', format='eps', dpi=500)
#                     io_p0_save.extend(y)
#                     plt.title(axis_group)
#                     plt.close()
#                 # try:
#                 #     y = io_exp_plot(0, reio_cp12_p1, exp_groups=simualations)
#                 #     y, ap = io_exp_plot(0, reio_cp12_p1, exp_groups=simualations, return_ap=True)
#                 #     io_ap.append(ap)
#                 # except Exception as e:
#                 #     print(e)
#                 #     excep_count += 1
#                 # else:
#                 #     plt.savefig(fig_path + '/' + cs + str(rmid) + 'p1.eps', format='eps', dpi=500)
#                 #     io_p1_save.extend(y)
#                 #     plt.title(axis_group)
#                 #     plt.close()
#             io_aps.append(io_ap)
#             exp_io_data.append(relist_p0)
#             io_save_p0.append(io_p0_save)
#             # io_save_p1.append(io_p1_save)
#         print('exception happened ', excep_count, ' times')
#
#         save_dict['enclosed'] = [io_save_p0,io_save_p1]
#         save_500_dict['enclosed'] = exp_io_data
#         with open(save_500_path,'wb') as f:
#             pickle.dump(save_500_dict,f)
#         # plt.figure(dpi=250)
#         # sy = np.array(io_save_p1)
#         # x = [i for i in range(len(sy[0]))]
#         # y=sy.mean(axis=0)
#         # yerr=sy.std(axis=0)
#         # color=get_color(len(x))
#         # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
#         # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
#         # plt.xticks(x,expgroups,fontsize=4)
#         # plt.title('pmethod=1')
#         # plt.savefig(os.path.join(fig_path,'io_all.eps'),format='eps',dpi=500)
#         # plt.close()
#         #
#         # it = []
#         # for x in io_save_p0:
#         #     it.append(x)
#         # plt.figure(dpi=250)
#         # sy = np.array(it)
#         # x = [i for i in range(len(sy[0]))]
#         # y=sy.mean(axis=0)
#         # yerr=sy.std(axis=0)
#         # color=get_color(len(x))
#         # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
#         # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
#         # plt.xticks(x,expgroups,fontsize=4)
#         # plt.title('pmethod=0')
#         # plt.savefig(os.path.join(fig_path,'io_all.eps'),format='eps',dpi=500)
#         # plt.close()
#         # # 231 pairs
#         # ps_results = []
#         # ps123_aps = []
#         # exp_123_data = []
#         # for i in range(1,4):
#         #     pi_result =[]
#         #     psi_ap = []
#         #     psi_data = []
#         #     for rmid in range(10):
#         #         print('---------------------0-3 pairs distance', str(rmid), '-----------------')
#         #         massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake'+str(rmid)
#         #         pnum_path = massive_path +'/'+str(i)+'pairs'
#         #
#         #         exp_groups = os.listdir(pnum_path)
#         #         print(exp_groups)
#         #         esti_nums = [12]
#         #         esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#         #                              data_path=pnum_path,select_units= pn_units ,set_layer_want=set_layer_want,
#         #                                                 groups=exp_groups,factors=esti_nums)
#         #     #     all_pair_esti.append(esti_all)
#         #
#         #         axis_nums = [6,8,10,11,13,14,16,19,24]
#         #         axis_groups = ['m2_ctr6r']
#         #         df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#         #                      data_path=massive_path,select_units= pn_units ,set_layer_want=set_layer_want,
#         #                     groups=axis_groups, factors=axis_nums)
#         #
#         #         trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md,axis_df=df_axis,
#         #             axis_nums=axis_nums,axis_group_head=axis_groups[0], esti_df=esti_all,esti_num=12,
#         #                                                                 exp_group_heads=exp_groups,paired_method=0)
#         #         gn = [round(int(x)/250,2) for x in exp_groups]
#         #         group_names = [str(x)+'-r' for x in gn ]
#         #         print(gn)
#         # #         pse_xy = low_visual_cue_exp_plot(0,trial_result,group_names)
#         #         pse_xy,ap = low_visual_cue_exp_plot_ap(0,trial_result,group_names,return_ap=True)
#         #         pi_result.append(pse_xy)
#         #         psi_ap.append(ap)
#         #         psi_data.append(trial_result)
#         #     ps123_aps.append(psi_ap)
#         #     pi_result = [x[1] for x in pi_result]
#         #     ps_results.append(np.array(pi_result))
#         #     exp_123_data.append(psi_data)
#         #
#         # #
#         # save_dict['number_pairs'] = [ps_results,gn,group_names]
#         # save_500_dict['number_pairs'] = exp_123_data
#         # with open(save_500_path,'wb') as f:
#         #     pickle.dump(save_500_dict,f)
#         # print(ps_results)
#         # print(gn)
#         # print(group_names)
#         # pr = [x.mean(axis=0) for x in ps_results]
#         # for gi in range(pr[0].shape[0]):
#         #     plt.bar([1,2,3],[pr[0][gi],pr[1][gi],pr[2][gi]])
#         #     plt.close()
#         # oval_groups = ['0_inside','2_inside','4_inside']
#         # ##  all group
#         # expgroups = oval_groups
#         # color = pla.get_color(len(expgroups))
#         # axis_df_list = []
#         # esti_df_list = []
#         # oval_save = []
#         # oval_relist = []
#         # excep_count = 0
#         # oval_aps = []
#         # for rmid in range(10):
#         #     print('--------------------------IO ovals',str(rmid),'-----------------')
#         #
#         #     io1_data_path = '/data3/AI/projects/oct/data/remake/IO_ovals_remake'+str(rmid)
#         #     axis_groups=['0_inside']
#         #     axis_nums = [6,8,10,11,13,14,16,19,24]
#         #     esti_nums = [12]
#         #
#         #     reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#         #             data_path=io1_data_path,select_units= pn_units, set_layer_want=set_layer_want,
#         #                                                                          groups=axis_groups,factors=axis_nums)
#         #     axis_df_list.append(reio_axis)
#         #     reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#         #              data_path=io1_data_path,select_units= pn_units, set_layer_want=set_layer_want,groups=expgroups,
#         #                                                          factors=esti_nums)
#         #     esti_df_list.append(reio_esti)
#         #
#         #     reio_cp12 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md,axis_df=reio_axis,
#         #                  axis_nums=axis_nums,axis_group_head='0_inside', esti_df=reio_esti,esti_num=12,
#         #                 exp_group_heads=expgroups,paired_method=0)
#         #     oval_relist.append(reio_cp12)
#         #     try:
#         #         y,ap = io_exp_plot(0,reio_cp12,oval_groups,return_ap=True)
#         #         oval_aps.append(ap)
#         #     except Exception as e:
#         #         print (e)
#         #         excep_count+=1
#         #     else:
#         #         plt.savefig(fig_path+'/oval'+str(rmid)+'.eps',format='eps',dpi=500)
#         #         oval_save.append(y)
#         # print('exception happened ',excep_count,' times')
#         # #
#         # #
#         # save_dict['ovals'] = [oval_save]
#         # save_500_dict['ovals'] = oval_relist
#         #
#         # # plt.figure(dpi=250)
#         # sy = np.array(oval_save)
#         # x = [i for i in range(len(sy[0]))]
#         # y=sy.mean(axis=0)
#         # yerr=sy.std(axis=0)
#         # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
#         # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
#         # plt.xticks(x,expgroups)
#         # plt.title('pmethod=0')
#         # plt.savefig(os.path.join(fig_path,'ovals.eps'),format='eps',dpi=500)
#         # plt.close()
#         #
#         # print(oval_save)
#
#             # 1 pairs
#
#
#
#
#             sigmoids_pse_dis = []
#             p1_result = []
#             p0_result = []
#             exp_1ps_data = []
#             for rmid in range(10):
#                 print('--------------------------distance estimation', str(rmid), '-----------------')
#                 massive_path = '/data3/AI/projects/oct/data/pair_dis_rp10/614_maxexp_6r_minctr6rremake' + str(rmid)
#
#                 exp_groups = ['0000', '0125', '0250', '0375', '0500', '0625', '0750', '0875', '1000', '1125', '1250', '1375',
#                               '1500', '1625', '1750']
#                 print(exp_groups)
#                 esti_nums = [12]
#                 esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                     data_path=massive_path,
#                                                                                     select_units=pn_units,
#                                                                                     set_layer_want=set_layer_want,
#                                                                                     groups=exp_groups, factors=esti_nums)
#
#                 axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
#                 axis_groups = ['m2_ctr6r']
#                 df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                    data_path=massive_path,
#                                                                                    select_units=pn_units,
#                                                                                    set_layer_want=set_layer_want,
#                                                                                    groups=axis_groups, factors=axis_nums)
#
#                 # trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
#                 #                                                            axis_nums=axis_nums, axis_group_head=axis_groups[0],
#                 #                                                            esti_df=esti_all, esti_num=12,
#                 #                                                            exp_group_heads=exp_groups, paired_method=1)
#                 # sigmoids_pse_dis.append(trial_result)
#                 # gn = [round(int(x) / 250, 2) for x in exp_groups]
#                 # group_names = [str(x) + '-r' for x in gn]
#                 # print(gn)
#                 # pse_xy = low_visual_cue_exp_plot_ap(0, trial_result, group_names)
#                 # p1_result.append(pse_xy)
#                 trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
#                                                                            axis_nums=axis_nums, axis_group_head=axis_groups[0],
#                                                                            esti_df=esti_all, esti_num=12,
#                                                                            exp_group_heads=exp_groups, paired_method=p_paired_method)
#                 sigmoids_pse_dis.append(trial_result)
#                 gn = [round(int(x) / 250, 2) for x in exp_groups]
#                 group_names = [str(x) + '-r' for x in gn]
#                 print(gn)
#                 pse_xy = low_visual_cue_exp_plot_ap(0, trial_result, group_names)
#                 p0_result.append(pse_xy)
#                 exp_1ps_data.append(trial_result)
#
#             cp_human_result = [x[1] for x in p0_result]
#             plt.figure()
#             arr = np.array(cp_human_result)
#             plt.errorbar(x=gn, y=arr.mean(axis=0), yerr=arr.std(axis=0), fmt='o', ecolor='black', color='white')
#             plt.close()
#             save_dict['proximity'] = [p0_result, p1_result]
#             save_500_dict['proximity'] = exp_1ps_data
#             with open(save_500_path, 'wb') as f:
#                 pickle.dump(save_500_dict, f)
#
#             line_styles = ['nl', ]
#             gs = ['G0', 'G2', 'G4', 'G6']
#             line_groups = ['nlG0', 'nlG2', 'nlG4', 'nlG6',
#                            ]
#             line_save = []
#             fig_name = 'lines'
#             ## all group
#             expgroups = line_groups
#             color = pla.get_color(len(expgroups))
#             axis_df_list = []
#             esti_df_list = []
#             exp_save = line_save
#             excep_count = 0
#             exp_ct_data = []
#             for rmid in range(10):
#                 print('--------------------------connections', str(rmid), '-----------------')
#                 io1_data_path = '/data3/AI/projects/oct/data/remake/2022_rd_length_lineremake' + str(rmid)
#                 axis_groups = [x + 'G0' for x in line_styles]
#                 axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
#                 esti_nums = [12]
#
#                 reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                      data_path=io1_data_path,
#                                                                                      select_units=pn_units,
#                                                                                      set_layer_want=set_layer_want,
#                                                                                      groups=axis_groups, factors=axis_nums)
#                 axis_df_list.append(reio_axis)
#                 reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                      data_path=io1_data_path,
#                                                                                      select_units=pn_units,
#                                                                                      set_layer_want=set_layer_want,
#                                                                                      groups=expgroups,
#                                                                                      factors=esti_nums)
#                 esti_df_list.append(reio_esti)
#                 ls_save = []
#                 delta_save = []
#                 ct_relist = []
#                 for ls in line_styles:
#                     axis_group = ls + 'G0'
#                     simualations = [ls + gdn for gdn in ['G0', 'G2', 'G4', 'G6', ]]
#                     reio_cp12 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
#                                                                             axis_nums=axis_nums, axis_group_head=axis_group,
#                                                                             esti_df=reio_esti, esti_num=12,
#                                                                             exp_group_heads=simualations, paired_method=pm)
#                     ct_relist.append(reio_cp12)
#                     try:
#                         y = io_exp_plot(0, reio_cp12, exp_groups=simualations)
#                     except Exception as e:
#                         print(e, '--------------------------------------------------------------------')
#                         excep_count += 1
#                         ls_save.extend([0, 0, 0, 0])
#                     else:
#                         plt.savefig(fig_path + '/' + ls + str(rmid) + '.png', format='png', dpi=500)
#                         ls_save.extend(y)
#                 exp_save.append(ls_save)
#                 exp_ct_data.append(ct_relist)
#             print('exception happened ', excep_count, ' times')
#
#             save_dict['connected'] = line_save
#             save_500_dict['connected'] = exp_ct_data
#             with open(save_500_path, 'wb') as f:
#                 pickle.dump(save_500_dict, f)
#
#             with open(save_dict_path, 'wb') as f:
#                 pickle.dump(save_dict, f)
#             with open(save_500_path,'wb') as f:
#                 pickle.dump(save_500_dict,f)
#
#             ps_results = []
#             ps123_aps = []
#             ps123_sline = []
#             for rmid in range(10):
#                 massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake' + str(rmid)
#                 axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
#                 axis_groups = ['m2_ctr6r']
#                 df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                    data_path=massive_path,
#                                                                                    select_units=pn_units,
#                                                                                    set_layer_want=set_layer_want,
#                                                                                    groups=axis_groups,
#                                                                                    factors=axis_nums)
#                 pi_result = []
#                 psi_ap = []
#                 ps123_sline_rep = []
#                 for i in range(1, 4):
#                     print('---------------------0-3 pairs distance', str(rmid), '-----------------')
#                     pnum_path = massive_path + '/' + str(i) + 'pairs'
#                     # exp_groups = os.listdir(pnum_path)
#                     exp_groups = ['0500', '0625', '1250', '1500']
#                     print(exp_groups)
#                     esti_nums = [12]
#                     esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#                                                                                         data_path=pnum_path,
#                                                                                         select_units=pn_units,
#                                                                                         set_layer_want=set_layer_want,
#                                                                                         groups=exp_groups,
#                                                                                         factors=esti_nums)
#                     trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
#                                                                                axis_nums=axis_nums,
#                                                                                axis_group_head=axis_groups[0],
#                                                                                esti_df=esti_all, esti_num=12,
#                                                                                exp_group_heads=exp_groups,
#                                                                                paired_method=p_paired_method)
#                     ps123_sline_rep.append(trial_result)
#                     gn = [round(int(x) / 250, 2) for x in exp_groups]
#                     group_names = [str(x) + '-r' for x in gn]
#                     print(gn)
#                     # ps123_sline.append(trial_result)
#                     pse_xy, ap = low_visual_cue_exp_plot_ap(0, trial_result, group_names, return_ap=True)
#                     pi_result.append(pse_xy)
#                     psi_ap.append(ap)
#                 ps123_aps.append(psi_ap)
#                 ps123_sline.append(ps123_sline_rep)
#                 pi_result = [x[1] for x in pi_result]
#                 ps_results.append(np.array(pi_result))
#             save_dict['pairs123'] = [ps_results, gn, group_names]
#             save_500_dict['pairs123'] = ps123_sline
#
#             with open(save_dict_path, 'wb') as f:
#                 pickle.dump(save_dict, f)
#             with open(save_500_path, 'wb') as f:
#                 pickle.dump(save_500_dict, f)
#             # print(comp_result)
#
#             # drop
#             # ps_results = []
#             # ps123_aps = []
#             # ps123_sline = []
#             # for i in range(1, 4):
#             #     pi_result = []
#             #     psi_ap = []
#             #     for rmid in range(10):
#             #         print('---------------------0-3 pairs distance', str(rmid), '-----------------')
#             #         massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake' + str(rmid)
#             #         pnum_path = massive_path + '/' + str(i) + 'pairs'
#             #
#             #         exp_groups = os.listdir(pnum_path)
#             #         print(exp_groups)
#             #         esti_nums = [12]
#             #         esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#             #                                                                             data_path=pnum_path,
#             #                                                                             select_units=pn_units,
#             #                                                                             set_layer_want=set_layer_want,
#             #                                                                             groups=exp_groups,
#             #                                                                             factors=esti_nums)
#             #
#             #         axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
#             #         axis_groups = ['m2_ctr6r']
#             #         df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
#             #                                                                            data_path=massive_path,
#             #                                                                            select_units=pn_units,
#             #                                                                            set_layer_want=set_layer_want,
#             #                                                                            groups=axis_groups,
#             #                                                                            factors=axis_nums)
#             #
#             #         trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
#             #                                                                    axis_nums=axis_nums,
#             #                                                                    axis_group_head=axis_groups[0],
#             #                                                                    esti_df=esti_all, esti_num=12,
#             #                                                                    exp_group_heads=exp_groups,
#             #                                                                    paired_method=0)
#             #         gn = [round(int(x) / 250, 2) for x in exp_groups]
#             #         group_names = [str(x) + '-r' for x in gn]
#             #         print(gn)
#             #         #         pse_xy = low_visual_cue_exp_plot(0,trial_result,group_names)
#             #         ps123_sline.append(trial_result)
#             #         pse_xy, ap = low_visual_cue_exp_plot_ap(0, trial_result, group_names, return_ap=True)
#             #         pi_result.append(pse_xy)
#             #         psi_ap.append(ap)
#             #     ps123_aps.append(psi_ap)
#             #     pi_result = [x[1] for x in pi_result]
#             #     ps_results.append(np.array(pi_result))
#             # #
#             # save_dict['number_pairs'] = [ps_results, gn, group_names]
#             # save_500_dict['number_pairs'] = [ps123_sline]
#             #
#             # with open(save_dict_path, 'wb') as f:
#             #     pickle.dump(save_dict, f)
#             # with open(save_500_path, 'wb') as f:
#             #     pickle.dump(save_500_dict, f)

def exp_PO_NS_all(exp_name,feature_model_names=None,pre_dir = './'):
    exp_path = pre_dir+'resp_output/' + exp_name
    if feature_model_names is None:
        feature_model_names = os.listdir(exp_path)
        feature_model_names = sorted(feature_model_names)
    print(feature_model_names)
    para_names = '2022_AP_50img_64x16_units'
    acc_all = []
    for feature_model_name in feature_model_names:
        mp = pre_dir + 'resp_output/' + exp_name + '/' + feature_model_name + '/' + para_names
        tr_situation = mp + '/results_for_transfer.pkl'
        if os.path.exists(tr_situation):
            with open(tr_situation, 'rb') as f:
                tr_si = pickle.load(f)
                acc_all.append(tr_si['val_list'])
                plt.plot(tr_si['val_list'], label=feature_model_name)
    plt.legend()
    # plt.show()
    plt.close()
    selected_acc = []
    max_acc = []
    for i, acl in enumerate(acc_all):
        kl = np.abs(np.array(acl) - 0.8)
        idx = np.argwhere(kl == min(kl))[0]
        selected_acc.append(acl[idx[0]])
        max_acc.append(max(acl))
    # plt.show()
    plt.close()
    ak = {}
    for i in range(len(selected_acc)):
        ak[feature_model_names[i]] = acc_all[i].index(selected_acc[i])
    print('exp_name = ', '\'' + str(exp_name) + '\'')
    print('used_model_names = ', ak)
    print('feature_model_names = ', list(ak.keys()))
    plt.scatter([i for i in range(len(selected_acc))], selected_acc)
    # plt.show()
    plt.close()

    ak_max = {}
    for i in range(len(selected_acc)):
        ak_max[feature_model_names[i]] = acc_all[i].index(max(acc_all[i]))
    print('exp_name = ', '\'' + str(exp_name) + '\'')
    print('used_model_names = ', ak_max)
    print('feature_model_names = ', list(ak_max.keys()))
    plt.scatter([i for i in range(len(max_acc))], max_acc)
    # plt.show()
    plt.close()

    for feature_model_name in feature_model_names[:]:
        for used_max in max_or_80:
            np.random.seed(15)
            pm = p_paired_method
            use_img_num = 50
            first_hidden_num = 64
            second_hidden_num = 16
            para_names = '2022_AP_' + str(use_img_num) + 'img_' + str(first_hidden_num) + 'x' + str(
                second_hidden_num) + '_units'

            class classifier(nn.Module):
                def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
                    super(classifier, self).__init__()
                    self.layers = nn.Sequential(
                        nn.Linear(in_features=input_dim, out_features=first_hidden_num, bias=True),
                        nn.Dropout(drop_out_rate),
                        nn.ReLU(),
                        nn.Linear(in_features=first_hidden_num, out_features=second_hidden_num, bias=True),
                        nn.Dropout(drop_out_rate),
                        nn.ReLU(),
                        nn.Linear(second_hidden_num, output_dim),
                        nn.Softmax(dim=-1)
                    )

                def forward(self, x):
                    x = self.layers(x)
                    return x

            if used_max:
                used_model_names = ak_max
                used_model_acc = 'acc_max'
            else:
                used_model_names = ak
                used_model_acc = 'acc_80'
            print(used_model_acc, '****************************************************')
            use_model = True


            feature_model = models.alexnet(num_classes=num_classes)
            fmp = os.path.join(pre_dir+'feature_models/'+exp_name+'/',feature_model_name+'.pkl')
            feature_model.load_state_dict(torch.load(fmp, map_location='cpu'))
            set_layer_want = 12
            mp = pre_dir+'resp_output/'+exp_name+'/'+feature_model_name+'/'+para_names
            print('------------------------------------------',mp)
            # mp
            model_dir = mp
            ger_path = mp + '/ger_test_df.csv'
            if os.path.exists(ger_path):
                ger_df =  pd.read_csv(ger_path,index_col=0,header=0)
            else:
                ger_df = pd.read_csv(pre_dir+'resp_output/'+exp_name+'/'+feature_model_name+'/'+ 'nasr_50df.csv',index_col=0,header=0)
            pn_units = list(ger_df.columns)
            fig_path = help_api.make_dir(model_dir,'simulation_fig')

            if use_model:
                usd = str(used_model_names[feature_model_name])+'_epoch.pkl'
                model_path = os.path.join(model_dir, usd)
                compare_model = classifier(len(pn_units) * 2, 2)
                compare_model.load_state_dict(torch.load(model_path, map_location='cpu'))
                compare_model.eval()
                md = compare_model
                md_name = 'esti_model'
                save_dict = {}
                save_dict_path = os.path.join(mp, used_model_acc+'_expn_save.pkl')
                save_500_dict = {}
                save_500_path = os.path.join(mp, used_model_acc + '_500expn_save.pkl')
            # else:
            #     tr_situation = mp + '/gpu_training.pkl'
            #     if os.path.exists(tr_situation):
            #         with open(tr_situation,'rb') as f:
            #             tr_si = pickle.load(f)
            #         x = [i for i in range(1,len(tr_si['val_acc'])+1)]
            #         fig = plt.figure(dpi=600)
            #         fig, ax1 = plt.subplots()
            #         l1 = ax1.plot(x,tr_si['val_acc'],label='validation_accuracy',color='r')
            #         ax1.set_ylabel('accuracy', color='r',fontsize=18)
            #         # ax1.set_ylim((0.6,0.8))
            #         ax1.tick_params('y', colors='r')
            #         ax2 = ax1.twinx()
            #         l2 = ax2.plot(x,tr_si['tr_loss'],label='averaged_batch_training_loss',color='g')
            #         l3 = ax2.plot(x,tr_si['vl_loss'],label='averaged_batch_validation_loss',color='b')
            #         ax2.set_ylabel('loss', color='black')
            #         lines = l1+l2+l3
            #         # plt.plot([10,10],[0.4,0.9], linestyle='--',color='yellow')
            #         plt.legend(lines,[l.get_label() for l in lines],loc=7,fontsize=12)
            #         # fig.tight_layout()
            #         # plt.savefig('figures/_ac.png',dpi=300)
            #         plt.show()
            #         plt.savefig(os.path.join(fig_path,'for_dd_performance_ac.eps'),format='eps',dpi=600)
            #         print('max accuracy-----------------number of nodes',max(tr_si['val_acc']),ger_df.shape[1])
            #         best_model_id = tr_si['val_acc'].index(max(tr_si['val_acc']))
            #     model_path = os.path.join(model_dir,'a_best.pkl')
            #     compare_model = classifier(len(pn_units) * 2, 2)
            #     compare_model.load_state_dict(torch.load(model_path,map_location='cpu'))
            #     compare_model.eval()
            #     md = compare_model
            #     md_name = 'esti_model'
            #     save_dict = {}
            #     save_dict_path = os.path.join(mp,'expn_save.pkl')
            #     save_500_dict = {}
            #     save_500_path = os.path.join(mp, '500expn_save.pkl')
            if os.path.exists(save_500_path):
                break
            else:
                with open(save_dict_path, 'wb') as f:
                    pickle.dump(save_dict, f)
                f.close()
                with open(save_500_path,'wb') as f:
                    pickle.dump(save_500_dict,f)
                f.close()

                # css = ['it_', 'op_', 'us_', 'nc_']
                css = ['it_']
                ag = ['it_0id', 'it_1id', 'it_2id', 'it_3id', 'it_4id',
                      # 'op_0id', 'op_1id', 'op_2id', 'op_3id', 'op_4id',
                      # 'us_0id', 'us_1id', 'us_2id', 'us_3id', 'us_4id',
                      # 'nc_0id', 'nc_1id', 'nc_2id', 'nc_3id', 'nc_4id'
                      ]

                agn = [x[0] + x[3] for x in ag]
                fig_name = 'io'
                ##  all group
                expgroups = ag
                color = pla.get_color(len(expgroups))
                axis_df_list = []
                esti_df_list = []

                relist_p1 = []
                io_save_p0 = []
                io_save_p1 = []
                io_aps = []
                excep_count = 0
                exp_io_data = []
                for rmid in range(10):
                    print('--------------------------enclosed',str(rmid),'-----------------')
                    io1_data_path = '/data3/AI/projects/oct/data/remake/IO_ctp_ALLremake' + str(rmid)
                    if rmid < 5:
                        io1_data_path = os.path.join(io1_data_path, 'fixed_pos')
                    axis_groups = [x+'0id' for x in css ]
                    axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                    esti_nums = [12]

                    reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                         data_path=io1_data_path, select_units=pn_units,
                                                                                         set_layer_want=set_layer_want,
                                                                                         groups=axis_groups, factors=axis_nums)
                    axis_df_list.append(reio_axis)
                    reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                         data_path=io1_data_path, select_units=pn_units,
                                                                                         set_layer_want=set_layer_want,
                                                                                         groups=expgroups,
                                                                                         factors=esti_nums)
                    esti_df_list.append(reio_esti)
                    io_p0_save = []
                    io_p1_save = []
                    delta_save = []
                    io_ap = []
                    relist_p0 = []
                    for cs in css:
                        axis_group = cs + '0id'
                        simualations = [cs + gdn for gdn in ['0id', '1id', '2id', '3id', '4id']]
                        reio_cp12_p0 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
                                                                                   axis_nums=axis_nums, axis_group_head=axis_group,
                                                                                   esti_df=reio_esti, esti_num=12,
                                                                                   exp_group_heads=simualations, paired_method=p_paired_method)
                        relist_p0.append(reio_cp12_p0)
                        # reio_cp12_p1 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
                        #                                                            axis_nums=axis_nums, axis_group_head=axis_group,
                        #                                                            esti_df=reio_esti, esti_num=12,
                        #                                                            exp_group_heads=simualations, paired_method=1)
                        # relist_p1.append(reio_cp12_p1)
                        try:
                            y = io_exp_plot(0, reio_cp12_p0, exp_groups=simualations)
                        except Exception as e:
                            print(e)
                            excep_count += 1
                        else:
                            plt.savefig(fig_path + '/' + cs + str(rmid) + 'p0.eps', format='eps', dpi=500)
                            io_p0_save.extend(y)
                            plt.title(axis_group)
                            plt.close()
                        # try:
                        #     y = io_exp_plot(0, reio_cp12_p1, exp_groups=simualations)
                        #     y, ap = io_exp_plot(0, reio_cp12_p1, exp_groups=simualations, return_ap=True)
                        #     io_ap.append(ap)
                        # except Exception as e:
                        #     print(e)
                        #     excep_count += 1
                        # else:
                        #     plt.savefig(fig_path + '/' + cs + str(rmid) + 'p1.eps', format='eps', dpi=500)
                        #     io_p1_save.extend(y)
                        #     plt.title(axis_group)
                        #     plt.close()
                    io_aps.append(io_ap)
                    exp_io_data.append(relist_p0)
                    io_save_p0.append(io_p0_save)
                    # io_save_p1.append(io_p1_save)
                print('exception happened ', excep_count, ' times')

                save_dict['enclosed'] = [io_save_p0,io_save_p1]
                save_500_dict['enclosed'] = exp_io_data
                with open(save_500_path,'wb') as f:
                    pickle.dump(save_500_dict,f)
                # plt.figure(dpi=250)
                # sy = np.array(io_save_p1)
                # x = [i for i in range(len(sy[0]))]
                # y=sy.mean(axis=0)
                # yerr=sy.std(axis=0)
                # color=get_color(len(x))
                # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
                # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
                # plt.xticks(x,expgroups,fontsize=4)
                # plt.title('pmethod=1')
                # plt.savefig(os.path.join(fig_path,'io_all.eps'),format='eps',dpi=500)
                # plt.close()
                #
                # it = []
                # for x in io_save_p0:
                #     it.append(x)
                # plt.figure(dpi=250)
                # sy = np.array(it)
                # x = [i for i in range(len(sy[0]))]
                # y=sy.mean(axis=0)
                # yerr=sy.std(axis=0)
                # color=get_color(len(x))
                # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
                # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
                # plt.xticks(x,expgroups,fontsize=4)
                # plt.title('pmethod=0')
                # plt.savefig(os.path.join(fig_path,'io_all.eps'),format='eps',dpi=500)
                # plt.close()
                # # 231 pairs
                # ps_results = []
                # ps123_aps = []
                # exp_123_data = []
                # for i in range(1,4):
                #     pi_result =[]
                #     psi_ap = []
                #     psi_data = []
                #     for rmid in range(10):
                #         print('---------------------0-3 pairs distance', str(rmid), '-----------------')
                #         massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake'+str(rmid)
                #         pnum_path = massive_path +'/'+str(i)+'pairs'
                #
                #         exp_groups = os.listdir(pnum_path)
                #         print(exp_groups)
                #         esti_nums = [12]
                #         esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #                              data_path=pnum_path,select_units= pn_units ,set_layer_want=set_layer_want,
                #                                                 groups=exp_groups,factors=esti_nums)
                #     #     all_pair_esti.append(esti_all)
                #
                #         axis_nums = [6,8,10,11,13,14,16,19,24]
                #         axis_groups = ['m2_ctr6r']
                #         df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #                      data_path=massive_path,select_units= pn_units ,set_layer_want=set_layer_want,
                #                     groups=axis_groups, factors=axis_nums)
                #
                #         trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md,axis_df=df_axis,
                #             axis_nums=axis_nums,axis_group_head=axis_groups[0], esti_df=esti_all,esti_num=12,
                #                                                                 exp_group_heads=exp_groups,paired_method=0)
                #         gn = [round(int(x)/250,2) for x in exp_groups]
                #         group_names = [str(x)+'-r' for x in gn ]
                #         print(gn)
                # #         pse_xy = low_visual_cue_exp_plot(0,trial_result,group_names)
                #         pse_xy,ap = low_visual_cue_exp_plot_ap(0,trial_result,group_names,return_ap=True)
                #         pi_result.append(pse_xy)
                #         psi_ap.append(ap)
                #         psi_data.append(trial_result)
                #     ps123_aps.append(psi_ap)
                #     pi_result = [x[1] for x in pi_result]
                #     ps_results.append(np.array(pi_result))
                #     exp_123_data.append(psi_data)
                #
                # #
                # save_dict['number_pairs'] = [ps_results,gn,group_names]
                # save_500_dict['number_pairs'] = exp_123_data
                # with open(save_500_path,'wb') as f:
                #     pickle.dump(save_500_dict,f)
                # print(ps_results)
                # print(gn)
                # print(group_names)
                # pr = [x.mean(axis=0) for x in ps_results]
                # for gi in range(pr[0].shape[0]):
                #     plt.bar([1,2,3],[pr[0][gi],pr[1][gi],pr[2][gi]])
                #     plt.close()
                # oval_groups = ['0_inside','2_inside','4_inside']
                # ##  all group
                # expgroups = oval_groups
                # color = pla.get_color(len(expgroups))
                # axis_df_list = []
                # esti_df_list = []
                # oval_save = []
                # oval_relist = []
                # excep_count = 0
                # oval_aps = []
                # for rmid in range(10):
                #     print('--------------------------IO ovals',str(rmid),'-----------------')
                #
                #     io1_data_path = '/data3/AI/projects/oct/data/remake/IO_ovals_remake'+str(rmid)
                #     axis_groups=['0_inside']
                #     axis_nums = [6,8,10,11,13,14,16,19,24]
                #     esti_nums = [12]
                #
                #     reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #             data_path=io1_data_path,select_units= pn_units, set_layer_want=set_layer_want,
                #                                                                          groups=axis_groups,factors=axis_nums)
                #     axis_df_list.append(reio_axis)
                #     reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #              data_path=io1_data_path,select_units= pn_units, set_layer_want=set_layer_want,groups=expgroups,
                #                                                          factors=esti_nums)
                #     esti_df_list.append(reio_esti)
                #
                #     reio_cp12 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md,axis_df=reio_axis,
                #                  axis_nums=axis_nums,axis_group_head='0_inside', esti_df=reio_esti,esti_num=12,
                #                 exp_group_heads=expgroups,paired_method=0)
                #     oval_relist.append(reio_cp12)
                #     try:
                #         y,ap = io_exp_plot(0,reio_cp12,oval_groups,return_ap=True)
                #         oval_aps.append(ap)
                #     except Exception as e:
                #         print (e)
                #         excep_count+=1
                #     else:
                #         plt.savefig(fig_path+'/oval'+str(rmid)+'.eps',format='eps',dpi=500)
                #         oval_save.append(y)
                # print('exception happened ',excep_count,' times')
                # #
                # #
                # save_dict['ovals'] = [oval_save]
                # save_500_dict['ovals'] = oval_relist
                #
                # # plt.figure(dpi=250)
                # sy = np.array(oval_save)
                # x = [i for i in range(len(sy[0]))]
                # y=sy.mean(axis=0)
                # yerr=sy.std(axis=0)
                # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
                # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
                # plt.xticks(x,expgroups)
                # plt.title('pmethod=0')
                # plt.savefig(os.path.join(fig_path,'ovals.eps'),format='eps',dpi=500)
                # plt.close()
                #
                # print(oval_save)

                # 1 pairs
                sigmoids_pse_dis = []
                p1_result = []
                p0_result = []
                exp_1ps_data = []
                for rmid in range(10):
                    print('--------------------------distance estimation', str(rmid), '-----------------')
                    massive_path = '/data3/AI/projects/oct/data/pair_dis_rp10/614_maxexp_6r_minctr6rremake' + str(rmid)

                    exp_groups = ['0000', '0125', '0250', '0375', '0500', '0625', '0750', '0875', '1000', '1125', '1250', '1375',
                                  '1500', '1625', '1750']
                    print(exp_groups)
                    esti_nums = [12]
                    esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                        data_path=massive_path,
                                                                                        select_units=pn_units,
                                                                                        set_layer_want=set_layer_want,
                                                                                        groups=exp_groups, factors=esti_nums)

                    axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                    axis_groups = ['m2_ctr6r']
                    df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                       data_path=massive_path,
                                                                                       select_units=pn_units,
                                                                                       set_layer_want=set_layer_want,
                                                                                       groups=axis_groups, factors=axis_nums)

                    # trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                    #                                                            axis_nums=axis_nums, axis_group_head=axis_groups[0],
                    #                                                            esti_df=esti_all, esti_num=12,
                    #                                                            exp_group_heads=exp_groups, paired_method=1)
                    # sigmoids_pse_dis.append(trial_result)
                    # gn = [round(int(x) / 250, 2) for x in exp_groups]
                    # group_names = [str(x) + '-r' for x in gn]
                    # print(gn)
                    # pse_xy = low_visual_cue_exp_plot_ap(0, trial_result, group_names)
                    # p1_result.append(pse_xy)
                    trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                                                                               axis_nums=axis_nums, axis_group_head=axis_groups[0],
                                                                               esti_df=esti_all, esti_num=12,
                                                                               exp_group_heads=exp_groups, paired_method=p_paired_method)
                    sigmoids_pse_dis.append(trial_result)
                    gn = [round(int(x) / 250, 2) for x in exp_groups]
                    group_names = [str(x) + '-r' for x in gn]
                    print(gn)
                    pse_xy = low_visual_cue_exp_plot_ap(0, trial_result, group_names)
                    p0_result.append(pse_xy)
                    exp_1ps_data.append(trial_result)

                cp_human_result = [x[1] for x in p0_result]
                plt.figure()
                arr = np.array(cp_human_result)
                plt.errorbar(x=gn, y=arr.mean(axis=0), yerr=arr.std(axis=0), fmt='o', ecolor='black', color='white')
                plt.close()
                save_dict['proximity'] = [p0_result, p1_result]
                save_500_dict['proximity'] = exp_1ps_data
                with open(save_500_path, 'wb') as f:
                    pickle.dump(save_500_dict, f)

                line_styles = ['nl', ]
                gs = ['G0', 'G2', 'G4', 'G6']
                line_groups = ['nlG0', 'nlG2', 'nlG4', 'nlG6',
                               ]
                line_save = []
                fig_name = 'lines'
                ## all group
                expgroups = line_groups
                color = pla.get_color(len(expgroups))
                axis_df_list = []
                esti_df_list = []
                exp_save = line_save
                excep_count = 0
                exp_ct_data = []
                for rmid in range(10):
                    print('--------------------------connections', str(rmid), '-----------------')
                    io1_data_path = '/data3/AI/projects/oct/data/remake/2022_rd_length_lineremake' + str(rmid)
                    axis_groups = [x + 'G0' for x in line_styles]
                    axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                    esti_nums = [12]

                    reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                         data_path=io1_data_path,
                                                                                         select_units=pn_units,
                                                                                         set_layer_want=set_layer_want,
                                                                                         groups=axis_groups, factors=axis_nums)
                    axis_df_list.append(reio_axis)
                    reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                         data_path=io1_data_path,
                                                                                         select_units=pn_units,
                                                                                         set_layer_want=set_layer_want,
                                                                                         groups=expgroups,
                                                                                         factors=esti_nums)
                    esti_df_list.append(reio_esti)
                    ls_save = []
                    delta_save = []
                    ct_relist = []
                    for ls in line_styles:
                        axis_group = ls + 'G0'
                        simualations = [ls + gdn for gdn in ['G0', 'G2', 'G4', 'G6', ]]
                        reio_cp12 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
                                                                                axis_nums=axis_nums, axis_group_head=axis_group,
                                                                                esti_df=reio_esti, esti_num=12,
                                                                                exp_group_heads=simualations, paired_method=pm)
                        ct_relist.append(reio_cp12)
                        try:
                            y = io_exp_plot(0, reio_cp12, exp_groups=simualations)
                        except Exception as e:
                            print(e, '--------------------------------------------------------------------')
                            excep_count += 1
                            ls_save.extend([0, 0, 0, 0])
                        else:
                            plt.savefig(fig_path + '/' + ls + str(rmid) + '.png', format='png', dpi=500)
                            ls_save.extend(y)
                    exp_save.append(ls_save)
                    exp_ct_data.append(ct_relist)
                print('exception happened ', excep_count, ' times')

                save_dict['connected'] = line_save
                save_500_dict['connected'] = exp_ct_data
                with open(save_500_path, 'wb') as f:
                    pickle.dump(save_500_dict, f)

                with open(save_dict_path, 'wb') as f:
                    pickle.dump(save_dict, f)
                with open(save_500_path,'wb') as f:
                    pickle.dump(save_500_dict,f)

                ps_results = []
                ps123_aps = []
                ps123_sline = []
                for rmid in range(10):
                    massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake' + str(rmid)
                    axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                    axis_groups = ['m2_ctr6r']
                    df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                       data_path=massive_path,
                                                                                       select_units=pn_units,
                                                                                       set_layer_want=set_layer_want,
                                                                                       groups=axis_groups,
                                                                                       factors=axis_nums)
                    pi_result = []
                    psi_ap = []
                    ps123_sline_rep = []
                    for i in range(1, 4):
                        print('---------------------0-3 pairs distance', str(rmid), '-----------------')
                        pnum_path = massive_path + '/' + str(i) + 'pairs'
                        # exp_groups = os.listdir(pnum_path)
                        exp_groups = ['0500', '0625', '1250', '1500']
                        print(exp_groups)
                        esti_nums = [12]
                        esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                            data_path=pnum_path,
                                                                                            select_units=pn_units,
                                                                                            set_layer_want=set_layer_want,
                                                                                            groups=exp_groups,
                                                                                            factors=esti_nums)
                        trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                                                                                   axis_nums=axis_nums,
                                                                                   axis_group_head=axis_groups[0],
                                                                                   esti_df=esti_all, esti_num=12,
                                                                                   exp_group_heads=exp_groups,
                                                                                   paired_method=p_paired_method)
                        ps123_sline_rep.append(trial_result)
                        gn = [round(int(x) / 250, 2) for x in exp_groups]
                        group_names = [str(x) + '-r' for x in gn]
                        print(gn)
                        # ps123_sline.append(trial_result)
                        pse_xy, ap = low_visual_cue_exp_plot_ap(0, trial_result, group_names, return_ap=True)
                        pi_result.append(pse_xy)
                        psi_ap.append(ap)
                    ps123_aps.append(psi_ap)
                    ps123_sline.append(ps123_sline_rep)
                    pi_result = [x[1] for x in pi_result]
                    ps_results.append(np.array(pi_result))
                save_dict['pairs123'] = [ps_results, gn, group_names]
                save_500_dict['pairs123'] = ps123_sline

                with open(save_dict_path, 'wb') as f:
                    pickle.dump(save_dict, f)
                with open(save_500_path, 'wb') as f:
                    pickle.dump(save_500_dict, f)
                # print(comp_result)

                # drop
                # ps_results = []
                # ps123_aps = []
                # ps123_sline = []
                # for i in range(1, 4):
                #     pi_result = []
                #     psi_ap = []
                #     for rmid in range(10):
                #         print('---------------------0-3 pairs distance', str(rmid), '-----------------')
                #         massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake' + str(rmid)
                #         pnum_path = massive_path + '/' + str(i) + 'pairs'
                #
                #         exp_groups = os.listdir(pnum_path)
                #         print(exp_groups)
                #         esti_nums = [12]
                #         esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #                                                                             data_path=pnum_path,
                #                                                                             select_units=pn_units,
                #                                                                             set_layer_want=set_layer_want,
                #                                                                             groups=exp_groups,
                #                                                                             factors=esti_nums)
                #
                #         axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                #         axis_groups = ['m2_ctr6r']
                #         df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #                                                                            data_path=massive_path,
                #                                                                            select_units=pn_units,
                #                                                                            set_layer_want=set_layer_want,
                #                                                                            groups=axis_groups,
                #                                                                            factors=axis_nums)
                #
                #         trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                #                                                                    axis_nums=axis_nums,
                #                                                                    axis_group_head=axis_groups[0],
                #                                                                    esti_df=esti_all, esti_num=12,
                #                                                                    exp_group_heads=exp_groups,
                #                                                                    paired_method=0)
                #         gn = [round(int(x) / 250, 2) for x in exp_groups]
                #         group_names = [str(x) + '-r' for x in gn]
                #         print(gn)
                #         #         pse_xy = low_visual_cue_exp_plot(0,trial_result,group_names)
                #         ps123_sline.append(trial_result)
                #         pse_xy, ap = low_visual_cue_exp_plot_ap(0, trial_result, group_names, return_ap=True)
                #         pi_result.append(pse_xy)
                #         psi_ap.append(ap)
                #     ps123_aps.append(psi_ap)
                #     pi_result = [x[1] for x in pi_result]
                #     ps_results.append(np.array(pi_result))
                # #
                # save_dict['number_pairs'] = [ps_results, gn, group_names]
                # save_500_dict['number_pairs'] = [ps123_sline]
                #
                # with open(save_dict_path, 'wb') as f:
                #     pickle.dump(save_dict, f)
                # with open(save_500_path, 'wb') as f:
                #     pickle.dump(save_500_dict, f)

def exp_PO_NS_all_run_with_sp(exp_name,feature_model_names=None):
    exp_path = './resp_output/' + exp_name
    if feature_model_names is None:
        feature_model_names = os.listdir(exp_path)
        feature_model_names = sorted(feature_model_names)
    print(feature_model_names)
    para_names = '2022_AP_50img_64x16_units'
    acc_all = []
    for feature_model_name in feature_model_names:
        mp = './resp_output/' + exp_name + '/' + feature_model_name + '/' + para_names
        tr_situation = mp + '/results_for_transfer.pkl'
        if os.path.exists(tr_situation):
            with open(tr_situation, 'rb') as f:
                tr_si = pickle.load(f)
                acc_all.append(tr_si['val_list'])
                plt.plot(tr_si['val_list'], label=feature_model_name)
    plt.legend()
    # plt.show()
    plt.close()
    selected_acc = []
    max_acc = []
    for i, acl in enumerate(acc_all):
        kl = np.abs(np.array(acl) - 0.8)
        idx = np.argwhere(kl == min(kl))[0]
        selected_acc.append(acl[idx[0]])
        max_acc.append(max(acl))
    # plt.show()
    plt.close()
    ak = {}
    for i in range(len(selected_acc)):
        ak[feature_model_names[i]] = acc_all[i].index(selected_acc[i])
    print('exp_name = ', '\'' + str(exp_name) + '\'')
    print('used_model_names = ', ak)
    print('feature_model_names = ', list(ak.keys()))
    plt.scatter([i for i in range(len(selected_acc))], selected_acc)
    # plt.show()
    plt.close()

    ak_max = {}
    for i in range(len(selected_acc)):
        ak_max[feature_model_names[i]] = acc_all[i].index(max(acc_all[i]))
    print('exp_name = ', '\'' + str(exp_name) + '\'')
    print('used_model_names = ', ak_max)
    print('feature_model_names = ', list(ak_max.keys()))
    plt.scatter([i for i in range(len(max_acc))], max_acc)
    # plt.show()
    plt.close()

    for feature_model_name in feature_model_names[:]:
        for used_max in [True, False]:
            np.random.seed(15)
            pm = p_paired_method
            use_img_num = 50
            first_hidden_num = 64
            second_hidden_num = 16
            para_names = '2022_AP_' + str(use_img_num) + 'img_' + str(first_hidden_num) + 'x' + str(
                second_hidden_num) + '_units'

            class classifier(nn.Module):
                def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
                    super(classifier, self).__init__()
                    self.layers = nn.Sequential(
                        nn.Linear(in_features=input_dim, out_features=first_hidden_num, bias=True),
                        nn.Dropout(drop_out_rate),
                        nn.ReLU(),
                        nn.Linear(in_features=first_hidden_num, out_features=second_hidden_num, bias=True),
                        nn.Dropout(drop_out_rate),
                        nn.ReLU(),
                        nn.Linear(second_hidden_num, output_dim),
                        nn.Softmax(dim=-1)
                    )

                def forward(self, x):
                    x = self.layers(x)
                    return x

            if used_max:
                used_model_names = ak_max
                used_model_acc = 'acc_max'
            else:
                used_model_names = ak
                used_model_acc = 'acc_80'
            print(used_model_acc, '****************************************************')
            use_model = True


            num_classes = 1000
            feature_model = models.alexnet(num_classes=num_classes)
            fmp = os.path.join('./feature_models/'+exp_name+'/',feature_model_name+'.pkl')
            feature_model.load_state_dict(torch.load(fmp, map_location='cpu'))
            set_layer_want = 12
            mp = './resp_output/'+exp_name+'/'+feature_model_name+'/'+para_names
            print('------------------------------------------',mp)
            # mp
            model_dir = mp
            ger_path = mp + '/ger_test_df.csv'
            if os.path.exists(ger_path):
                ger_df =  pd.read_csv(ger_path,index_col=0,header=0)
            else:
                ger_df = pd.read_csv('./resp_output/'+exp_name+'/'+feature_model_name+'/'+ 'nasr_50df.csv',index_col=0,header=0)
            pn_units = list(ger_df.columns)
            fig_path = help_api.make_dir(model_dir,'simulation_fig')

            if use_model:
                usd = str(used_model_names[feature_model_name])+'_epoch.pkl'
                model_path = os.path.join(model_dir, usd)
                compare_model = classifier(len(pn_units) * 2, 2)
                compare_model.load_state_dict(torch.load(model_path, map_location='cpu'))
                compare_model.eval()
                md = compare_model
                md_name = 'esti_model'
                save_dict = {}
                save_dict_path = os.path.join(mp, used_model_acc+'_expn_save.pkl')
                save_500_dict = {}
                save_500_path = os.path.join(mp, used_model_acc + '_500expn_save.pkl')
            if os.path.exists(save_500_path):
                tag = False
                with open(save_500_path, 'rb') as f:
                    save_500_dict = pickle.load(f)
                    if 'pairs123' in save_500_dict.keys():
                        print('-------------exist+',save_500_path,'++++++++++++')
                        break
                    else:
                        tag = True
                f.close()
                if tag:
                    save_500_dict['pairs123'] = 'take_a_place'
                    with open(save_500_path,'wb') as f:
                        pickle.dump(save_500_dict,f)
                    f.close()
                with open(save_dict_path, 'rb') as f:
                    save_dict = pickle.load(f)
                f.close()

                ps_results = []
                ps123_aps = []
                ps123_sline = []

                for rmid in range(10):
                    massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake' + str(rmid)
                    axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                    axis_groups = ['m2_ctr6r']
                    df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                       data_path=massive_path,
                                                                                       select_units=pn_units,
                                                                                       set_layer_want=set_layer_want,
                                                                                       groups=axis_groups,
                                                                                       factors=axis_nums)
                    pi_result = []
                    psi_ap =[]
                    ps123_sline_rep = []
                    for i in range(1, 4):
                        print('---------------------0-3 pairs distance', str(rmid), '-----------------')
                        pnum_path = massive_path + '/' + str(i) + 'pairs'
                        # exp_groups = os.listdir(pnum_path)
                        exp_groups = ['0500','0625','1250','1500']
                        print(exp_groups)
                        esti_nums = [12]
                        esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                            data_path=pnum_path,
                                                                                            select_units=pn_units,
                                                                                            set_layer_want=set_layer_want,
                                                                                            groups=exp_groups,
                                                                                            factors=esti_nums)
                        trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                                                                                   axis_nums=axis_nums,
                                                                                   axis_group_head=axis_groups[0],
                                                                                   esti_df=esti_all, esti_num=12,
                                                                                   exp_group_heads=exp_groups,
                                                                                   paired_method=p_paired_method)
                        ps123_sline_rep.append(trial_result)
                        gn = [round(int(x) / 250, 2) for x in exp_groups]
                        group_names = [str(x) + '-r' for x in gn]
                        print(gn)
                        # ps123_sline.append(trial_result)
                        pse_xy, ap = low_visual_cue_exp_plot_ap(0, trial_result, group_names, return_ap=True)
                        pi_result.append(pse_xy)
                        psi_ap.append(ap)
                    ps123_aps.append(psi_ap)
                    ps123_sline.append(ps123_sline_rep)
                    pi_result = [x[1] for x in pi_result]
                    ps_results.append(np.array(pi_result))


                # for i in range(1, 4):
                #     pi_result = []
                #     psi_ap = []
                #     for rmid in range(10):
                #         print('---------------------0-3 pairs distance', str(rmid), '-----------------')
                #         massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake' + str(rmid)
                #         pnum_path = massive_path + '/' + str(i) + 'pairs'
                #
                #         exp_groups = os.listdir(pnum_path)
                #         print(exp_groups)
                #         esti_nums = [12]
                #         esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #                                                                             data_path=pnum_path,
                #                                                                             select_units=pn_units,
                #                                                                             set_layer_want=set_layer_want,
                #                                                                             groups=exp_groups,
                #                                                                             factors=esti_nums)
                #
                #         axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                #         axis_groups = ['m2_ctr6r']
                #         df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                #                                                                            data_path=massive_path,
                #                                                                            select_units=pn_units,
                #                                                                            set_layer_want=set_layer_want,
                #                                                                            groups=axis_groups,
                #                                                                            factors=axis_nums)
                #
                #         trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                #                                                                    axis_nums=axis_nums,
                #                                                                    axis_group_head=axis_groups[0],
                #                                                                    esti_df=esti_all, esti_num=12,
                #                                                                    exp_group_heads=exp_groups,
                #                                                                    paired_method=0)
                #         gn = [round(int(x) / 250, 2) for x in exp_groups]
                #         group_names = [str(x) + '-r' for x in gn]
                #         print(gn)
                #         #         pse_xy = low_visual_cue_exp_plot(0,trial_result,group_names)
                #         ps123_sline.append(trial_result)
                #         pse_xy, ap = low_visual_cue_exp_plot_ap(0, trial_result, group_names, return_ap=True)
                #         pi_result.append(pse_xy)
                #         psi_ap.append(ap)
                #     ps123_aps.append(psi_ap)
                #     pi_result = [x[1] for x in pi_result]
                #     ps_results.append(np.array(pi_result))
                #
                save_dict['pairs123'] = [ps_results, gn, group_names]
                save_500_dict['pairs123'] = ps123_sline

                with open(save_dict_path, 'wb') as f:
                    pickle.dump(save_dict, f)
                with open(save_500_path, 'wb') as f:
                    pickle.dump(save_500_dict, f)

# def exp_PO_NS_all_run_with_sp(exp_name,feature_model_names=None):
#     exp_path = './resp_output/' + exp_name
#
#
#     for feature_model_name in feature_model_names[:]:
#         for used_max in [True, False]:
#             np.random.seed(15)
#             pm = 0
#             use_img_num = 50
#             first_hidden_num = 64
#             second_hidden_num = 16
#             para_names = '2022_AP_' + str(use_img_num) + 'img_' + str(first_hidden_num) + 'x' + str(
#                 second_hidden_num) + '_units'
#
#             class classifier(nn.Module):
#                 def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
#                     super(classifier, self).__init__()
#                     self.layers = nn.Sequential(
#                         nn.Linear(in_features=input_dim, out_features=first_hidden_num, bias=True),
#                         nn.Dropout(drop_out_rate),
#                         nn.ReLU(),
#                         nn.Linear(in_features=first_hidden_num, out_features=second_hidden_num, bias=True),
#                         nn.Dropout(drop_out_rate),
#                         nn.ReLU(),
#                         nn.Linear(second_hidden_num, output_dim),
#                         nn.Softmax(dim=-1)
#                     )
#
#                 def forward(self, x):
#                     x = self.layers(x)
#                     return x
#
#             if used_max:
#
#                 used_model_acc = 'acc_max'
#             else:
#                 used_model_acc = 'acc_80'
#             print(used_model_acc, '****************************************************')
#             use_model = True
#
#             mp = './resp_output/'+exp_name+'/'+feature_model_name+'/'+para_names
#             print('------------------------------------------',mp)
#             # mp
#             model_dir = mp
#             ger_path = mp + '/ger_test_df.csv'
#
#             fig_path = help_api.make_dir(model_dir,'simulation_fig')
#
#
#             save_dict = {}
#             save_dict_path = os.path.join(mp, used_model_acc+'_expn_save.pkl')
#             save_500_dict = {}
#             save_500_path = os.path.join(mp, used_model_acc + '_500expn_save.pkl')
#             if os.path.exists(save_500_path):
#                 tag = False
#                 with open(save_500_path, 'rb') as f:
#                     save_500_dict = pickle.load(f)
#                     if 'number_pairs' in save_500_dict.keys():
#                         del save_500_dict['number_pairs']
#                         print('del'+save_500_path)
#
#                 with open(save_500_path, 'wb') as f:
#                     pickle.dump(save_500_dict, f)

def exp_PO_NS_sampled_units(exp_name,feature_model_names=None):
    sampled_ids = [1,2]
    for sampled_id in sampled_ids:
        exp_path = './resp_output/' + exp_name
        if feature_model_names is None:
            feature_model_names = os.listdir(exp_path)
            feature_model_names = sorted(feature_model_names)
        print(feature_model_names)
        # para_names = '2022_AP_50img_64x16_units'
        acc_all = []
        para_names = '2022_SU__U512_id' + str(sampled_id)
        for feature_model_name in feature_model_names:
            mp = './resp_output/' + exp_name + '/' + feature_model_name + '/' + para_names
            tr_situation = mp + '/results_for_transfer.pkl'
            if os.path.exists(tr_situation):
                with open(tr_situation, 'rb') as f:
                    tr_si = pickle.load(f)
                    acc_all.append(tr_si['val_list'])
                    plt.plot(tr_si['val_list'], label=feature_model_name)

        plt.legend()
        # plt.show()
        plt.close()
        selected_acc = []
        max_acc = []
        for i, acl in enumerate(acc_all):
            kl = np.abs(np.array(acl) - 0.8)
            idx = np.argwhere(kl == min(kl))[0]
            selected_acc.append(acl[idx[0]])
            max_acc.append(max(acl))
        # plt.show()
        plt.close()
        ak = {}
        for i in range(len(selected_acc)):
            ak[feature_model_names[i]] = acc_all[i].index(selected_acc[i])
        print('exp_name = ', '\'' + str(exp_name) + '\'')
        print('used_model_names = ', ak)
        print('feature_model_names = ', list(ak.keys()))
        plt.scatter([i for i in range(len(selected_acc))], selected_acc)
        # plt.show()
        plt.close()

        ak_max = {}
        for i in range(len(selected_acc)):
            ak_max[feature_model_names[i]] = acc_all[i].index(max(acc_all[i]))
        print('exp_name = ', '\'' + str(exp_name) + '\'')
        print('used_model_names = ', ak_max)
        print('feature_model_names = ', list(ak_max.keys()))
        plt.scatter([i for i in range(len(max_acc))], max_acc)
        # plt.show()
        plt.close()

        for feature_model_name in feature_model_names[:]:
            for used_max in [True, False]:
                np.random.seed(15)
                pm = p_paired_method
                use_img_num = 50
                first_hidden_num = 64
                second_hidden_num = 16
                para_names = '2022_SU__U512_id' + str(sampled_id)

                class classifier(nn.Module):
                    def __init__(self, input_dim, output_dim, drop_out_rate=0.5):
                        super(classifier, self).__init__()
                        self.layers = nn.Sequential(
                            nn.Linear(in_features=input_dim, out_features=first_hidden_num, bias=True),
                            nn.Dropout(drop_out_rate),
                            nn.ReLU(),
                            nn.Linear(in_features=first_hidden_num, out_features=second_hidden_num, bias=True),
                            nn.Dropout(drop_out_rate),
                            nn.ReLU(),
                            nn.Linear(second_hidden_num, output_dim),
                            nn.Softmax(dim=-1)
                        )

                    def forward(self, x):
                        x = self.layers(x)
                        return x

                if used_max:
                    used_model_names = ak_max
                    used_model_acc = 'acc_max'
                else:
                    used_model_names = ak
                    used_model_acc = 'acc_80'
                print(used_model_acc, '****************************************************')
                use_model = True


                num_classes = 1000
                feature_model = models.alexnet(num_classes=num_classes)
                fmp = os.path.join('./feature_models/'+exp_name+'/',feature_model_name+'.pkl')
                feature_model.load_state_dict(torch.load(fmp, map_location='cpu'))
                set_layer_want = 12
                mp = './resp_output/'+exp_name+'/'+feature_model_name+'/'+para_names
                tr_situation = mp + '/results_for_transfer.pkl'
                if os.path.exists(tr_situation):
                    with open(tr_situation, 'rb') as f:
                        tr_si = pickle.load(f)
                        sampled_units = tr_si['sampled_units']
                print('------------------------------------------',mp)
                # mp
                model_dir = mp
                # ger_path = mp + '/ger_test_df.csv'
                # if os.path.exists(ger_path):
                #     ger_df =  pd.read_csv(ger_path,index_col=0,header=0)
                # else:
                #     ger_df = pd.read_csv('./resp_output/'+exp_name+'/'+feature_model_name+'/'+ 'nasr_50df.csv',index_col=0,header=0)
                # pn_units = list(ger_df.columns)
                pn_units = sampled_units
                fig_path = help_api.make_dir(model_dir,'simulation_fig')
                if use_model:
                    usd = str(used_model_names[feature_model_name])+'_epoch.pkl'
                    model_path = os.path.join(model_dir, usd)
                    compare_model = classifier(len(pn_units) * 2, 2)
                    compare_model.load_state_dict(torch.load(model_path, map_location='cpu'))
                    compare_model.eval()
                    md = compare_model
                    md_name = 'esti_model'
                    save_dict = {}
                    save_dict_path = os.path.join(mp, used_model_acc+'_expn_save.pkl')
                    save_500_dict = {}
                    save_500_path = os.path.join(mp, used_model_acc + '_500expn_save.pkl')
                else:
                    tr_situation = mp + '/gpu_training.pkl'
                    if os.path.exists(tr_situation):
                        with open(tr_situation,'rb') as f:
                            tr_si = pickle.load(f)
                        x = [i for i in range(1,len(tr_si['val_acc'])+1)]
                        fig = plt.figure(dpi=600)
                        fig, ax1 = plt.subplots()
                        l1 = ax1.plot(x,tr_si['val_acc'],label='validation_accuracy',color='r')
                        ax1.set_ylabel('accuracy', color='r',fontsize=18)
                        # ax1.set_ylim((0.6,0.8))
                        ax1.tick_params('y', colors='r')
                        ax2 = ax1.twinx()
                        l2 = ax2.plot(x,tr_si['tr_loss'],label='averaged_batch_training_loss',color='g')
                        l3 = ax2.plot(x,tr_si['vl_loss'],label='averaged_batch_validation_loss',color='b')
                        ax2.set_ylabel('loss', color='black')
                        lines = l1+l2+l3
                        # plt.plot([10,10],[0.4,0.9], linestyle='--',color='yellow')
                        plt.legend(lines,[l.get_label() for l in lines],loc=7,fontsize=12)
                        # fig.tight_layout()
                        # plt.savefig('figures/_ac.png',dpi=300)
                        plt.show()
                        plt.savefig(os.path.join(fig_path,'for_dd_performance_ac.eps'),format='eps',dpi=600)
                        print('max accuracy-----------------number of nodes',max(tr_si['val_acc']),len(pn_units))
                        best_model_id = tr_si['val_acc'].index(max(tr_si['val_acc']))
                    model_path = os.path.join(model_dir,'a_best.pkl')
                    compare_model = classifier(len(pn_units) * 2, 2)
                    compare_model.load_state_dict(torch.load(model_path,map_location='cpu'))
                    compare_model.eval()
                    md = compare_model
                    md_name = 'esti_model'
                    save_dict = {}
                    save_dict_path = os.path.join(mp,'expn_save.pkl')
                    save_500_dict = {}
                    save_500_path = os.path.join(mp, '500expn_save.pkl')
                if os.path.exists(save_500_path):
                    break
                else:
                    with open(save_dict_path, 'wb') as f:
                        pickle.dump(save_dict, f)
                    f.close()
                    with open(save_500_path,'wb') as f:
                        pickle.dump(save_500_dict,f)
                    f.close()

                    # css = ['it_', 'op_', 'us_', 'nc_']
                    css = ['it_']
                    ag = ['it_0id', 'it_1id', 'it_2id', 'it_3id', 'it_4id',
                          # 'op_0id', 'op_1id', 'op_2id', 'op_3id', 'op_4id',
                          # 'us_0id', 'us_1id', 'us_2id', 'us_3id', 'us_4id',
                          # 'nc_0id', 'nc_1id', 'nc_2id', 'nc_3id', 'nc_4id'
                          ]

                    agn = [x[0] + x[3] for x in ag]
                    fig_name = 'io'
                    ##  all group
                    expgroups = ag
                    color = pla.get_color(len(expgroups))
                    axis_df_list = []
                    esti_df_list = []

                    relist_p1 = []
                    io_save_p0 = []
                    io_save_p1 = []
                    io_aps = []
                    excep_count = 0
                    exp_io_data = []
                    for rmid in range(10):
                        print('--------------------------enclosed',str(rmid),'-----------------')
                        io1_data_path = '/data3/AI/projects/oct/data/remake/IO_ctp_ALLremake' + str(rmid)
                        if rmid < 5:
                            io1_data_path = os.path.join(io1_data_path, 'fixed_pos')
                        axis_groups = [x+'0id' for x in css ]
                        axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                        esti_nums = [12]

                        reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                             data_path=io1_data_path, select_units=pn_units,
                                                                                             set_layer_want=set_layer_want,
                                                                                             groups=axis_groups, factors=axis_nums)
                        axis_df_list.append(reio_axis)
                        reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                             data_path=io1_data_path, select_units=pn_units,
                                                                                             set_layer_want=set_layer_want,
                                                                                             groups=expgroups,
                                                                                             factors=esti_nums)
                        esti_df_list.append(reio_esti)
                        io_p0_save = []
                        io_p1_save = []
                        delta_save = []
                        io_ap = []
                        relist_p0 = []
                        for cs in css:
                            axis_group = cs + '0id'
                            simualations = [cs + gdn for gdn in ['0id', '1id', '2id', '3id', '4id']]
                            reio_cp12_p0 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
                                                                                       axis_nums=axis_nums, axis_group_head=axis_group,
                                                                                       esti_df=reio_esti, esti_num=12,
                                                                                       exp_group_heads=simualations, paired_method=p_paired_method)
                            relist_p0.append(reio_cp12_p0)
                            # reio_cp12_p1 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
                            #                                                            axis_nums=axis_nums, axis_group_head=axis_group,
                            #                                                            esti_df=reio_esti, esti_num=12,
                            #                                                            exp_group_heads=simualations, paired_method=1)
                            # relist_p1.append(reio_cp12_p1)
                            try:
                                y = io_exp_plot(0, reio_cp12_p0, exp_groups=simualations)
                            except Exception as e:
                                print(e)
                                excep_count += 1
                            else:
                                plt.savefig(fig_path + '/' + cs + str(rmid) + 'p0.eps', format='eps', dpi=500)
                                io_p0_save.extend(y)
                                plt.title(axis_group)
                                plt.close()
                            # try:
                            #     y = io_exp_plot(0, reio_cp12_p1, exp_groups=simualations)
                            #     y, ap = io_exp_plot(0, reio_cp12_p1, exp_groups=simualations, return_ap=True)
                            #     io_ap.append(ap)
                            # except Exception as e:
                            #     print(e)
                            #     excep_count += 1
                            # else:
                            #     plt.savefig(fig_path + '/' + cs + str(rmid) + 'p1.eps', format='eps', dpi=500)
                            #     io_p1_save.extend(y)
                            #     plt.title(axis_group)
                            #     plt.close()
                        io_aps.append(io_ap)
                        exp_io_data.append(relist_p0)
                        io_save_p0.append(io_p0_save)
                        # io_save_p1.append(io_p1_save)
                    print('exception happened ', excep_count, ' times')

                    save_dict['enclosed'] = [io_save_p0,io_save_p1]
                    save_500_dict['enclosed'] = exp_io_data
                    with open(save_500_path,'wb') as f:
                        pickle.dump(save_500_dict,f)
                    # plt.figure(dpi=250)
                    # sy = np.array(io_save_p1)
                    # x = [i for i in range(len(sy[0]))]
                    # y=sy.mean(axis=0)
                    # yerr=sy.std(axis=0)
                    # color=get_color(len(x))
                    # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
                    # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
                    # plt.xticks(x,expgroups,fontsize=4)
                    # plt.title('pmethod=1')
                    # plt.savefig(os.path.join(fig_path,'io_all.eps'),format='eps',dpi=500)
                    # plt.close()
                    #
                    # it = []
                    # for x in io_save_p0:
                    #     it.append(x)
                    # plt.figure(dpi=250)
                    # sy = np.array(it)
                    # x = [i for i in range(len(sy[0]))]
                    # y=sy.mean(axis=0)
                    # yerr=sy.std(axis=0)
                    # color=get_color(len(x))
                    # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
                    # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
                    # plt.xticks(x,expgroups,fontsize=4)
                    # plt.title('pmethod=0')
                    # plt.savefig(os.path.join(fig_path,'io_all.eps'),format='eps',dpi=500)
                    # plt.close()
                    # # 231 pairs
                    # ps_results = []
                    # ps123_aps = []
                    # exp_123_data = []
                    # for i in range(1,4):
                    #     pi_result =[]
                    #     psi_ap = []
                    #     psi_data = []
                    #     for rmid in range(10):
                    #         print('---------------------0-3 pairs distance', str(rmid), '-----------------')
                    #         massive_path = '/data3/AI/projects/oct/data/pair_dis_remake/704_all_6r_remake'+str(rmid)
                    #         pnum_path = massive_path +'/'+str(i)+'pairs'
                    #
                    #         exp_groups = os.listdir(pnum_path)
                    #         print(exp_groups)
                    #         esti_nums = [12]
                    #         esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                    #                              data_path=pnum_path,select_units= pn_units ,set_layer_want=set_layer_want,
                    #                                                 groups=exp_groups,factors=esti_nums)
                    #     #     all_pair_esti.append(esti_all)
                    #
                    #         axis_nums = [6,8,10,11,13,14,16,19,24]
                    #         axis_groups = ['m2_ctr6r']
                    #         df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                    #                      data_path=massive_path,select_units= pn_units ,set_layer_want=set_layer_want,
                    #                     groups=axis_groups, factors=axis_nums)
                    #
                    #         trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md,axis_df=df_axis,
                    #             axis_nums=axis_nums,axis_group_head=axis_groups[0], esti_df=esti_all,esti_num=12,
                    #                                                                 exp_group_heads=exp_groups,paired_method=0)
                    #         gn = [round(int(x)/250,2) for x in exp_groups]
                    #         group_names = [str(x)+'-r' for x in gn ]
                    #         print(gn)
                    # #         pse_xy = low_visual_cue_exp_plot(0,trial_result,group_names)
                    #         pse_xy,ap = low_visual_cue_exp_plot_ap(0,trial_result,group_names,return_ap=True)
                    #         pi_result.append(pse_xy)
                    #         psi_ap.append(ap)
                    #         psi_data.append(trial_result)
                    #     ps123_aps.append(psi_ap)
                    #     pi_result = [x[1] for x in pi_result]
                    #     ps_results.append(np.array(pi_result))
                    #     exp_123_data.append(psi_data)
                    #
                    # #
                    # save_dict['number_pairs'] = [ps_results,gn,group_names]
                    # save_500_dict['number_pairs'] = exp_123_data
                    # with open(save_500_path,'wb') as f:
                    #     pickle.dump(save_500_dict,f)
                    # print(ps_results)
                    # print(gn)
                    # print(group_names)
                    # pr = [x.mean(axis=0) for x in ps_results]
                    # for gi in range(pr[0].shape[0]):
                    #     plt.bar([1,2,3],[pr[0][gi],pr[1][gi],pr[2][gi]])
                    #     plt.close()
                    # oval_groups = ['0_inside','2_inside','4_inside']
                    # ##  all group
                    # expgroups = oval_groups
                    # color = pla.get_color(len(expgroups))
                    # axis_df_list = []
                    # esti_df_list = []
                    # oval_save = []
                    # oval_relist = []
                    # excep_count = 0
                    # oval_aps = []
                    # for rmid in range(10):
                    #     print('--------------------------IO ovals',str(rmid),'-----------------')
                    #
                    #     io1_data_path = '/data3/AI/projects/oct/data/remake/IO_ovals_remake'+str(rmid)
                    #     axis_groups=['0_inside']
                    #     axis_nums = [6,8,10,11,13,14,16,19,24]
                    #     esti_nums = [12]
                    #
                    #     reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                    #             data_path=io1_data_path,select_units= pn_units, set_layer_want=set_layer_want,
                    #                                                                          groups=axis_groups,factors=axis_nums)
                    #     axis_df_list.append(reio_axis)
                    #     reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                    #              data_path=io1_data_path,select_units= pn_units, set_layer_want=set_layer_want,groups=expgroups,
                    #                                                          factors=esti_nums)
                    #     esti_df_list.append(reio_esti)
                    #
                    #     reio_cp12 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md,axis_df=reio_axis,
                    #                  axis_nums=axis_nums,axis_group_head='0_inside', esti_df=reio_esti,esti_num=12,
                    #                 exp_group_heads=expgroups,paired_method=0)
                    #     oval_relist.append(reio_cp12)
                    #     try:
                    #         y,ap = io_exp_plot(0,reio_cp12,oval_groups,return_ap=True)
                    #         oval_aps.append(ap)
                    #     except Exception as e:
                    #         print (e)
                    #         excep_count+=1
                    #     else:
                    #         plt.savefig(fig_path+'/oval'+str(rmid)+'.eps',format='eps',dpi=500)
                    #         oval_save.append(y)
                    # print('exception happened ',excep_count,' times')
                    # #
                    # #
                    # save_dict['ovals'] = [oval_save]
                    # save_500_dict['ovals'] = oval_relist
                    #
                    # # plt.figure(dpi=250)
                    # sy = np.array(oval_save)
                    # x = [i for i in range(len(sy[0]))]
                    # y=sy.mean(axis=0)
                    # yerr=sy.std(axis=0)
                    # plt.scatter(x=x, y=y,c=color,s=100,marker='o')
                    # plt.errorbar(x=x, y=y,yerr=yerr,fmt='o',ecolor='black',color='white')
                    # plt.xticks(x,expgroups)
                    # plt.title('pmethod=0')
                    # plt.savefig(os.path.join(fig_path,'ovals.eps'),format='eps',dpi=500)
                    # plt.close()
                    #
                    # print(oval_save)

                    # 1 pairs
                    sigmoids_pse_dis = []
                    p1_result = []
                    p0_result = []
                    exp_1ps_data = []
                    for rmid in range(10):
                        print('--------------------------distance estimation', str(rmid), '-----------------')
                        massive_path = '/data3/AI/projects/oct/data/pair_dis_rp10/614_maxexp_6r_minctr6rremake' + str(rmid)

                        exp_groups = ['0000', '0125', '0250', '0375', '0500', '0625', '0750', '0875', '1000', '1125', '1250', '1375',
                                      '1500', '1625', '1750']
                        print(exp_groups)
                        esti_nums = [12]
                        esti_all = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                            data_path=massive_path,
                                                                                            select_units=pn_units,
                                                                                            set_layer_want=set_layer_want,
                                                                                            groups=exp_groups, factors=esti_nums)
                        #     all_pair_esti.append(esti_all)

                        axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                        axis_groups = ['m2_ctr6r']
                        df_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                           data_path=massive_path,
                                                                                           select_units=pn_units,
                                                                                           set_layer_want=set_layer_want,
                                                                                           groups=axis_groups, factors=axis_nums)

                        # trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                        #                                                            axis_nums=axis_nums, axis_group_head=axis_groups[0],
                        #                                                            esti_df=esti_all, esti_num=12,
                        #                                                            exp_group_heads=exp_groups, paired_method=1)
                        # sigmoids_pse_dis.append(trial_result)
                        # gn = [round(int(x) / 250, 2) for x in exp_groups]
                        # group_names = [str(x) + '-r' for x in gn]
                        # print(gn)
                        # pse_xy = low_visual_cue_exp_plot_ap(0, trial_result, group_names)
                        # p1_result.append(pse_xy)
                        trial_result = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=df_axis,
                                                                                   axis_nums=axis_nums, axis_group_head=axis_groups[0],
                                                                                   esti_df=esti_all, esti_num=12,
                                                                                   exp_group_heads=exp_groups, paired_method=p_paired_method)
                        sigmoids_pse_dis.append(trial_result)
                        gn = [round(int(x) / 250, 2) for x in exp_groups]
                        group_names = [str(x) + '-r' for x in gn]
                        print(gn)
                        pse_xy = low_visual_cue_exp_plot_ap(0, trial_result, group_names)
                        p0_result.append(pse_xy)
                        exp_1ps_data.append(trial_result)
                    # cp_human_result = [x[1] for x in p1_result]
                    # plt.figure()
                    # arr = np.array(cp_human_result)
                    # plt.errorbar(x=gn, y=arr.mean(axis=0),yerr=arr.std(axis=0),fmt='o',ecolor='black',color='white')
                    # plt.close()

                    cp_human_result = [x[1] for x in p0_result]
                    plt.figure()
                    arr = np.array(cp_human_result)
                    plt.errorbar(x=gn, y=arr.mean(axis=0), yerr=arr.std(axis=0), fmt='o', ecolor='black', color='white')
                    plt.close()
                    save_dict['proximity'] = [p0_result, p1_result]
                    save_500_dict['proximity'] = exp_1ps_data
                    with open(save_500_path, 'wb') as f:
                        pickle.dump(save_500_dict, f)

                    # line_styles = ['nl','ll','pl','sc','cl', 'dl','dc',]
                    line_styles = ['nl', ]
                    gs = ['G0', 'G2', 'G4', 'G6']
                    line_groups = ['nlG0', 'nlG2', 'nlG4', 'nlG6',
                                   # 'llG0', 'llG2', 'llG4', 'llG6',
                                   # 'plG0', 'plG2', 'plG4', 'plG6',
                                   # 'scG0', 'scG2', 'scG4', 'scG6',
                                   # 'clG0', 'clG2', 'clG4', 'clG6',
                                   # 'dlG0', 'dlG2', 'dlG4', 'dlG6',
                                   # 'dcG0', 'dcG2', 'dcG4', 'dcG6',
                                   ]
                    line_save = []
                    fig_name = 'lines'
                    ## all group
                    expgroups = line_groups
                    color = pla.get_color(len(expgroups))
                    axis_df_list = []
                    esti_df_list = []
                    exp_save = line_save
                    excep_count = 0
                    exp_ct_data = []
                    for rmid in range(10):
                        print('--------------------------connections', str(rmid), '-----------------')
                        io1_data_path = '/data3/AI/projects/oct/data/remake/2022_rd_length_lineremake' + str(rmid)
                        axis_groups = [x + 'G0' for x in line_styles]
                        axis_nums = [6, 8, 10, 11, 13, 14, 16, 19, 24]
                        esti_nums = [12]

                        reio_axis = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                             data_path=io1_data_path,
                                                                                             select_units=pn_units,
                                                                                             set_layer_want=set_layer_want,
                                                                                             groups=axis_groups, factors=axis_nums)
                        axis_df_list.append(reio_axis)
                        reio_esti = framework_api.get_dir_response_select_layer_select_units(model=feature_model,
                                                                                             data_path=io1_data_path,
                                                                                             select_units=pn_units,
                                                                                             set_layer_want=set_layer_want,
                                                                                             groups=expgroups,
                                                                                             factors=esti_nums)
                        esti_df_list.append(reio_esti)
                        ls_save = []
                        delta_save = []
                        ct_relist = []
                        for ls in line_styles:
                            axis_group = ls + 'G0'
                            simualations = [ls + gdn for gdn in ['G0', 'G2', 'G4', 'G6', ]]
                            reio_cp12 = ai_bebavior_api.dif_group_en_vs_ans_balance(compare_model=md, axis_df=reio_axis,
                                                                                    axis_nums=axis_nums, axis_group_head=axis_group,
                                                                                    esti_df=reio_esti, esti_num=12,
                                                                                    exp_group_heads=simualations, paired_method=pm)
                            ct_relist.append(reio_cp12)
                            try:
                                y = io_exp_plot(0, reio_cp12, exp_groups=simualations)
                            except Exception as e:
                                print(e, '--------------------------------------------------------------------')
                                excep_count += 1
                                ls_save.extend([0, 0, 0, 0])
                            else:
                                plt.savefig(fig_path + '/' + ls + str(rmid) + '.png', format='png', dpi=500)
                                ls_save.extend(y)
                        exp_save.append(ls_save)
                        exp_ct_data.append(ct_relist)
                    print('exception happened ', excep_count, ' times')

                    save_dict['connected'] = line_save
                    save_500_dict['connected'] = exp_ct_data
                    with open(save_500_path, 'wb') as f:
                        pickle.dump(save_500_dict, f)
                    # orders = od
                    # orders = [i for i in range(len(line_groups))]  # control show
                    # sy = [[x[i] for i in orders] for x in line_save]
                    # sy = np.array(sy)
                    # y = sy.mean(axis=0)
                    # yerr = sy.std(axis=0)
                    # gp = [line_groups[i] for i in orders]
                    # plt.figure(dpi=250)
                    # x = [i for i in range(len(y))]
                    # color = get_color(len(x))
                    # plt.bar(x=x, height=y, yerr=yerr, color=color)
                    # plt.xticks(x, gp, fontsize=12, rotation=60)
                    # plt.ylim(6, 14)
                    # plt.title('connectivity')
                    # plt.savefig(os.path.join(fig_path, 'connetivity_all.eps'), format='eps', dpi=500)
                    # plt.close()

                    with open(save_dict_path, 'wb') as f:
                        pickle.dump(save_dict, f)
                    with open(save_500_path,'wb') as f:
                        pickle.dump(save_500_dict,f)
                    # print(comp_result)

if __name__ == '__main__':
    exp_names = ['default_init_V'+ str(i).zfill(2) for i in range(1)]
    for exp_name in exp_names:
        # use_acc_models = os.listdir('/data3/AI/projects/ming/resp_output'+'/'+exp_name)
        # _ = exp_PO_NS_sampled_units(exp_name, feature_model_names=None)
    # exp_name = 'exp_init_para_V4'
        exp_PO_NS_all(exp_name,pre_dir='./run_cifar/')













