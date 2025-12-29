from produce_stimulus import produce_pair_dots_with_dis_range
dis_range = [i for i in range(0,25,2)]
dis_range.extend([i for i in range(25,40,1)])
dis_range.extend([i for i in range(40,75,2)])
dis_range.extend([i for i in range(75,90,1)])
dis_range.extend([i for i in range(90,110,2)])
# dis_range = [i for i in range(20, 81)]
dn = [i for i in range(18,19)]
produce_pair_dots_with_dis_range(dis_range=dis_range, exp_name='topo_pairs_dis_range_2-110', max_num=6,
                                     image_ids=30,dot_nums=dn)



# # from framework_main import init_flow
# #
# # task = ['vgg19', 'pre', 'nt', 'ly36']
# # init_flow(task)
# from produce_stimulus import produce_pair_dots_with_dis_range,produce_in_out_dots_sp_1
# #
# # dis_range = [i for i in range(20, 81)]
# # dn = [i for i in range(5,10)]
# # produce_pair_dots_with_dis_range(dis_range=dis_range, exp_name='topo_pairs_dis_range_two_eight', max_num=6,
# #                                      image_ids=30,dot_nums=dn)
# produce_in_out_dots_sp_1(exp_name='same_pos_exp_1', circle_num = 2, image_ids_range=(0,30),dot_num_range=(16,18),max_in_dots_num=4)