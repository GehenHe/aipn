from produce_stimulus import produce_pair_dots_with_dis_range
dis_range = [i for i in range(0,25,2)]
dis_range.extend([i for i in range(25,40,1)])
dis_range.extend([i for i in range(40,75,2)])
dis_range.extend([i for i in range(75,90,1)])
dis_range.extend([i for i in range(90,110,2)])
# dis_range = [i for i in range(20, 81)]
dn = [i for i in range(17,18)]
produce_pair_dots_with_dis_range(dis_range=dis_range, exp_name='topo_pairs_dis_range_2-110', max_num=6,
                                     image_ids=30,dot_nums=dn)

# from produce_stimulus import produce_pair_dots_with_dis_range
# print('ssss')
# dis_range = [i for i in range(20, 81)]
# dn = [i for i in range(0,5)]
# produce_pair_dots_with_dis_range(dis_range=dis_range, exp_name='topo_pairs_dis_range_two_eight', max_num=6,
#                                      image_ids=30,dot_nums=dn)