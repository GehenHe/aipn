from produce_stimulus import produce_connect_lines

dn = [i for i in range(21,23)]
produce_connect_lines(exp_name='topo_lines',all_line=6,max_connected_line=2,image_ids=30,dot_nums=dn)
