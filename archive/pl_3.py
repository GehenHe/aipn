from produce_stimulus import produce_connect_lines

dn = [i for i in range(23,25)]
produce_connect_lines(exp_name='topo_lines',all_line=6,max_connected_line=1,image_ids=30,dot_nums=dn)
dn = [i for i in range(25,27)]
produce_connect_lines(exp_name='topo_lines',all_line=6,max_connected_line=0,image_ids=30,dot_nums=dn)

