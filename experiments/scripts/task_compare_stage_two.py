from task_compare import classifier
import torch
import pandas as pd
import os
import numpy as np

model_path = ''
df_path = '/data/home/mlzhang/PycharmProjects/cognitive_exp_temp/resp_output/same_pos_acg/HCNN_0/0.1'
task_df = pd.read_csv(os.path.join(df_path,'task_df.csv'), header=0, index_col=0)
task_tp = pd.read_csv(os.path.join(df_path,'task_tp.csv'), header=0, index_col=0)

compare_model = classifier(8178*2,3)
compare_model.load_state_dict(torch.load(model_path))
compare_model.eval()

def make_trail(df1,df2,index1,index2):
    vlist = []
    for i in range(30):
        x_data_1 = df1.loc[index1[i],:].values
        x_data_2 = df2.loc[index2[i],:].values
        c = np.concatenate((x_data_1,x_data_2),0)
        vlist.append(c)
    arr = np.vstack(vlist)
    ten = torch.from_numpy(arr).to(torch.float32)
    return ten
def group_trials(df1,df2,fix_list,):
    group_1 = [x for x in df1.index if x[:5]==fix_list[0]]
    group_2 = [x for x in df2.index if x[:5]==fix_list[1]]
    comp_data = make_trail(group_1,group_2)
    return comp_data

fixed_factor = '10'