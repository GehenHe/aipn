# _*_ coding:utf-8 _*_
"""
文件工具模块 (file_utils)
提供文件操作、目录管理和绘图辅助功能

职责: 纯工具函数，无业务逻辑
依赖: 仅依赖基础库
"""
from typing import List, Optional, Any, Union
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import torch
import pickle


def save_pkl(path: str, save_object: Any) -> None:
    # every time init append the obejct to the list.
    if not os.path.exists(path):
        with open(path, 'wb') as f:
            save_objects_list = [save_object]
            pickle.dump(save_objects_list, f)
    else:
        with open(path, 'rb') as f:
            save_objects_list = pickle.load(f)
            save_objects_list.append(save_object)
            with open(path, 'wb') as f:
                pickle.dump(save_objects_list, f)


def write_ind(alist: List[Any], name: str) -> None:
    fileObject = open(name+'.txt', 'w')
    for ip in alist:
        fileObject.write(str(ip))
        fileObject.write('\n')
    fileObject.close()
def make_dir(pa: str, d: str) -> str:
    patht = os.path.join(pa, d)
    if not os.path.exists(patht):
        os.mkdir(patht)
    return patht

def compute_confusion_matrix(pre: Union[List, np.ndarray], 
                             label: Union[List, np.ndarray]) -> List[List[float]]:
    _,pre_l = np.unique(pre,return_inverse=True)
    names,label_l = np.unique(label,return_inverse=True)
    l = len(names)
    cm = np.zeros((l,l))
    cm = list(cm)
    cm = [list(x) for x in cm]
    for i in range(len(label_l)):
        cm[label_l[i]][pre_l[i]] += 1
    for i in range(len(cm)):
        t=sum(cm[i])
        cm[i].append(t)
    return cm

def draw_line(y_list: List[float], x_list: Optional[List[float]] = None) -> None:
    if x_list==None:
        l = len(y_list)
        x_list = [i for i in range(1,l+1)]
    plt.plot(x_list,y_list)
    plt.title('test_acc')
    plt.xlabel('num_epoch')
    plt.ylabel('class_acc')
    plt.show()
def jp_draw_line(y_list,x_list = None):
    if x_list==None:
        l = len(y_list)
        x_list = [i for i in range(1,l+1)]
    plt.plot(x_list,y_list)
    plt.title('test_acc')
    plt.xlabel('num_epoch')
    plt.ylabel('class_acc')
    plt.show()
def draw_multiple_line(y_list: List[List[float]], 
                      name: Optional[List[str]] = None, 
                      stroe_path: Optional[str] = None) -> None:
    plt.figure()
    num = len(y_list)
    tl = []
    for i in range(num):
        x_list = [i for i in range(1, len(y_list[i]) + 1)]
        ftl, = plt.plot(x_list, y_list[i])
        tl.append(ftl)
    if name != None:
        plt.legend(handles = tl,labels = name,loc='best')
    plt.title('performance')
    plt.xlabel('epoch_num')
    plt.ylabel('accuracy')
    if stroe_path is None:
        plt.show()
        import time
        time.sleep(10)
        plt.close()
    else:
        plt.savefig(stroe_path)
        plt.close()
def jp_draw_multiple_line(y_list,name=None,stroe_path = None):
    plt.figure()
    num = len(y_list)
    tl = []
    for i in range(num):
        x_list = [i for i in range(1, len(y_list[i]) + 1)]
        ftl, = plt.plot(x_list, y_list[i])
        tl.append(ftl)
    if name != None:
        plt.legend(handles = tl,labels = name,loc='best')
    plt.title('performance')
    plt.xlabel('epoch_num')
    plt.ylabel('accuracy')
    if stroe_path is None:
        plt.show()
        import time
        time.sleep(10)
        plt.close()
    else:
        # for jupyter notebook do not always need to show
        plt.savefig(stroe_path,dpi=300,face_color='white')
        plt.show()
        plt.close()

if __name__ == '__main__':
    y_true = [1,2,0,3,4,1,2,4,1,2,1,3,1,1]
    y_pred = [1,2,0,3,4,1,2,4,2,1,3,1,1,4]
    x = [i for i in range(20)]
    x1 = [i*i for i in range(20)]
    x2 = [i**3 for i in range(20)]
    draw_multiple_line([x,x1,x2],['x1','x2','x3'])
    # x = [i for i in range(14)]
    # draw_line([[1,2],[2,3],[1,2],[2,3],[1,2],[2,3],[1,2]])
    # # c = compute_confusion_matrix(y_pred,y_true)