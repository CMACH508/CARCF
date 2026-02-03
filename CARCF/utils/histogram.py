#python 画概率密度图
#-*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

# # 1）准备数据
# lengths = []
# with open("D:/length_analysis.tsv","r") as f:
#     for l in f:
#         if int(l.split('\t')[2])>80:
#             continue
#         lengths.append(int(l.split('\t')[2])//2)

# # 2）设置内置背景style
# plt.style.use('seaborn')
# # 添加网格显示
# plt.grid(linestyle="-", alpha=0.5,linewidth=1.5) 

# # 3）画图
# bins=[0,5,10,15,20,25,30,35,40]
# sns.distplot(lengths, bins,hist=True,kde=True,color='royalblue')

# # 4）调整
# # 修改x轴刻度显示
# plt.xticks(range(0, 45)[::5] ,fontsize=10)
# # 修改刻度值大小
# plt.tick_params(labelsize=13)
# # # 添加x, y轴描述信息
# # # plt.xlabel("")
# # # plt.ylabel("")

# plt.show()

def histogram(tmp_min, tmp_max, between_sim_pos, between_sim_neg=None, between_sim_pos_gt=None, between_sim_neg_gt=None):
    r"""
    tmp_min: similarity minimize,
    tmp_max: similarity maximize.
    between_sim: N * M tensor, similarity between source graph and target graph.
    """
    plt.style.use('seaborn')
    plt.grid(linestyle='-', alpha=0.5)

    bins = np.linspace(tmp_min, tmp_max, num=151)
    if between_sim_pos is not None:
        plt.hist(between_sim_pos, bins=bins, alpha=0.7, color="sandybrown", label='r_Pos_Max')
    if between_sim_neg is not None:
        plt.hist(between_sim_neg, bins=bins, alpha=0.6, color="darkseagreen", label='r_Pos_2_Pred')
    if between_sim_pos_gt is not None:
        plt.hist(between_sim_pos_gt, bins=bins, alpha=0.5, color="lightskyblue", label='r_Pos_Gt')
    if between_sim_neg_gt is not None:
        plt.hist(between_sim_neg_gt, bins=bins, alpha=0.4, color="palevioletred", label='r_Neg_Gt')

    plt.xticks(np.linspace(tmp_min, tmp_max, num=6))
    plt.xlabel("Similarity")
    plt.ylabel("Density")

    plt.legend(loc='upper right')

    plt.savefig("radian.png")
    plt.savefig("radian.pdf")
    plt.close()


#折线图
x = [2,3,4,5,6]#点的横坐标
y = [0.6674, 0.6748, 0.6723, 0.6713,0.6674]#线1的纵坐标


# douban
# x = [2,3,4,5,6,7,8,9]
# y = [0.3515, 0.4267, 0.4490, 0.4803, 0.4991,0.5125, 0.5304, 0.5152]
plt.plot(x,y,'s-',color = 'sandybrown',label="ATT-RLSTM")#s-:方形
# plt.plot(x,k2,'o-',color = 'g',label="CNN-RLSTM")#o-:圆形
plt.grid(linestyle='-', alpha=0.5, axis='y')
plt.xticks(x, size=14)
plt.yticks(size=14)
plt.ylim(0.40, 0.70)
plt.xlabel("GCN layers", size=14)#横坐标名字
plt.ylabel("Hit@1", size=14)#纵坐标名字
# plt.legend(loc = "best")#图例
plt.savefig("acmdblp.png")
plt.savefig("acmdblp.pdf")


    
