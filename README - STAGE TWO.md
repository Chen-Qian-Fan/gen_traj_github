# 说明

待运行脚本:
run_stage_TWO.py

说明：
程序的必备参数是prefig.json，里面指定了目标文件夹的路径，aircraft_full_trajectory.txt和AB_trajectory_with_distance.txt等文件位置。

本脚本运行后会直接调用AMMO_trajectory.py和Foil_simu2/foil_trajectory.py,注意相对路径.

json文件解释:

```
{
  "aircraft_full_trajectory": "aircraft_full_trajectory.txt", 这个是整个飞机的航迹,包含姿态
  "AB_trajectory": "AB_trajectory_with_distance.txt",飞机和蛋的航迹
  "output_dir": "my_result",	输出路径
  "DY": {	点源目标参数	
    "start_dist": 0,	开始的弹目距离, 写0代表不启用
    "step": 1,			隔几秒打一次
    "per_set": 4,		每次打几个
    "v": 40				速度
  },
  "MY": {
    "start_dist": 1000,	
    "step": 1,
    "per_set": 1,
    "num": 300			个数
  }
}

```
