开发过程中可直接运行脚本：

flight_simu_turn.py
关联"simulate_trajectory.py"
根据飞机控制策略(过载)生成目标飞机航迹，生成飞机姿态并保存到“aircraft_attitude_vectors”；再将飞机轨迹图画出来，将飞机的实时位置保存到“aircraft_position_trajectory”

APN_simu_by_pos.py: 
关联"apn_guidance_core"
读取"aircraft_position_trajectory.txt", 根据位置信息仿真导弹追踪过程并画图
