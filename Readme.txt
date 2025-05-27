开发过程中可直接运行脚本：

flight_simu_turn.py
关联"simulate_trajectory.py"
根据飞机控制策略(过载)生成目标飞机航迹，生成飞机姿态并保存到“aircraft_attitude_vectors”；再将飞机轨迹图画出来，将飞机的实时位置保存到“aircraft_position_trajectory”

APN_simu_by_pos.py: 
关联"apn_guidance_core"
读取"aircraft_position_trajectory.txt", 根据位置信息仿真导弹追踪过程并画图


{
  "launch_params": {
    "type": "array",
    "description": "弹体释放参数列表，每条记录是一个长度为 5 的数组：\[t_launch, dir_body_H, dir_body_R, dir_body_U, v_eject\]",
    "items": {
      "type": "array",
      "items": [
        {
          "name": "t_launch",
          "type": "number",
          "description": "弹体释放时刻，相对于仿真开始的时间（秒）"
        },
        {
          "name": "dir_body_R",
          "type": "number",
          "description": "1=飞机右边，-1=飞机左边"
        },
        {
          "name": "dir_body_H",
          "type": "number",
          "description": "1=飞机前方，-1=飞机后方"
        },
        {
          "name": "dir_body_U",
          "type": "number",
          "description": "1=飞机上方，-1=飞机下方"
        },
        {
          "name": "v_eject",
          "type": "number",
          "description": "弹体初速度大小（米/秒）"
        }
      ]
    }
  },

  "apn_sim": {
    "type": "object",
    "description": "APN 导引仿真参数",
    "properties": {
      "A0": {
        "type": "array",
        "description": "拦截器初始位置 ENU 坐标 \[East, North, Up\]（米）"
      },
      "vA0": {
        "type": "array",
        "description": "拦截器初始速度 ENU 坐标 \[VE, VN, VU\]（米/秒）"
      },
      "N": {
        "type": "number",
        "description": "导引律常数，无量纲，控制导引响应速度和灵敏度"
      },
      "thresh": {
        "type": "number",
        "description": "拦截阈值（米），当两弹距离小于此值时认为命中"
      }
    }
  }
}
