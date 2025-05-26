#!/usr/bin/env python3
import subprocess
import os
from datetime import datetime
import sys

def main():
    # 1) 生成唯一的输出文件夹
    out_dir = f"Combined_{datetime.now():%m%d%H%M}"
    os.makedirs(out_dir, exist_ok=True)

    # 2) 要调用的脚本列表
    scripts = [
        "APN_V2.py",
        "AMMO_trajectory.py"
    ]

    # 3) 依次运行并将输出写入同一目录
    for script in scripts:
        cmd = [sys.executable, script, "--out_dir", out_dir]
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    print(f"所有脚本执行完成，输出已保存到: {out_dir}")

if __name__ == "__main__":
    main()
