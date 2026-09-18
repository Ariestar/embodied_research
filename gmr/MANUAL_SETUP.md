# GMR 手动步骤 (需要注册账号, 无法脚本化)

1. SMPL-X body models: 到 https://smpl-x.is.tue.mpg.de/ 注册并下载
   - 解压到 `gmr-src/assets/body_models/smplx/`:
     - SMPLX_NEUTRAL.pkl
     - SMPLX_FEMALE.pkl
     - SMPLX_MALE.pkl

2. AMASS 动作数据: https://amass.is.tue.mpg.de/ 注册下载 (注意: 下载 SMPL-X 格式, 不要 SMPL+H)

3. 快速测试 (有数据后):
   cd ~/Research/gmr
   uv run python ../gmr-src/scripts/smplx_to_robot.py \
       --smplx_file <AMASS SMPL-X .npz/.pkl 路径> \
       --robot unitree_g1 --save_path /tmp/retarget.pkl
