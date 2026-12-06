# F20/21RO Intelligent Robotics — CW2 (T-Maze Controllers & Evaluation)

本仓库为 CW2 小组协作初始底座，包含 Lab 4 原版 Webots 环境以及由 **成员 4** 预先校准并验证通过的统一评测框架（`config.py` 与 `eval_logger.py`）。

---

## 1. 全组硬性规范（防 0 分红线）

* **仿真版本**：必须使用 **Webots R2023b**。
* **库限制**：仅允许使用 Python 标准库及 `numpy` / `matplotlib` 等基础库，禁止引入未授权的第三方重型框架。
* **路径规范**：所有文件读写必须使用**相对路径**，严禁写死个人电脑的绝对路径（如 `C:\Users\...`）。
* **传感器红线**：**严禁使用 GPS 节点**（`eval_logger.py` 已内置无 GPS 里程计兜底，正式评测时由 Supervisor 传入真实坐标）。
* **核心交付截止时间**：**12 月 10 日**。

---

## 2. 评测脚本锁定声明（重要）

根目录下的 **`config.py`** 和 **`eval_logger.py`** 由 **成员 4** 统一维护，核心参数已与 Lab 4 源码对齐并在 Webots 中实测校准（`TIME_STEP = 32`、`MAX_WHEEL_SPEED = 3.0`、`MAX_STEPS = 1875`、`COLLISION_THRESHOLD = 1000.0`、`BLACK_MARKER_THRESHOLD = 550.0`）。

> **严禁私自修改 `config.py` 或 `eval_logger.py`！**
> 这样才能保证 BBR、ER、NR 三个控制器在完全一致的步长、轮速上限、碰撞标准和噪声扰动下进行 Task 4 公平对比。如果使用中发现 Bug、接口不顺手或需要新增字段，请在群里直接反馈给成员 4，由成员 4 统一更新并通知全组 `git pull`。

---

## 3. 成员 1 / 2 / 3 接下来要做什么

### 成员 1（环境底座整理 + BBR 控制器 + A0 海报）
1. **先花 5 分钟完成环境确认与 A/B 迷宫拆分**：
   * 确认 `worlds/e-puck_Robotics_TMaze_Webots2023.wbt` 中 e-puck（`DEF Controller`）默认起点和朝向无误。
   * 基于原版 `.wbt` 复制出两份世界文件放入 `worlds/`：
     * `T_Maze_A.wbt`：保持原样（黑块 `DEF Mark` 藏在地板下 `y = -0.1`）。
     * `T_Maze_B.wbt`：**仅将 `DEF Mark` 的 `translation` 中 `y` 改为 `-0.024`** 使黑块露出地面，其余墙壁与参数一概不动。
   * 推送到 GitHub 后通知全组拉取。
2. **开发 BBR 控制器**：在 `controllers/` 下新建 `bbr_controller/`，接入 `config.py` 与 `eval_logger.py`。
3. **统筹 A0 海报**：后期汇总各控制器架构图与成员 4 输出的 Task 4 对比图表。

### 成员 2（ER 进化控制器 + 500 字 AI 反思）
1. **完善 ER 代码**：补全 `controllers/supervisorGA - ER/` 与 `controllers/epuck_python - ER/` 中模板留空的 `?` 参数，完成进化训练并保存最优权重（如 `Best.npy`）。
2. **接入评测接口**：在评估最优个体时调用 `config.py` 和 `eval_logger.py` 输出标准 CSV（Supervisor 可直接将真实坐标 `(pos[0], pos[2])` 传给 `log_step(..., x=pos[0], y=pos[2])`）。
3. **撰写 500-word AI Reflection**。

> 进度：第 1、2 项已完成（Elman 递归网络 + GA）。
> * 冠军权重：`controllers/supervisorGA - ER/Best.npy`。
> * 训练记录：`results/er/`。
> * 标准评测 CSV：Clean / Noisy 下的 `results/er_*.csv` 与 `results/er/*_eval_summary_*.csv`。
> * 图表：`results/er/figures/`。
>
> `.gitignore` 已不再忽略 `results/*.csv`，BBR / NR 的评测 CSV 放进 `results/` 后也会一起上传。运行方式、参数与输出文件见 [`controllers/supervisorGA - ER/README.md`](controllers/supervisorGA%20-%20ER/README.md)。

### 成员 3（NR / SNN 控制器 + 最终提交代码打包与总 README）
1. **开发 NR (SNN) 控制器**：在 `controllers/` 下新建 `nr_controller/`，接入 `config.py` 与 `eval_logger.py`。
2. **利用日志做开环回放（Task 3.D）**：`eval_logger.py` 生成的 CSV 已完整记录每一步的 `gs0~gs2` 与 `ps0~ps7`，可直接用于开环回放实验。
3. **负责最终提交包整理与总运行说明 README**。

### 成员 4（评测框架 + Task 4 对比与鲁棒性测试 + 视频字幕）
* 维护 `config.py` 与 `eval_logger.py`；收集三位队友的控制器后，统一在 Clean / Noisy（切换 `PERTURBATION_ENABLED = True`）模式下跑完 Task 4 评测，输出 5 大核心指标、轨迹对比图及视频字幕。

---

## 4. 控制器接入代码模板（直接复制使用）

在你的控制器文件（位于 `controllers/<your_controller>/<your_controller>.py`）中按如下方式导入并调用：

```python
import os
import sys
import numpy as np
from controller import Robot

# 1. 将项目根目录加入 sys.path，确保能导入 config 和 eval_logger
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from eval_logger import EvalLogger, clamp_wheel_speeds, apply_sensor_noise

robot = Robot()
time_step = config.TIME_STEP

# 初始化传感器与电机
gs = [robot.getDevice(f"gs{i}") for i in range(3)]
ps = [robot.getDevice(f"ps{i}") for i in range(8)]
for s in gs + ps:
    s.enable(time_step)

left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

# 2. 初始化评测记录器（controller_name 填 'bbr' / 'er' / 'nr'，maze_name 填 'maze_A' / 'maze_B'）
logger = EvalLogger(controller_name="bbr", maze_name="maze_A", trial_id=1)
rng = np.random.default_rng(config.RANDOM_SEED)

step = 0
try:
    while robot.step(time_step) != -1 and step < config.MAX_STEPS:
        raw_gs = [s.getValue() for s in gs]
        raw_ps = [s.getValue() for s in ps]

        # 3. 统一经过噪声接口（基准模式自动原样返回，Task 4 开启噪声后自动加噪）
        g_vals, p_vals = apply_sensor_noise(raw_gs, raw_ps, rng)

        # ---- 在这里写你的控制算法，计算期望轮速 v_l, v_r ----
        v_l, v_r = 2.0, 2.0
        # ---------------------------------------------------

        # 4. 统一限速并下发给电机
        v_l, v_r = clamp_wheel_speeds(v_l, v_r)
        left_motor.setVelocity(v_l)
        right_motor.setVelocity(v_r)

        # 5. 记录本步数据（若由 Supervisor 传入真实坐标，可补充 x=pos[0], y=pos[2]）
        logger.log_step(step, g_vals, p_vals, v_l, v_r)
        step += 1
finally:
    # 6. 务必关闭文件，确保 CSV 完整落盘
    logger.close()
```

---

## 5. 交接验收清单（推送代码前请自检）

- [ ] 未改动 `config.py` 和 `eval_logger.py`。
- [ ] 控制器在 `T_Maze_A` 和 `T_Maze_B` 下均可正常运行，无语法错误与绝对路径报错。
- [ ] 运行后能在 `results/` 下自动生成 17 列的 `.csv` 日志文件（本地验证即可，`.gitignore` 已默认忽略 CSV，无需提交大量日志到仓库）。
- [ ] 若涉及权重文件（如 ER 的 `Best.npy`）或超参数说明，已放在对应控制器文件夹下并在 commit message 中写明。
