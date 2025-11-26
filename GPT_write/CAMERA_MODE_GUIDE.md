# IsaacGym 镜头模式切换指南

## 功能介绍

我为 IsaacGym 的可视化系统添加了**镜头模式切换**功能，您现在可以在以下两种模式之间切换：

### 📷 两种镜头模式

| 模式 | 说明 | 适用场景 |
|------|------|--------|
| **follow** (默认) | 镜头自动跟随机器狗 | 观察机器狗的动作细节 |
| **free** | 自由镜头，需手动控制 | 观察全局地形和多个环境 |

## 使用方法

### 方式 1：使用自由镜头运行

```bash
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=1 \
  --show_gui=True \
  --terrain_type=multiple_gaps \
  --camera_mode=free \
  --use_real_robot=False \
  --save_traj=False
```

### 方式 2：使用跟随镜头（默认）

```bash
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=1 \
  --show_gui=True \
  --terrain_type=multiple_gaps \
  --camera_mode=follow \
  --use_real_robot=False \
  --save_traj=False
```

或简单地省略 `--camera_mode`（默认为 'follow'）：

```bash
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=1 \
  --show_gui=True \
  --terrain_type=multiple_gaps \
  --use_real_robot=False \
  --save_traj=False
```

## 镜头控制

### Free 模式下的操作

在 IsaacGym 的 Viewer 窗口中：

| 操作 | 说明 |
|------|------|
| **鼠标右键 + 拖动** | 旋转镜头 |
| **鼠标中键 + 拖动** | 平移镜头 |
| **鼠标滚轮** | 缩放镜头（放大/缩小） |
| **鼠标左键** | 选择物体 |

### Follow 模式

镜头自动跟随机器狗的位置和姿态，无需手动操作。

## 实现细节

### 修改的文件

#### 1. `/src/robots/robot.py`

**添加的内容：**

- 初始化时添加 `_camera_mode` 属性（默认为 'follow'）
- 添加 `camera_mode` 属性的 getter 和 setter
- 修改 `render()` 方法，根据模式调整镜头行为

```python
# 初始化
self._camera_mode = 'follow'

# 属性访问
@property
def camera_mode(self):
    """Get current camera mode: 'follow' or 'free'"""
    return self._camera_mode

@camera_mode.setter
def camera_mode(self, mode):
    """Set camera mode: 'follow' (follow robot) or 'free' (manual control)"""
    if mode not in ['follow', 'free']:
        raise ValueError(f"Invalid camera mode: {mode}. Must be 'follow' or 'free'")
    self._camera_mode = mode
```

#### 2. `/src/agents/ppo/eval.py`

**添加的内容：**

- 新命令行参数 `--camera_mode`
- 在环境初始化后设置镜头模式

```bash
--camera_mode=free  # 或 follow
```

## 实时切换

虽然当前实现主要通过命令行参数设置，但您也可以通过代码动态切换：

```python
# 在 Python 代码中切换镜头模式
env.robot.camera_mode = 'free'   # 切换到自由镜头
env.robot.camera_mode = 'follow' # 切换回跟随镜头
```

## 完整示例命令

### 示例 1：自由镜头观察多缝隙地形

```bash
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=1 \
  --show_gui=True \
  --terrain_type=multiple_gaps \
  --terrain_difficulty=0.5 \
  --camera_mode=free \
  --use_real_robot=False
```

### 示例 2：跟随镜头观察楼梯地形

```bash
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=1 \
  --show_gui=True \
  --terrain_type=stair \
  --camera_mode=follow \
  --use_real_robot=False
```

### 示例 3：自由镜头观察间隙地形

```bash
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=4 \
  --show_gui=True \
  --terrain_type=gap \
  --camera_mode=free \
  --use_real_robot=False
```

## 参数总结

| 参数 | 可选值 | 默认值 | 说明 |
|------|-------|-------|------|
| `--camera_mode` | `follow`, `free` | `follow` | 镜头模式 |
| `--terrain_type` | 见地形列表 | `stair` | 地形类型 |
| `--show_gui` | `True`, `False` | `True` | 显示可视化 |
| `--num_envs` | 正整数 | 1 | 并行环境数 |

## 常见问题

**Q: 怎样才能看到整个地形？**  
A: 使用 `--camera_mode=free`，然后在 Viewer 中用鼠标拖动和滚轮调整视角。

**Q: 怎样才能专注于观看机器狗的细节动作？**  
A: 使用 `--camera_mode=follow`（默认），镜头会自动跟随。

**Q: Free 模式下如何快速调整视角？**  
A: 使用鼠标中键拖动来平移，右键拖动来旋转，滚轮来缩放。

---

**所有修改已完成并通过语法检查！**
