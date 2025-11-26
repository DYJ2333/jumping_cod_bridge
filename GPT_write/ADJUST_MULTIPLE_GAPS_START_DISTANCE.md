# 多间隙地形起始位置调整指南

## 问题

缝隙序列的起始位置距离机器狗过远，需要调整。

## 解决方案

我已为 `multiple_gaps_terrain` 函数添加了 `start_distance` 参数，用于控制**从地形起始点到第一个间隙的距离**。

## 调整方法

### 方法1：直接修改源代码（简单快速）

编辑文件：`/src/envs/terrain.py`

找到第 254 行（`elif terrain_type == 'multiple_gaps':`），修改这一行：

```python
start_distance = 0.5  # 修改这个值（单位：米）
```

**推荐值参考：**

| 值 | 效果 | 适用场景 |
|-----|------|--------|
| 0.3 | 缝隙离起点很近 | 机器狗需要立即开始跳跃 |
| 0.5 | 缝隙离起点较近 | **当前默认值** |
| 1.0 | 缝隙离起点中等距离 | 普通场景 |
| 1.5 | 缝隙离起点较远 | 需要更多助跑距离 |
| 2.0+ | 缝隙离起点很远 | 训练前期，难度低 |

### 方法2：通过函数调用直接指定（更灵活）

如果需要根据不同的难度或场景动态调整，可以在调用 `multiple_gaps_terrain()` 时传入参数：

```python
multiple_gaps_terrain(
    terrain,
    gap_size=0.15,
    gap_distance=0.45,
    num_gaps=num_gaps,
    gap_depth=0.4,
    platform_size=3.5,
    start_distance=0.8  # ← 在这里指定距离
)
```

## 参数说明

```python
def multiple_gaps_terrain(
    terrain,                    # 地形对象
    gap_size,                   # Gap宽度（米）
    gap_distance,               # Gap中心间距（米）
    num_gaps,                   # Gap数量
    gap_depth,                  # Gap深度（米）
    platform_size=1.,           # 平台宽度（米）
    start_distance=1.5          # ← 起始距离（米，默认1.5m）
)
```

## 地形布局示意

### 当前配置（start_distance=0.5m）

```
机器狗位置
    |
    v
   [起点]--[0.5m平台]--[Gap1]--[平台]--[Gap2]--...
            ↑
        第一个Gap距离起点0.5米
```

### 调整后的示例（start_distance=1.5m）

```
机器狗位置
    |
    v
   [起点]--[1.5m平台]--[Gap1]--[平台]--[Gap2]--...
            ↑
        第一个Gap距离起点1.5米
```

## 完整修改示例

如果您想要更接近机器狗的缝隙序列，可以这样修改：

**文件：** `/src/envs/terrain.py` 第254行

**修改前：**
```python
start_distance = 0.5
```

**修改后：**
```python
start_distance = 0.3  # 更接近起点
```

## 相关参数关系

```
总体布局：
[初始平台] [Gap序列] [剩余空间]
    |
    └─ start_distance 控制这个长度
```

**计算公式：**
- 初始平台长度 = `start_distance`（米）
- 第一个Gap的起始位置 = `start_distance`（米）
- 后续Gap间距 = `gap_distance`（米）
- 总占用长度 ≈ `start_distance + num_gaps × gap_distance`

## 快速测试

修改后可以使用以下命令测试：

```bash
# 使用调整后的参数测试
python -m src.agents.ppo.eval \
  --logdir=data/demo_policy/stair_rl/model_8000.pt \
  --num_envs=1 \
  --show_gui=True \
  --terrain_type=multiple_gaps \
  --terrain_difficulty=0.5
```

## 常见调整场景

### 场景1：缝隙太远，机器狗跑不到
→ **减小 `start_distance`**（推荐：0.3-0.5）

### 场景2：缝隙太近，机器狗没有助跑空间
→ **增加 `start_distance`**（推荐：1.0-2.0）

### 场景3：想要最小化地形
→ **设置 `start_distance=0.2`**

### 场景4：想要最大化助跑空间
→ **设置 `start_distance=2.5+`**

---

**修改已应用到：**
- ✓ `/src/envs/terrain.py` - 函数定义和调用
- ✓ 代码已通过语法检查
- ✓ 即时生效，无需重新编译
