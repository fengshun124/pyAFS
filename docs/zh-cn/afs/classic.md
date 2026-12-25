# 经典 AFS

经典 AFS 沿用 [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) 提出的方法。
它根据观测级次的上包络线划分选点窗口，再用入选像素拟合连续谱。
实验性扩展见[增强 AFS](enhanced.md)。

宽吸收线可能拉低上包络线，即使归一化后的光谱看起来很合理（[Xu et al. (2019)](https://arxiv.org/abs/1904.10065)，第 2.4.2 节）。请检查谱线两侧的归一化流量是否回到相同的连续谱水平。[谱线注入示例](../../gallery/plot_injection.py)展示了线宽对测量结果的影响。

## 拟合示例光谱

按[示例数据](../project.md#示例数据)的说明，从上游获取示例光谱并保存到 `examples/data/`，然后在仓库根目录运行以下示例。

```python
import pandas as pd
from pyafs import afs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
wvl = order["wv"]
flux = order["intens"]
classic = afs(wvl, flux)
print(classic)
```

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=304)
```

这个级次共有 6,200 个像素。
经典模式找到 73 个上包络线顶点，用相邻顶点划分窗口，最后选出 304 个像素拟合连续谱。

## 上包络线

用 $\lambda_i$ 和 $y_i$ 表示第 $i$ 个像素的波长和流量，$\Delta\lambda$ 表示该级次的波长跨度。
经典模式默认按下式缩放流量并设置半径：

$$
u = \frac{\Delta\lambda}{10\max_i y_i}, \qquad
z_i = u y_i, \qquad \alpha = \frac{\Delta\lambda}{6}.
$$

pyAFS 对点集 $(\lambda_i,z_i)$ 做 Delaunay 三角剖分，保留外接圆半径小于 $\alpha$ 的三角形。
程序根据边的方向找出上边界，在相邻顶点之间做线性插值。
返回的上包络线与观测流量单位相同。

## 选点与归一化

先用局部二次回归（LOESS）平滑上包络线，得到初始连续谱 $B_1$。
相邻两个顶点之间的有效像素组成窗口 $W_j$，包括两个端点。
经典模式按比值 $r_i=y_i/B_1(\lambda_i)$ 选点：

$$
S = \bigcup_j \{ i \in W_j : r_i \ge Q_q(\{r_k:k\in W_j\}) \}.
$$

$Q_q$ 是样本分位数，默认 $q=0.95$。
第二次回归使用集合 $S$ 中各像素的原始流量，在每个输入波长处估计最终连续谱 $B_2$。
归一化流量为 $f_i=y_i/B_2(\lambda_i)$。

两次回归都采用 tricube 权重函数 $(1-|d|^3)^3$，默认的邻域比例为 0.25。
第二次回归按入选像素数计算邻域大小。
因此，选点较稀疏的区域通常需要更宽的波长范围。

## 其他平滑方法

可分别设置 `initial_smoothing` 和 `final_smoothing`。
样条法按波长拟合一元样条。
Whittaker 平滑法则求使下式最小的连续谱：

$$
\sum_i w_i(y_i-b_i)^2 + \rho\sum_i(\Delta^p b_i)^2.
$$

$\Delta^p$ 表示沿探测器像素序列求 $p$ 阶差分。
`WhittakerConfig` 默认取 $p=2$、$\rho=10^6$。
最终拟合时，未入选像素的权重为零。
[增强 AFS](enhanced.md) 会把相对逆方差与估计的连续谱概率结合到这一惩罚项中。

## 调整经典模式的参数

建议每次只改一个参数。
下面的例子降低了选点分位数，两次局部回归的邻域比例均保持不变。

```python
lower = afs(wvl, flux, quantile=0.90)
print(classic.continuum_mask.sum(), lower.continuum_mask.sum())
classic.plot_comparison(lower, labels=("q = 0.95", "q = 0.90")).savefig("quantile.pdf")
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `alpha_radius` | 波长跨度的 1/6 | 设置缩放后平面上的半径。半径越大，满足条件的三角形越多。 |
| `quantile` | `0.95` | 取值范围为 0 到 1，含两个端点。降低分位数会放宽选点条件，也可能选入吸收线内的像素。 |
| `span` | `0.25` | 每次局部回归所用的样本比例，大于 0 且不超过 1。比例越大，参与平滑的样本越多。 |
| `include_vertices` | `False` | 设为 `True` 时，所有上包络线顶点都参与最终拟合，包括低于阈值的顶点。 |

每个窗口都包含两个端点。
只要任一窗口选中公共端点，该像素就参与最终拟合，且只计一次。
初始连续谱用于计算选点时的流量比。
最终拟合使用入选像素的原始流量。

## 检查拟合过程

```python
classic.plot_process().savefig("classic.pdf")
classic.plot_selection(show_windows=True, xlim=(5000, 5020)).savefig("selection.pdf")
```

各绘图阶段的含义见[共享使用指南](../user-guide.md)。

## 与原始实现的比较

经典算法已在 Xu et al. 的观测示例级次上与原始 R 实现核对。
默认经典模式与 [AFS.R](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R) 找出的 73 个顶点和 304 个入选像素完全一致。
两组归一化流量之差的均方根约为 $9.2\times10^{-16}$。

该结果仅适用于这个观测示例级次。
对于较短的级次或不连通的边界，两种实现的结果可能不同。
