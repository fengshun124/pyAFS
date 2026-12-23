# 使用指南：归一化单个级次的光谱

`pyafs.afs` 每次拟合一个级次，返回连续谱和归一化光谱。两者都沿用输入波长网格。
如需对照 [R 版 AFS](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R)，请先用经典模式。
要考察尖峰和噪声对选点的影响，可再试用增强模式。

## 拟合示例光谱

[安装 pyAFS](index.md) 后，在仓库根目录按顺序运行本页的代码。

```python
import pandas as pd
from pyafs import afs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
wvl = order["wv"]
intensity = order["intens"]
classic = afs(wvl, intensity)
print(classic)
```

使用{download}`示例光谱 <../../examples/data/ExampleSpectrum.csv>`时，输出如下：

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=304)
```

这个级次共有 6,200 个像素。经典模式找到 73 个上包络线顶点，用相邻顶点划分窗口，最后选出 304 个像素拟合连续谱。

`classic.blaze` 是最终连续谱，单位与观测强度相同。`classic.norm_flux` 是观测强度与连续谱的比值，没有量纲。
例如，归一化流量为 0.9，表示该处观测强度比拟合的连续谱低 10%。

## 准备数据

所有输入数组都应为一维，长度相同，像素顺序一致。如果波长递减，请同时反转所有数组。

| 参数 | 要求 |
| --- | --- |
| `wvl` | 波长单位为 Å。所有值都必须有限且严格递增。请先处理重复波长。 |
| `intensity` | 观测强度。至少要有 4 个可用像素，最大强度须为正。部分平滑方法需要更多像素。 |
| `intensity_err` | 可选。测量不确定度，单位与强度相同。对未屏蔽且强度有限的像素，须提供有限正值。 |
| `mask` | 可选。`True` 表示拟合时排除该像素。掩码不能跳过波长检查。 |

### 排除一段波长范围

以下示例在拟合时排除 5005 至 5006 Å 的像素。处理自己的光谱时，请根据数据质量标记和谱线位置选择区间。

```python
exclude = (wvl >= 5005) & (wvl <= 5006)
masked = afs(wvl, intensity, mask=exclude)
usable_flux = masked.norm_flux[masked.valid_mask]
usable_wvl = masked.wvl[masked.valid_mask]
```

**掩码只影响拟合，不会删除输出像素。** 归一化时使用的是原始观测强度，因此 `norm_flux` 中仍可能看见已屏蔽的尖峰。
后续测量若需排除这些像素，请用 `valid_mask` 同时筛选波长和流量。

| 属性 | 值为 `True` 时的含义 |
| --- | --- |
| `valid_mask` | 像素强度有限，且未被输入掩码或尖峰滤波器排除。 |
| `outlier_mask` | 尖峰滤波器剔除了该像素。 |
| `vertex_mask` | 该像素是上包络线的顶点。 |
| `continuum_mask` | 最终连续谱拟合使用了该像素的观测强度。 |

若提供 `intensity_err`，则 `norm_flux_err = intensity_err / blaze`。此计算未计入连续谱拟合本身的不确定度。
若未提供 `intensity_err`，即使程序为选点估计了噪声，`norm_flux_err` 仍为 `None`。

## 检查拟合过程

```python
classic.plot_process().savefig("classic.pdf")
classic.plot_selection(show_windows=True, xlim=(5000, 5020)).savefig("selection.pdf")
```

绘图直接读取已有结果。`xlim` 只改变显示范围。若要指定文件名，请像上例一样使用 `savefig`。
`afs` 的 `plot` 参数可接受目录路径。例如，`plot="figures"` 将图保存为 `figures/afs_process.png`，并覆盖同名文件。

可用 `plot_process(stages=[...])` 选择要查看的阶段：

| 阶段 | 检查内容 |
| --- | --- |
| `preprocessing` | 将剔除的尖峰与相邻谱线的轮廓比较。默认只在启用滤波器时显示此图。 |
| `envelope` | 检查孤立尖峰或宽吸收线是否改变了上包络线。 |
| `initial` | 比较上包络线与初始连续谱。 |
| `selection` | 检查每个窗口的阈值。留意入选像素是否全部落在吸收线内。 |
| `continuum` | 检查级次两端和入选像素稀疏处的最终连续谱。 |
| `normalization` | 比较两次归一化的结果，尤其注意宽谱线的线翼。 |

经典模式沿用 R 版对最后一个顶点的处理。在示例光谱中，`classic.diagnostics.alpha_envelope[-2]` 为 `NaN`。
初始回归跳过该点，但仍在所有输入波长处计算连续谱。

### 调整经典模式的参数

建议每次只改一个参数。下面的例子降低了选点分位数，两次局部回归的邻域比例均保持不变。

```python
lower = afs(wvl, intensity, quantile=0.90)
print(classic.continuum_mask.sum(), lower.continuum_mask.sum())
classic.plot_comparison(lower, labels=("q = 0.95", "q = 0.90")).savefig("quantile.pdf")
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `alpha_radius` | 波长跨度的 1/6 | 设置缩放后平面上的半径。半径越大，满足条件的三角形越多。 |
| `quantile` | `0.95` | 取值范围为 0 到 1，含两个端点。降低分位数会放宽选点条件，也可能选入吸收线内的像素。 |
| `span` | `0.25` | 每次局部回归所用的样本比例，大于 0 且不超过 1。比例越大，参与平滑的样本越多。 |
| `include_vertices` | `False` | 设为 `True` 时，所有上包络线顶点都参与最终拟合，包括低于阈值的顶点。 |

每个窗口都包含两个端点。只要任一窗口选中公共端点，该像素就参与最终拟合，且只计一次。
初始连续谱用于计算选点时的强度比。最终拟合使用入选像素的原始强度。

## 评估增强模式

```python
enhanced = afs(wvl, intensity, mode="enhanced")
enhanced.plot_outliers().savefig("spikes.pdf")
comparison = classic.compare(enhanced)
comparison.plot().savefig("comparison.pdf")
print(comparison.continuum_rms, comparison.flux_rms)
```

增强模式用局部中位数和中位绝对偏差（MAD）检测正向尖峰，默认宽度上限为 1.8 个像素。
如果指定仪器分辨本领 `resolving_power`，宽度上限改为当地一个分辨单元所占像素数的 0.8 倍。
测量窄发射线前，请检查 `outlier_mask`，确认谱线是否被误判为尖峰。

`noise_aware` 根据噪声水平降低各窗口的阈值。若未提供测量不确定度，程序根据相邻像素强度的三阶差分估计整个级次的噪声。
有效的三阶差分少于 3 个时，程序改用一阶差分。若噪声随波长变化明显，单一估计值可能不适用。

最终拟合采用 Whittaker 平滑法，限制连续谱斜率沿像素序列的变化。若提供 `intensity_err`，入选像素的权重与方差成反比。
两种模式默认都不对工作光谱降噪。若要在构造上包络线前平滑工作光谱，请设置 `denoise_method="savgol"`。

### 解读差异

`classic.compare(enhanced)` 以经典模式为基准。两次拟合的波长网格必须完全相同。

| 属性 | 定义 |
| --- | --- |
| `continuum_difference` | 逐像素计算 `100 * (enhanced.blaze / classic.blaze - 1)`，单位为百分比 |
| `continuum_rms` | 整个波长网格上连续谱相对差异的均方根，单位为百分比 |
| `flux_difference` | 逐像素计算 `enhanced.norm_flux - classic.norm_flux` |
| `flux_rms` | 两次拟合中均有效的像素上，归一化流量差的均方根。没有共同有效像素时为 `NaN`。 |
| `mask_agreement` | 两次都选中或两次都未选中的像素占全部像素的比例 |

连续谱相对差异为正，表示增强模式给出的连续谱更高。对相同的正观测强度，归一化流量就更低。
这些指标反映两次拟合的一致程度。要判断准确度，请使用已知连续谱的光谱。

## 保存结果

```python
table = enhanced.to_dataframe(include_diagnostics=True)
table.to_csv("normalized.csv", index=False)
print(enhanced.config)
```

每行对应一个输入像素。`to_dataframe()` 默认导出以下各列：

| 列名 | 含义 |
| --- | --- |
| `wvl` | 波长，单位为 Å |
| `intensity`、`blaze` | 观测强度和最终连续谱，均使用输入强度单位 |
| `norm_intensity` | 归一化流量，无量纲，等同于 `enhanced.norm_flux` |
| `valid_mask`、`outlier_mask`、`vertex_mask`、`continuum_mask` | 上文介绍的四种像素标记 |
| `intensity_err`、`norm_intensity_err` | 输入和归一化后的不确定度。仅在提供 `intensity_err` 时导出。 |

设置 `include_diagnostics=True` 后，导出表增加 9 列。示例光谱没有输入不确定度，因此共导出 17 列。

| 新增列 | 含义 |
| --- | --- |
| `working_intensity` | 填补缺失值并按设置滤波后的工作光谱，单位与输入强度相同 |
| `noise` | 噪声估计值，单位与输入强度相同。若提供 `intensity_err`，程序使用该数组，并对输入时排除的位置插值。 |
| `alpha_envelope`、`initial_blaze` | 上包络线和初始连续谱，单位与输入强度相同 |
| `initial_norm_intensity` | 观测强度与初始连续谱之比 |
| `continuum_weights` | 最终拟合的相对权重，无量纲。未入选像素权重为零。 |
| `final_blaze`、`continuum` | 两列均与 `blaze` 相同 |
| `final_norm_intensity` | 与 `norm_intensity` 相同 |

`enhanced.diagnostics.quantile_thresholds` 每个窗口只有一个值，因此不在逐像素导出表中。
`enhanced.diagnostics.vertex_indices` 中的相邻索引给出窗口的两个端点。为便于复现，请同时保存输入掩码和拟合参数。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 波长未通过严格递增检查 | 检查非有限值和重复波长。如果波长整体递减，请同时反转所有数组。 |
| α 形状为空 | 增大 `alpha_radius`。检查波长单位和孤立尖峰。 |
| 最终拟合的样本不足 | 检查掩码。若入选像素过少，可降低 `quantile`。 |
| 连续谱出现非正值 | 检查观测强度、级次两端的入选像素和平滑参数。 |
| 0.2 版脚本的关键字参数无法识别 | 用 `from pyafs.legacy import afs` 保留[旧版接口](migration.md)。 |

与 R 版逐像素比较的步骤见[测试说明](project.md)。
