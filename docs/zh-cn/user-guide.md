# 处理 pyAFS 的结果

本页介绍 [AFS](afs/index.md) 和 [ALSFS](alsfs/index.md) 共用的流程：输入数组、掩码、结果字段、绘图、比较、导出和常见问题。
各方法的公式和参数见 AFS 与 ALSFS 分节。

## 根据测量目标选择拟合方法

只有观测光谱时，先用经典 AFS。若有匹配的实验室光源光谱，也可试用经典 ALSFS。比较不同模式时，请保持波长网格和掩码一致。

- **吸收线未受混合影响：** 如果噪声峰值抬高了连续谱，可试用增强模式。参见[拟合结果与已知连续谱的偏差](../gallery/plot_noise.py)。
- **谱线较宽或密集：** 对照两种模式在谱线中心和线翼处的拟合结果。[谱线密集时，两种增强方法在模拟中的误差都增大了](enhanced-framework.md#迭代能否保留谱线等值宽度)。若看不到连续谱，可借助相邻级次的重叠区或独立模板。
- **测量等值宽度：** 按目标谱线的波长和宽度重复[谱线注入检验](../gallery/plot_injection.py)，检查恢复的变化量能否满足测量精度要求。`norm_flux_err` 不含连续谱拟合的不确定度。

## 准备数据

所有输入数组都应为一维，长度相同，像素顺序一致。
如果波长递减，请同时反转所有数组。

pyAFS 用 `flux` 表示一维光谱流量，可使用流量定标后的物理单位，也可使用任意仪器单位。`flux` 与 `flux_err` 须使用相同单位；连续谱归一化结果 `norm_flux` 无量纲。0.2 旧接口保留原有的 `intensity` 系列名称。

| 参数 | 要求 |
| --- | --- |
| `wvl` | 波长单位为 Å。所有值都必须有限且严格递增。请先处理重复波长。 |
| `flux` | 观测流量。至少要有 4 个可用像素，流量最大值须为正。部分平滑方法需要更多像素。 |
| `flux_err` | 可选。测量不确定度，单位与流量相同。对未屏蔽且流量有限的像素，须提供有限正值。 |
| `mask` | 可选。`True` 表示拟合时排除该像素。掩码不能跳过波长检查。 |

### 排除一段波长范围

以下示例在拟合时排除 5005 至 5006 Å 的像素。
处理自己的光谱时，请根据数据质量标记和对光谱的了解选择区间。

```python
exclude = (wvl >= 5005) & (wvl <= 5006)
masked = afs(wvl, flux, mask=exclude)
usable_flux = masked.norm_flux[masked.valid_mask]
usable_wvl = masked.wvl[masked.valid_mask]
```

```{tip}
归一化使用原始观测流量，因此 `norm_flux` 中仍可能看见已屏蔽的尖峰。
后续测量若需排除这些像素，请用 `valid_mask` 同时筛选波长和流量。
```

| 属性 | 值为 `True` 时的含义 |
| --- | --- |
| `valid_mask` | 像素流量有限，且未被输入掩码或尖峰滤波器排除。 |
| `outlier_mask` | 尖峰滤波器剔除了该像素。 |
| `vertex_mask` | 该像素是上包络线的顶点。 |
| `continuum_mask` | 最终连续谱拟合使用了该像素的观测流量。 |

若提供 `flux_err`，则 `norm_flux_err = flux_err / blaze`。
此计算未计入连续谱拟合本身的不确定度。
若未提供 `flux_err`，即使程序为选点估计了噪声，`norm_flux_err` 仍为 `None`。

## 检查拟合过程

```python
fit.plot_process().savefig("process.pdf")
fit.plot_selection(show_windows=True, xlim=(5000, 5020)).savefig("selection.pdf")
```

绘图直接读取已有结果。
`xlim` 只改变显示范围。
若要指定文件名，请像上例一样使用 `savefig`。
`afs` 和 `alsfs` 的 `plot` 参数可接受目录路径。

```{warning}
`plot="figures"` 会覆盖 `figures/afs_process.png` 或 `figures/alsfs_process.png`。
如需保留多次拟合的图，请用 `savefig` 分别指定文件名。
```

可用 `plot_process(stages=[...])` 选择要查看的阶段：

| 阶段 | 检查内容 |
| --- | --- |
| `preprocessing` | 对照相邻谱线轮廓检查剔除的尖峰。默认只在启用滤波器时显示此图。 |
| `envelope` | 检查孤立尖峰或宽吸收线是否改变了上包络线。 |
| `initial` | 比较上包络线与初始连续谱。 |
| `selection` | 对照各窗口的阈值检查入选像素。采用概率选点时，线段表示首次选点的阈值，散点表示最终入选的像素。 |
| `continuum` | 检查级次两端和入选像素稀疏处的最终连续谱。 |
| `normalization` | 比较初始和最终的归一化光谱，检查拟合是否改变了宽谱线的线翼。 |

## 比较拟合结果

`classic.compare(enhanced)` 以经典模式为基准。
两次拟合的波长网格必须完全相同。

| 属性 | 定义 |
| --- | --- |
| `continuum_difference` | 逐像素计算 `100 * (enhanced.blaze / classic.blaze - 1)`，单位为百分比 |
| `continuum_rms` | 整个波长网格上连续谱相对差异的均方根，单位为百分比 |
| `norm_flux_difference` | 逐像素计算 `enhanced.norm_flux - classic.norm_flux` |
| `norm_flux_rms` | 两次拟合中均有效的像素上，归一化流量差的均方根。没有共同有效像素时为 `NaN`。 |
| `mask_agreement` | 两次都选中或两次都未选中的像素占全部像素的比例 |

连续谱相对差异为正，表示增强模式给出的连续谱更高。
对相同的正观测流量，归一化流量就更低。
这些指标反映两次拟合的一致程度。
要判断准确度，请使用已知连续谱的光谱。

## 保存结果

```python
table = fit.to_dataframe(include_diagnostics=True)
table.to_csv("normalized.csv", index=False)
print(fit.config)
```

每行对应一个输入像素。
`to_dataframe()` 默认导出以下各列：

| 列名 | 含义 |
| --- | --- |
| `wvl` | 波长，单位为 Å |
| `flux`、`blaze` | 观测流量和最终连续谱，均使用输入流量单位 |
| `norm_flux` | 归一化流量，无量纲，等同于 `fit.norm_flux` |
| `valid_mask`、`outlier_mask`、`vertex_mask`、`continuum_mask` | 上文介绍的四种像素标记 |
| `flux_err`、`norm_flux_err` | 输入和归一化后的不确定度。仅在提供 `flux_err` 时导出。 |

设置 `include_diagnostics=True` 后，导出表增加 9 个通用列。
采用概率选点时还会增加 2 列。
示例光谱未提供测量不确定度，共导出 19 列。

| 新增列 | 含义 |
| --- | --- |
| `working_flux` | 填补缺失值并按设置滤波后的工作光谱，单位与输入流量相同 |
| `noise` | 噪声估计值，单位与输入流量相同。若提供 `flux_err`，程序使用该数组，并对输入时排除的位置插值。 |
| `alpha_envelope`、`initial_blaze` | 上包络线和初始连续谱，单位与输入流量相同 |
| `initial_norm_flux` | 观测流量与初始连续谱之比 |
| `continuum_weights` | 最终拟合的相对权重，无量纲。未入选像素权重为零。 |
| `seed_mask`、`continuum_probability` | 首次选点的掩码和最后一次更新使用的连续谱概率。仅在采用概率选点时导出。 |
| `final_blaze`、`continuum` | 两列均与 `blaze` 相同 |
| `final_norm_flux` | 与 `norm_flux` 相同 |

`fit.diagnostics.quantile_thresholds` 每个窗口只有一个值，因此不在逐像素导出表中。
`fit.diagnostics.vertex_indices` 中的相邻索引给出窗口的两个端点。
为便于复现，请同时保存输入掩码和拟合参数。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 波长未通过严格递增检查 | 检查非有限值和重复波长。如果波长整体递减，请同时反转所有数组。 |
| α 形状为空 | 增大 `alpha_radius`。检查波长单位和孤立尖峰。 |
| 最终拟合的样本不足 | 检查掩码。若入选像素过少，可降低 `quantile`。 |
| 连续谱出现非正值 | 检查观测流量、级次两端的入选像素和平滑参数。 |
| 增强模式达到更新次数上限 | 检查选点图和宽谱线，并与 `selection_method="noise_aware"` 的结果比较。 |
| 0.2 版脚本的关键字参数无法识别 | 用 `from pyafs.legacy import afs` 保留[旧版接口](migration.md)。 |
