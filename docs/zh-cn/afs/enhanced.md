# 增强 AFS

增强 AFS 是[经典 AFS](classic.md) 的实验性扩展。
它通过估计噪声、重新考虑所有有效像素并加权最终的 Whittaker 拟合，减小优先选取流量较高的像素带来的偏差。
共同推导见[增强拟合框架](../enhanced-framework.md)。

## 增强 AFS 的拟合步骤

剔除尖峰后，α 形状上包络线和初始回归给出起始连续谱。
增强 AFS 使用[增强拟合框架](../enhanced-framework.md)中按噪声调整的首次选点。
首次拟合 $B^{(0)}$ 已经采用最终的 Whittaker 平滑器和相对逆方差权重，每个首次入选像素的概率取一。
设置 `selection_method="noise_aware"` 时，拟合在 $B^{(0)}$ 后结束，`diagnostics.seed_mask` 为 `None`。
默认使用 `"probabilistic"`，保留首次选点标记并继续概率更新。

每次更新时，增强 AFS 使用[增强拟合框架](../enhanced-framework.md)中的连续谱概率。
它默认采用 $\rho(z)=z^2$ 和作用于二阶差分的 [Whittaker 惩罚](classic.md)，最小化加权目标函数。
每个保留像素在数据项中的相对权重为 $p_i v_i$。
停止条件和收敛判据见[增强拟合框架](../enhanced-framework.md)。

## 使用增强 AFS

```python
enhanced = afs(wvl, flux, mode="enhanced")
enhanced.plot_outliers().savefig("spikes.pdf")
comparison = classic.compare(enhanced)
comparison.plot().savefig("comparison.pdf")
print(comparison.continuum_rms, comparison.norm_flux_rms)
```

增强模式默认启用尖峰滤波器、先按噪声调整阈值选点再做概率迭代，并在最终拟合中使用 Whittaker 平滑。
默认不对工作光谱降噪。

尖峰滤波器用局部中位数和对应的中位数绝对偏差（MAD）检测正向尖峰，默认宽度上限为 1.8 个像素。
如果指定仪器分辨本领 `resolving_power`，宽度上限改为该处一个分辨单元所占像素数的 0.8 倍。

```{warning}
滤波器可能把窄发射线误判为尖峰。
测量这些谱线前，请对照观测光谱检查 `outlier_mask`。
```

若未提供 `flux_err`，增强模式会用三阶差分估计局部噪声。
程序先根据噪声调整各窗口的选点阈值，完成首次拟合；随后逐个评估所有有效像素。
即使某个像素最初低于阈值，也有机会参与最终拟合。

```python
d = enhanced.diagnostics
print(d.refinement_iterations, d.refinement_converged)
print(d.seed_mask.sum(), enhanced.continuum_mask.sum())
```

如果达到迭代上限仍未收敛，请检查选点图，并用 `selection_method="noise_aware"` 查看迭代前的结果。
最终拟合采用 Whittaker 平滑法，限制连续谱斜率沿像素序列的变化。
各像素的权重取决于它属于连续谱的概率和噪声方差。

下表列出主要设置。
这些参数可在单次拟合中直接传入，也可放入配置对象重复使用；`result.config` 会记录实际使用的参数。

| 参数 | 增强模式默认值 | 作用 |
| --- | --- | --- |
| `outlier_method` | `"hampel"` | 剔除正向窄尖峰。设为 `None` 可关闭。 |
| `denoise_method` | `None` | 设为 `"savgol"` 时仅平滑工作光谱。 |
| `selection_method` | `"probabilistic"` | 设为 `"noise_aware"` 可在首次增强拟合后停止。 |
| `initial_smoothing` | `"loess"` | 平滑上包络线，也可用 `"spline"` 或 `"whittaker"`。 |
| `final_smoothing` | `"whittaker"` | 拟合最终连续谱，也可用 `"loess"` 或 `"spline"`。 |
| `include_vertices` | `False` | 设为 `True` 时，所有上包络线顶点都加入选点。 |
| `resolving_power` | `None` | 按该处分辨单元而非 1.8 像素宽度上限限制尖峰。 |

若要跨级次重复使用滤波和平滑设置，请通过 `AFSConfig` 传入配置，不要同时传入算法参数。

```python
from pyafs.config import AFSConfig, HampelConfig, LoessConfig, WhittakerConfig

config = AFSConfig(
    mode="enhanced",
    outlier=HampelConfig(window=11, sigma=6),
    initial_smoothing=LoessConfig(span=0.25),
    final_smoothing=WhittakerConfig(smoothness=1e6, order=2),
)
fit = afs(wvl, flux, config=config)
```

## 实验结果

[噪声示例](../../gallery/plot_noise.py)中，两次拟合都用 Whittaker 平滑，便于观察重新加权的效果。[宽谱线和混合谱线示例](../../gallery/plot_blends.py)展示了重新加权失效的情况。这两项实验都没有单独检验更换平滑方法的效果。

以下示例结果使用 Xu et al. 的原始观测示例文件。
这些文件未随 pyAFS 再分发。
获取方法见[示例数据](../project.md#示例数据)，保存到 `examples/data/` 后即可运行。
在该级次上使用默认参数时，增强 AFS 拟合收敛。
下表列出选点数和[共享使用指南](../user-guide.md)中定义的连续谱均方根差。

| 拟合 | 经典模式入选 | 增强模式首次选点 | 增强模式最终入选 | 更新次数 | 相对经典模式的连续谱均方根差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AFS | 304 | 1,403 | 2,593 | 45 | 1.73% |

这些百分比反映增强模式相对经典模式改变了多少连续谱。
从[两种模式的对比图](../../gallery/plot_modes.py)中可以看出差异出现的位置。

模拟基准测试每组包含 800 个像素，独立生成 20 组噪声，拟合时提供测量不确定度，模拟的真实连续谱符合光源模型。
下表先对每个级次计算 $100(\hat B/B-1)$ 的均方根，再对 20 次结果取平均，单位为百分比。
箭头两侧分别为首次拟合和迭代后的误差。
每组模拟的 20 次概率迭代均满足收敛条件，包括最后一组迭代后误差反而增大的情况。

| 模拟光谱 | 信噪比 | AFS：首次 → 迭代后 |
| --- | ---: | ---: |
| 无谱线 | 50 | 0.613 → 0.243 |
| 无谱线 | 150 | 0.201 → 0.085 |
| 无谱线 | 300 | 0.111 → 0.063 |
| 1 条宽吸收线 | 100 | 8.734 → 2.465 |
| 12 条未受混合影响的吸收线 | 100 | 0.221 → 0.154 |
| 100 条混合吸收线 | 100 | 24.316 → 25.560 |

[Xu et al. (2019)](https://arxiv.org/abs/1904.10065) 在第 2.4.2 节和图 10 中指出，宽吸收线会拉低上包络线，归一化后的光谱却可能看起来很合理。
在单条宽吸收线的模拟中，明显低于拟合连续谱的像素在迭代中获得较低的权重，均方根误差从 8.734% 降至 2.465%。在 12 条吸收线未受混合影响的模拟中，谱线之间的像素有助于约束局部连续谱，迭代后的均方根误差为 0.154%。

```{warning}
最后一组模拟中，所有像素都落在吸收线内。
首次拟合和迭代后的连续谱都偏低，迭代后误差反而增大。
如何利用额外信息约束拟合，见[增强拟合框架](../enhanced-framework.md)末节。
```

## 局限

在 [20 个谱线密集的模拟级次](../enhanced-framework.md#迭代能否保留谱线等值宽度)中，增强 AFS 仅在 4 个级次上比经典 AFS 更准确地恢复了等值宽度。
在原始观测示例级次中[注入宽吸收线](../../gallery/plot_injection.py)后，增强 AFS 恢复的等值宽度变化量的绝对相对误差中位数为 35.3%，经典 AFS 为 26.2%。
原始观测示例文件见[示例数据](../project.md#示例数据)。

- 基准测试仅覆盖模拟连续谱和一个观测示例级次。
  在整批光谱中启用增强模式前，请先测试有代表性的观测级次。
- 收敛只说明迭代更新不再改变连续谱，并不表示连续谱正确。
- 先验概率和分布宽度是固定的模型设定；这些概率只作为拟合权重，不是经过校准的置信区间。
- 重采样会使相邻像素的噪声相关，从而破坏三阶差分的方差估计。
  有实测 `flux_err` 时应优先使用。
- 尖峰滤波器可能误删窄发射线。
  测量这些谱线前请检查 `outlier_mask`。

共同推导和假设见[增强拟合框架](../enhanced-framework.md)。
