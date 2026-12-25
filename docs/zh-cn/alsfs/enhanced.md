# 增强 ALSFS

增强 ALSFS 是[经典 ALSFS](classic.md) 的实验性扩展。
它使用[增强拟合框架](../enhanced-framework.md)中的噪声估计和概率模型，在首次选点时加上整个级次的分位数阈值，并用稳健损失拟合光源模型。

## 增强 ALSFS 的拟合步骤

[Škoda et al. (2008)](https://arxiv.org/abs/1112.4012) 发现，用平场光谱相除后，中阶梯光谱中仍有残余的闪耀函数（blaze function）结构。测量宽而浅的吸收线时，这种残差尤其值得留意。
两种 ALSFS 模式都通过缩放光源流量、加上常数项和波长的一次项来拟合观测级次。增强模式调整了各观测像素对这三个系数的影响。

增强 ALSFS 在构造上包络线前先剔除正向窄尖峰。
首次选点的阈值结合[增强拟合框架](../enhanced-framework.md)中的按噪声调整窗口阈值和经典 ALSFS 使用的整个级次阈值 $Q_{2q-1}$。
首次拟合 $B^{(0)}$ 已经采用光源模型的稳健平滑 L1 目标，每个首次入选像素的概率取一。
设置 `selection_method="noise_aware"` 时，拟合在 $B^{(0)}$ 后结束，`diagnostics.seed_mask` 为 `None`。
默认使用 `"probabilistic"`，保留首次选点标记并继续概率更新。

每次更新时，增强 ALSFS 计算[增强拟合框架](../enhanced-framework.md)中的连续谱概率。
它使用[经典 ALSFS](classic.md) 中的光源模型，取 $R=0$，$\rho(z)=2(\sqrt{1+z^2}-1)$。
由导数 $\rho'(z)=2z/\sqrt{1+z^2}$ 可得有效权重 $p_iv_i/\sqrt{1+z_i^2}$。
停止条件和收敛判据见[增强拟合框架](../enhanced-framework.md)。

## 使用增强 ALSFS

```python
enhanced = alsfs(
    order.wv, order.intens, lab_flux=lab.intens, lab_wvl=lab.wv, mode="enhanced"
)
classic.plot_comparison(enhanced).savefig("alsfs-comparison.pdf")
enhanced.plot_selection(show_windows=True).savefig("alsfs-selection.pdf")
print(enhanced.diagnostics.seed_mask.sum(), enhanced.continuum_mask.sum())
print(
    enhanced.diagnostics.refinement_iterations,
    enhanced.diagnostics.refinement_converged,
)
```

查看[对比图](../../gallery/plot_alsfs.py)时，请留意级次两端。
在两次拟合出现差异的位置，请检查相应区间的入选像素，并对照 `enhanced.outlier_mask` 确认是否误删了窄发射线。
设置 `selection_method="noise_aware"` 可在首次稳健拟合后停止，不再继续迭代。
指定 `resolving_power` 可按该处分辨单元限制尖峰宽度。

尖峰滤波器、光源光谱要求和共享结果字段见 [ALSFS 概览](index.md)及[共享使用指南](../user-guide.md)。

## 实验结果

下表中的模拟假设光源模型能准确描述真实连续谱。在[另一组模拟](../enhanced-framework.md#迭代能否保留谱线等值宽度)中，给连续谱叠加振幅为 2.5% 的正弦变化后，增强 ALSFS 的连续谱均方根误差从 0.062% 升至 1.945%。如果模型无法描述这种随波长变化的趋势，调整权重也无法消除偏差。

以下示例结果使用 Xu et al. 的原始观测示例文件。
这些文件未随 pyAFS 再分发。
获取方法见[示例数据](../project.md#示例数据)，保存到 `examples/data/` 后即可运行。
在该级次上使用默认参数时，增强 ALSFS 拟合收敛。
下表列出选点数和[共享使用指南](../user-guide.md)中定义的连续谱均方根差。

| 拟合 | 经典模式入选 | 增强模式首次选点 | 增强模式最终入选 | 更新次数 | 相对经典模式的连续谱均方根差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALSFS | 223 | 598 | 2,188 | 48 | 2.27% |

这些百分比反映增强模式相对经典模式改变了多少连续谱。
从 [ALSFS 拟合对比图](../../gallery/plot_alsfs.py)中可以看出差异出现的位置。

模拟基准测试每组包含 800 个像素，独立生成 20 组噪声，拟合时提供测量不确定度，模拟光源光谱与真实连续谱满足 ALSFS 的模型假设。
下表先对每个级次计算 $100(\hat B/B-1)$ 的均方根，再对 20 次结果取平均，单位为百分比。
箭头两侧分别为首次拟合和迭代后的误差。
每组模拟的 20 次概率迭代均满足收敛条件，包括最后一组迭代后误差反而增大的情况。

| 模拟光谱 | 信噪比 | ALSFS：首次 → 迭代后 |
| --- | ---: | ---: |
| 无谱线 | 50 | 3.297 → 0.170 |
| 无谱线 | 150 | 1.105 → 0.045 |
| 无谱线 | 300 | 0.553 → 0.022 |
| 1 条宽吸收线 | 100 | 1.407 → 0.393 |
| 12 条未受混合影响的吸收线 | 100 | 1.488 → 0.112 |
| 100 条混合吸收线 | 100 | 23.196 → 25.592 |

在信噪比为 50 的无谱线模拟中，可以单独考察[优先选取流量较高的像素带来的偏差](../enhanced-framework.md)。
首次拟合和后续迭代使用相同的光源模型和稳健损失函数。允许最初低于阈值的像素按概率加权重新参与拟合后，均方根误差从 3.297% 降至 0.170%。

```{warning}
最后一组模拟中，所有像素都落在吸收线内。
首次拟合和迭代后的连续谱都偏低，迭代后误差反而增大。
仅凭光源光谱的形状无法确定连续谱的绝对流量。
测量谱线前，可利用级次重叠区或恒星光谱模型约束拟合，详见[增强拟合框架](../enhanced-framework.md)末节。
```

## 局限

在 [20 个谱线密集的模拟级次](../enhanced-framework.md#迭代能否保留谱线等值宽度)中，增强 ALSFS 仅在 6 个级次上比经典 ALSFS 更准确地恢复了等值宽度。查看[注入检验](../../gallery/plot_injection.py)时，除了误差中位数，还要检查目标波长处的误差。

- 基准测试仅覆盖模拟连续谱和一个观测示例级次。
  在整批光谱中启用增强模式前，请先测试有代表性的观测级次。
- 收敛只说明迭代更新不再改变连续谱，并不表示连续谱正确。
- 先验概率和分布宽度是固定的模型设定；这些概率只作为拟合权重，不是经过校准的置信区间。
- 重采样会使相邻像素的噪声相关，从而破坏三阶差分的方差估计。
  有实测 `flux_err` 时应优先使用。
- 尖峰滤波器可能误删窄发射线。
  测量这些谱线前请检查 `outlier_mask`。
- 平滑的光源光谱只能确定连续谱形状，不能确定其绝对流量。

共同推导和假设见[增强拟合框架](../enhanced-framework.md)。
