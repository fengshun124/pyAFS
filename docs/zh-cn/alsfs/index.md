# ALSFS 概览

如果有同一级次的实验室光源光谱，可以用 `alsfs` 拟合连续谱。
平滑的光源光谱给出连续谱的基本形状，观测光谱决定偏移量、缩放系数和斜率。
只有观测光谱时，请用 [AFS](../afs/index.md)。

## 拟合示例光谱

按[示例数据](../project.md#示例数据)的说明，从上游获取观测光谱和对应的光源光谱并保存到 `examples/data/`，然后在仓库根目录运行以下代码。

```python
import pandas as pd
from pyafs import alsfs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
lab = pd.read_csv("examples/data/LabSource.csv")
classic = alsfs(order.wv, order.intens, lab_flux=lab.intens, lab_wvl=lab.wv)
print(classic)
```

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=223)
```

经典模式用 **223 个像素**估计三个系数。
`classic.blaze` 是拟合得到的连续谱，单位与观测流量相同。
`classic.norm_flux` 给出全部 6,200 个波长处的归一化流量。

```{warning}
光源光谱应平滑、流量为正，且与观测光谱使用相同的波长网格。
传入 `lab_wvl` 可检查两者是否对齐。
省略该参数时，程序假定两个数组已经对齐。
`alsfs` 不会对光源光谱重采样或平滑。
光源光谱中的尖峰可能在归一化光谱中形成伪吸收线。
```

## 选择模式

- [经典 ALSFS](classic.md) 沿用原始 ALSFS 算法，适合复现原作者的示例。
- [增强 ALSFS](enhanced.md) 是实验性扩展，增加尖峰剔除、按噪声选点、概率迭代，并对光源模型做稳健回归。

经典选点规则和拟合目标见[经典 ALSFS](classic.md)，修改后的方法和报告结果见[增强 ALSFS](enhanced.md)。

## 查看拟合系数

```python
a, b, c = classic.diagnostics.lab_coefficients
continuum = a + b * lab.intens + c * order.wv
```

拟合至少需要三个入选像素。
如果光源流量在这些像素上恒定，或随波长呈线性变化，就无法唯一确定三个系数。
请检查光源光谱和掩码。
若入选像素过少，可降低 `quantile`。
`quantile` 默认值为 0.95，取值范围为 0.5 到 1。

通过 `flux_err` 传入观测流量的不确定度。
两种模式均返回 `norm_flux_err = flux_err / blaze`，其中未计入连续谱拟合和光源光谱的不确定度。
经典目标函数见[经典 ALSFS](classic.md)，增强模式的稳健目标见[增强 ALSFS](enhanced.md)。

## 工作流程

1. 按[共享使用指南](../user-guide.md)准备观测数组、光源数组和可选掩码。
2. 使用 [经典 ALSFS](classic.md) 或 [增强 ALSFS](enhanced.md) 中的参数调用 `pyafs.alsfs`。
3. 使用[共享使用指南](../user-guide.md)检查、比较和导出结果。

```{toctree}
:hidden:
:maxdepth: 2

经典 ALSFS <classic>
增强 ALSFS <enhanced>
```
