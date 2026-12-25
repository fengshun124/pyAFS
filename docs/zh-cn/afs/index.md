# AFS 概览

AFS 在没有实验室光源光谱时，用观测级次本身拟合连续谱。
只有观测光谱时使用 AFS。
如果有对应的实验室光源光谱，请改用 [ALSFS](../alsfs/index.md)。

## 拟合单个级次

按[示例数据](../project.md#示例数据)的说明，从上游获取示例光谱并保存到 `examples/data/`，然后在仓库根目录运行以下示例。

```python
import pandas as pd
from pyafs import afs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
fit = afs(order.wv, order.intens)
print(fit)
```

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=304)
```

经典模式从 6,200 个像素中选出 **304 个像素**拟合连续谱。
`fit.blaze` 是最终连续谱，单位与观测流量相同。
`fit.norm_flux` 是观测流量与连续谱的比值，没有量纲。
例如，归一化流量为 0.9，表示该处观测流量比拟合的连续谱低 10%。

## 选择模式

- [经典 AFS](classic.md) 复现 [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) 的 AFS 算法。
  它沿用论文中的 α 形状上包络线、窗口分位数选点和局部回归拟合。
  复现已有分析或与原始实现比较时，请从经典模式开始。
- [增强 AFS](enhanced.md) 是实验性扩展，用于减小优先选取流量较高的像素带来的偏差。
  它增加尖峰剔除、按噪声选点、概率重加权和 Whittaker 平滑。

## 工作流程

1. 按[共享使用指南](../user-guide.md)准备波长、流量和可选掩码。
2. 使用 [经典 AFS](classic.md) 或 [增强 AFS](enhanced.md) 中的参数调用 `pyafs.afs`。
3. 使用[共享使用指南](../user-guide.md)检查、比较和导出结果。

```{toctree}
:hidden:
:maxdepth: 2

经典 AFS <classic>
增强 AFS <enhanced>
```
