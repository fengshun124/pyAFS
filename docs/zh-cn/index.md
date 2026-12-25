# pyAFS

pyAFS 是一个 Python 包，用于拟合中阶梯光谱（échelle spectra）的连续谱。
中阶梯光谱由一系列级次组成，每个级次覆盖一段较窄的波长范围。
pyAFS 每次拟合一个级次：输入观测波长和流量，pyAFS 估计平滑的连续谱，再用观测流量除以该连续谱。

归一化后，整个级次的连续谱水平接近 1，便于比较谱线轮廓、测量等值宽度和辨认微弱的谱线。

## 拟合结果

每次拟合都会返回一个 `AFSResult` 对象，拟合结果与输入波长一一对应：

- `fit.blaze`：拟合得到的连续谱，单位与观测流量相同。
- `fit.norm_flux`：归一化流量，等于观测流量除以连续谱。
- 掩码：分别标记有效像素、已剔除的尖峰和参与最终拟合的像素。
- 中间数据和绘图方法：可用来检查拟合过程。

## 方法与模式

pyAFS 提供两种方法：

- **AFS** 只使用观测光谱。
- **ALSFS** 用同一级次的平滑实验室光源光谱约束连续谱的形状，再根据观测光谱确定偏移量、缩放系数和斜率。

两种方法各有两种模式：

- **经典模式**复现 [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) 的方法，也是默认模式。
- **增强模式**仍在实验阶段。它会剔除窄尖峰，并尝试减小选点时偏向高流量像素造成的偏差。
  [模拟结果](enhanced-framework.md)显示，对 AFS 和 ALSFS 而言，谱线彼此分离时，增强模式的连续谱拟合误差比经典模式小；谱线密集时，误差反而更大。

## 如何选择拟合方法

- 只有观测光谱时，使用[经典 AFS](afs/classic.md)。
- 有对应实验室光源光谱时，使用[经典 ALSFS](alsfs/classic.md)。
- 需要减小选点偏差或检查尖峰处理时，使用[增强 AFS](afs/enhanced.md) 或[增强 ALSFS](alsfs/enhanced.md)。

## 安装

pyAFS 1.0 需要 **Python 3.11 或更高版本**，默认包含绘图功能。
从源码安装时，请在仓库根目录运行：

```sh
python -m pip install .
```

从 PyPI 安装时，请运行 `python -m pip install "pyafs-astro>=1.0"`。如果所用的软件源只提供 0.2 版，请按上面的步骤从源码安装。
1.0 版更改了默认拟合算法和返回类型。如果你正在使用 0.2 版，请先阅读[迁移指南](migration.md)，再用新版本重新分析数据。

## 快速开始

安装 pyAFS 1.0 后，可用内置的模拟光谱离线运行两种算法：

```python
from pyafs import afs, alsfs
from pyafs.datasets import load_example

d = load_example()
science = afs(d.wvl, d.flux, d.flux_err)
calibrated = alsfs(d.wvl, d.flux, d.flux_err, lab_flux=d.lab_flux)
print(science.algorithm, calibrated.algorithm, science.version)
```

将两次拟合得到的 `blaze` 分别与模拟时设定的连续谱 `d.continuum` 比较，即可查看拟合误差。

### 复现观测光谱示例

按[示例数据](project.md#示例数据)的说明，从上游获取示例光谱并保存到 `examples/data/`。
然后在仓库根目录下运行以下代码，并用经典 AFS 模式拟合。
示例数据的 `wv` 列是波长（单位为 Å），`intens` 列是观测流量。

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

经典模式从 6,200 个像素中选出 **304 个像素**来定义连续谱。
`fit.blaze` 给出拟合得到的连续谱，`fit.norm_flux` 给出全部 6,200 个波长处的归一化流量。
例如，归一化流量为 0.9，表示该处观测流量比拟合的连续谱低 10%。

查看拟合过程：

```python
fit.plot_process().savefig("continuum.pdf")
```

各面板的含义见[共享使用指南](user-guide.md)，其中也介绍了掩码、比较、导出和常见问题。

## 文档导航

- **共享使用方法：** [准备数据、检查拟合、比较和导出结果](user-guide.md)。
- **AFS：** [概览](afs/index.md)、[经典 AFS](afs/classic.md)、[增强 AFS](afs/enhanced.md)。
- **ALSFS：** [概览](alsfs/index.md)、[经典 ALSFS](alsfs/classic.md)、[增强 ALSFS](alsfs/enhanced.md)。
- **增强模式：** [共享框架](enhanced-framework.md)、[增强 AFS](afs/enhanced.md)、[增强 ALSFS](alsfs/enhanced.md)。
- **参考信息：** [示例](../gallery/)、[旧版迁移](migration.md)、[API 参考](api.rst)、[项目信息](project.md)。

```{toctree}
:hidden:
:maxdepth: 2

使用指南 <user-guide>
AFS <afs/index>
ALSFS <alsfs/index>
增强拟合框架 <enhanced-framework>
示例 <examples/index>
版本迁移 <migration>
API 参考 <api>
项目信息 <project>
```
