# pyAFS

pyAFS 是一个用于中阶梯光谱（échelle spectra）连续谱拟合的 Python 包。
中阶梯光谱由一系列级次组成，每个级次覆盖一段较窄的波长范围。
pyAFS 每次拟合一个级次：输入观测波长和流量，pyAFS 估计平滑的连续谱，再用观测流量除以该连续谱。

连续谱归一化使一条级次上的连续谱接近 1。
这样更容易比较谱线轮廓、测量等值宽度和检查弱特征。

## 拟合结果

一次拟合同样返回与输入波长网格相同的 `AFSResult`：

- `fit.blaze`：拟合得到的连续谱，单位与观测流量相同。
- `fit.norm_flux`：归一化流量，等于观测流量除以连续谱。
- 标记有效像素、剔除尖峰和最终拟合像素的掩码。
- 用于检查拟合过程的中间数组和绘图。

## 方法与模式

pyAFS 提供两种方法：

- **AFS** 只使用观测光谱。
- **ALSFS** 使用同一级次的平滑实验室光源光谱提供连续谱形状，由观测光谱确定偏移量、缩放系数和斜率。

两种方法各有两种模式：

- **经典模式**复现 [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) 的方法，也是默认模式。
- **增强模式**是在原论文基础上的新实验性工作，用于剔除窄尖峰并减小只选流量较高的像素带来的偏差。
  各方法页面给出增强算法的推导、基准测试结果和局限。

## 选择起点

- 只有观测光谱时，使用[经典 AFS](afs/classic.md)。
- 有对应实验室光源光谱时，使用[经典 ALSFS](alsfs/classic.md)。
- 需要减小选点偏差或检查尖峰处理时，使用[增强 AFS](afs/enhanced.md) 或[增强 ALSFS](alsfs/enhanced.md)。

## 安装

请使用 Python 3.10 或更高版本。
在与文档版本对应的仓库根目录下运行：

```sh
python -m pip install .
```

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
