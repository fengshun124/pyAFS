# 用 pyAFS 拟合连续谱

pyAFS 每次处理阶梯光栅光谱的一个级次。它用各像素的观测强度除以拟合得到的连续谱，保留原来的波长网格。
准备好波长数组 `wvl`（单位为 Å）和观测强度数组 `intensity` 后，运行以下代码：

```python
from pyafs import afs

fit = afs(wvl, intensity)
flux = fit.norm_flux
fit.plot_process().savefig("continuum.pdf")
```

先按[使用指南](user-guide.md)拟合示例光谱，查看哪些像素参与了连续谱拟合。
[示例](examples/index.rst)展示了调整分位数或剔除尖峰对拟合结果的影响。

## 安装

请使用 Python 3.10 或更高版本。要使用本文档中的接口，请在与文档版本对应的仓库根目录下运行：

```sh
python -m pip install .
```

如果脚本依赖 pyAFS 0.2 的计算结果，请参阅[旧版脚本迁移说明](migration.md)。

```{toctree}
:hidden:
:maxdepth: 2

使用指南 <user-guide>
版本迁移 <migration>
算法 <algorithm>
示例 <examples/index>
API 参考 <api>
项目信息 <project>
```
