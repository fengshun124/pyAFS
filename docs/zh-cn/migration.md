# 从 pyAFS 0.2 迁移

pyAFS 1.0 需要 Python 3.11 或更高版本。要沿用 0.2 版接口，请选择以下一种方式安装 `legacy` 可选依赖：

- 从源码安装：在仓库根目录运行 `python -m pip install ".[legacy]"`。
- 从 PyPI 安装：运行 `python -m pip install "pyafs-astro[legacy]>=1.0"`。

`legacy` 可选依赖包含 `alphashape` 和 `shapely`。
旧版的离群值剔除和局部回归都需要可选的 `loess` 包。
该包的许可仅允许非商业用途并禁止再分发代码，因此不会自动安装。
请先查阅 [`loess` 的许可](https://pypi.org/project/loess/)，再手动安装，例如运行 `python -m pip install loess`。
若不安装 `loess`，请同时设置 `is_remove_outliers=False`、`primitive_blaze_smoothing="spline"` 和 `final_blaze_smoothing="spline"`。这些设置会改变拟合结果。
兼容接口保留旧参数、默认值和字典返回值，数值计算由 pyAFS 核心模块完成。

## 使用 1.0 版接口

`afs` 和 `alsfs` 的第三个位置参数都表示观测流量的不确定度。调用 `alsfs` 时，请用关键字参数传入实验室光源的流量：`alsfs(x, y, err, lab_flux=lab)`。
1.0 版接口使用 `flux`、`flux_err` 和 `lab_flux`。只有 `pyafs.legacy` 保留了 0.2 版的 `intensity`、`intensity_err` 和 `norm_intensity` 等名称。
要复现拟合结果，请使用原来的输入数组和掩码，并传入 `config=result.config`。

## 保留原有分析结果

升级前，选一个有代表性的级次，保存输入数据、拟合参数、连续谱和归一化流量。
记下 pyAFS 和依赖包的版本。
如果要复现已发表的结果，建议先保留原有算法。
安装当前版本后，只需替换导入语句：

```python
from pyafs.legacy import afs
```

原来的调用参数无需修改。
旧接口仍然返回字典，默认参数、绘图方式和调试表列名均保持不变。
先用保存的结果核对这个级次，再批量处理其余级次。

```{warning}
因为 `alphashape` 仍使用已弃用的 `numpy.matrix` 接口，0.2 兼容路径可能发出 NumPy 的 `PendingDeprecationWarning`。
pyAFS 1.0 保留旧版依赖的现有调用，也不屏蔽这些警告。
这些警告在 1.0 中已知，替换这些已弃用的 NumPy 操作留待后续旧版维护版本。
若需要无警告运行，请使用当前接口。
```

## 改用新接口

`pyafs.afs` 现在默认使用经典模式。
即使旧脚本能直接运行，拟合出的连续谱也可能不同。
默认半径从波长跨度的 1/10 改为 1/6。
经典模式默认不剔除尖峰，保留恰好达到分位数阈值的像素，并在输入波长处直接计算最终回归值。

只有 `wvl`、`flux` 和 `flux_err` 可以按位置传入。
其余参数请写明名称。

| 旧参数 | 新参数 | 注意事项 |
| --- | --- | --- |
| `alpha_radius` | `alpha_radius` | 如需固定几何尺度，请显式指定旧半径。 |
| `continuum_filter_quantile` | `quantile` | 两个相邻窗口中，只要有一个选中公共端点，就保留该像素。 |
| `primitive_blaze_smoothing` | `initial_smoothing` | 可选 `"loess"`、`"spline"` 或 `"whittaker"`。 |
| `final_blaze_smoothing` | `final_smoothing` | 检查级次两端的拟合结果。 |
| `primitive_smooth_frac`、`final_smooth_frac` | `span` 或两个 `LoessConfig` 对象 | 单个 `span` 同时作用于两次 LOESS 拟合。 |
| `*_smooth_degree`、`*_smooth_k`、`*_smooth_s` | `LoessConfig(degree=...)` 或 `SplineConfig(degree=..., s=...)` | 比较样条拟合时，请明确指定次数和平滑因子。 |
| `is_remove_outliers=False` | `outlier_method=None` | 经典模式默认关闭此滤波器。 |
| `is_remove_outliers=True`、`outlier_rolling_*`、`outlier_max_iterations` | `outlier_method="hampel"` 或 `HampelConfig` | 检测规则不同，请检查 `outlier_mask`。 |
| `is_include_intersections=True` | `include_vertices=True` | 旧接口只保留同时满足两个条件的像素。新接口将所有顶点加入已选像素。 |
| `plot="figures"` | `plot="figures"` | 新接口保存一张过程图。若需分开保存，请分别调用各阶段的绘图方法。 |

尖峰剔除和顶点选取会改变进入最终回归的像素。即使逐一对应旧参数，也不能保证新算法与旧算法的结果完全一致。

## 用同一个级次比较结果

以下示例沿用旧版笔记本的设置，关闭异常值剔除。
按[示例数据](project.md#示例数据)的说明，把上游观测文件获取到 `examples/data/` 后再运行。
核对自己的分析时，请换成原脚本的参数。

```python
import numpy as np
import pandas as pd
from pyafs import afs
from pyafs.legacy import afs as legacy_afs

data = pd.read_csv("examples/data/ExampleSpectrum.csv")
x, y = data.wv, data.intens
old = legacy_afs(x, y, is_remove_outliers=False)
new = afs(x, y, mode="classic")
delta = new.norm_flux - old["norm_intensity"]
print("归一化流量差的均方根：", np.sqrt(np.mean(delta**2)))
print("连续谱最大相对偏差（%）：", np.max(np.abs(100 * (new.blaze / old["blaze"] - 1))))
```

按上述设置拟合示例光谱，归一化流量差的均方根为 0.0111。
以旧版连续谱为基准，逐像素计算的最大相对偏差为 6.18%。
这些数值只适用于这个级次和这组参数。
请根据自己的测量需求设定容差。

比较新旧接口时，请直接使用数组。
`new.compare()` 只接受波长网格相同的另一个 `AFSResult`。
检查谱线深度、等值宽度和级次两端的差异是否在研究允许的误差范围内。
建议另做一次增强模式的比较，以便区分滤波带来的影响。

## 更新后续处理代码

| 旧字典的键 | 新结果的属性 |
| --- | --- |
| `old["norm_intensity"]` | `new.norm_flux` |
| `old["blaze"]` | `new.blaze` |
| `old["norm_intensity_err"]` | `new.norm_flux_err`，未提供输入不确定度时为 `None` |
| `old["debug"]` | `new.diagnostics` 或 `new.to_dataframe(include_diagnostics=True)` |

新结果可通过属性或字典键读取 `norm_flux` 和 `blaze`，以及提供不确定度时的 `norm_flux_err`。字典键 `debug` 返回 `to_dataframe(include_diagnostics=True)`；中间数组请通过属性 `diagnostics` 读取。0.2 字典键只在 `pyafs.legacy` 的旧接口中保留。
请检查依赖调试表的代码。
在新的[导出表](user-guide.md)中，初始连续谱和最终连续谱都使用原始流量单位。

若两次回归使用不同的邻域比例，请用配置对象统一传入算法参数：

```python
from pyafs.config import AFSConfig, LoessConfig

settings = AFSConfig(
    initial_smoothing=LoessConfig(span=0.30),
    final_smoothing=LoessConfig(span=0.20),
)
trial = afs(x, y, config=settings)
new.plot_comparison(trial, labels=("0.25 / 0.25", "0.30 / 0.20"))
```
