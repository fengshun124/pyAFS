# 从 pyAFS 0.2 迁移

## 保留原有分析结果

升级前，选一个有代表性的级次，保存输入数据、拟合参数、连续谱和归一化光谱。记下 pyAFS 和依赖包的版本。
如果要复现已发表的结果，建议先保留原有算法。安装当前代码后，只需替换导入语句：

```python
from pyafs.legacy import afs
```

原来的调用参数无需修改。旧接口仍然返回字典，默认参数、绘图方式和调试表列名均保持不变。
先用保存的结果核对这个级次，再批量处理其余级次。

## 改用新接口

`pyafs.afs` 现在默认使用经典模式。即使旧脚本能直接运行，拟合出的连续谱也可能不同。
默认半径从波长跨度的 1/10 改为 1/6。经典模式默认不剔除尖峰，保留恰好达到分位数阈值的像素，并在输入波长处直接计算最终回归值。

只有 `wvl`、`intensity` 和 `intensity_err` 可以按位置传入。其余参数请写明名称。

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

即使显式指定旧参数，也不能保证新算法与旧算法的结果完全一致。

## 用同一个级次比较结果

以下示例沿用旧版笔记本的设置，关闭异常值剔除。核对自己的分析时，请换成原脚本的参数。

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
print("连续谱最大相对偏差（%）：",
      np.max(np.abs(100 * (new.blaze / old["blaze"] - 1))))
```

按上述设置拟合示例光谱，归一化流量差的均方根为 0.0111。以旧版连续谱为基准，逐像素计算的最大相对偏差为 6.18%。
这些数值只适用于这个级次和这组参数。请根据自己的测量需求设定容差。

比较新旧接口时，请直接使用数组。`new.compare()` 只接受波长网格相同的另一个 `AFSResult`。
检查谱线深度、等值宽度和级次两端的差异是否在研究允许的误差范围内。
建议另做一次增强模式的比较，以便区分滤波带来的影响。

## 更新后续处理代码

| 旧字典的键 | 新结果的属性 |
| --- | --- |
| `old["norm_intensity"]` | `new.norm_flux` |
| `old["blaze"]` | `new.blaze` |
| `old["norm_intensity_err"]` | `new.norm_flux_err`，未提供输入不确定度时为 `None` |
| `old["debug"]` | `new.diagnostics` 或 `new.to_dataframe(include_diagnostics=True)` |

如果存在相应数据，新结果仍可通过上述字典键读取。请检查依赖调试表的代码。
在新的[导出表](user-guide.md)中，初始连续谱和最终连续谱都使用原始强度单位。

若两次回归使用不同的邻域比例，请用配置对象统一传入算法参数：

```python
from pyafs.config import AFSConfig, LoessConfig

settings = AFSConfig(
    initial_smoothing=LoessConfig(span=0.30),
    final_smoothing=LoessConfig(span=0.20),
)
trial = afs(x, y, config=settings)
new.plot_comparison(trial, labels=("Classic", "Separate spans"))
```
