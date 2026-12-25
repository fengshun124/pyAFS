# 项目信息

pyAFS 是独立的 Python 中阶梯光谱连续谱拟合实现。
它独立于原始 R 项目。

## 引用

使用 pyAFS 时，请引用以下论文：

[Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47),
<cite lang="en">Modeling the Echelle Spectra Continuum with Alpha Shapes and Local Regression Fitting</cite>,
The Astronomical Journal, 157, 243.

```latex
@ARTICLE{2019AJ....157..243X,
       author = {{Xu}, Xin and {Cisewski-Kehe}, Jessi and {Davis}, Allen B. and {Fischer}, Debra A. and {Brewer}, John M.},
        title = "{Modeling the Echelle Spectra Continuum with Alpha Shapes and Local Regression Fitting}",
      journal = {\aj},
     keywords = {instrumentation: spectrographs, methods: data analysis, methods: statistical, techniques: radial velocities, techniques: spectroscopic, Astrophysics - Instrumentation and Methods for Astrophysics},
         year = 2019,
        month = jun,
       volume = {157},
       number = {6},
          eid = {243},
        pages = {243},
          doi = {10.3847/1538-3881/ab1b47},
archivePrefix = {arXiv},
       eprint = {1904.10065},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2019AJ....157..243X},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

请记录 `result.version`、`result.algorithm`、`result.config`、输入光谱和掩码。

## 示例数据

`pyafs.datasets.load_example()` 生成离线合成示例，供快速开始、仓库测试和默认图表示例使用。
因为未能获得再分发这些观测数据的明确许可，[Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) 的原始观测示例文件未随 pyAFS 再分发。
这些文件保留在固定提交的上游[示例目录](https://github.com/xinxuyale/AFS/tree/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples)中，分别是 [ExampleSpectrum.csv](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv) 和 [LabSource.csv](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/LabSource.csv)。
两个文件在相同波长网格上各有 6,200 行数据，`wv` 为波长（单位为 Å），`intens` 为流量。
若要在文档示例和脚本中使用原始观测数据，请在仓库根目录运行以下命令，将它们保存到 `examples/data/`：

```sh
curl -fLo examples/data/ExampleSpectrum.csv https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv
curl -fLo examples/data/LabSource.csv https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/LabSource.csv
```

图表示例脚本和 `examples/normalize.py` 在同时找到这两个文件时使用它们，否则回退到合成示例。
上游仓库将项目许可标为 [GPL v3](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/LICENSE.txt)。
上游仓库没有明确说明允许再分发观测数据；再次分发观测文件前，请与原论文作者确认。
PyPI 归档包不包含观测文件。

## 版本变化

`pyafs.afs` 默认使用经典模式，返回 `AFSResult` 对象。
实验性的增强模式可剔除尖峰、按噪声调整选点阈值，并按概率重新加权。
共同推导见[增强拟合框架](enhanced-framework.md)，结果和基准测试见[增强 AFS](afs/enhanced.md) 与[增强 ALSFS](alsfs/enhanced.md)。
如需保留 0.2 版的计算方式，请参阅[版本迁移](migration.md)。
