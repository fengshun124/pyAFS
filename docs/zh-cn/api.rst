API 参考
========

用 ``from pyafs import afs`` 导入拟合函数。输出列的含义见 :doc:`user-guide`。
如需复现旧版结果，请先阅读 :doc:`migration`。下列签名和英文说明直接取自 Python 接口。

拟合单个级次
------------

按波长递增的顺序传入 ``wvl`` 和 ``intensity``。第三个位置参数 ``intensity_err``
表示强度的测量不确定度。其余参数须按名称传入。
``mode="classic"`` 为默认模式。``mode="enhanced"`` 为实验性增强模式。

.. autofunction:: pyafs.afs

配置参数
--------

可用 ``AFSConfig`` 保存一组参数，供多个级次共用。使用 ``config`` 后，请勿再单独传入算法参数。
``resolve`` 根据当前级次的波长跨度确定半径及各阶段的方法。

.. autoclass:: pyafs.AFSConfig
   :members: resolve

``LoessConfig`` 指定局部回归的邻域比例和多项式次数。``SplineConfig`` 指定样条平滑因子和次数。
``WhittakerConfig`` 指定惩罚系数和差分阶数。

.. autoclass:: pyafs.config.LoessConfig
.. autoclass:: pyafs.config.SplineConfig
.. autoclass:: pyafs.config.WhittakerConfig

``HampelConfig`` 控制尖峰检测阈值。``SavgolConfig`` 控制工作光谱的平滑程度。
两者的窗口长度均以像素为单位，须为不小于 3 的奇数。

.. autoclass:: pyafs.config.HampelConfig
.. autoclass:: pyafs.config.SavgolConfig

结果与绘图
----------

``plot()`` 显示拟合概况，``plot_process()`` 展示各阶段的结果。
用 ``xlim=(左端波长, 右端波长)`` 指定显示范围，用 ``figsize`` 指定图的宽度和高度（英寸）。
单面板绘图方法可通过 ``ax`` 使用已有的坐标轴。

.. autoclass:: pyafs.AFSResult
   :members:

``diagnostics`` 保存中间结果。``snr`` 是初始连续谱与估计噪声之比。

.. autoclass:: pyafs.AFSDiagnostics
   :members: snr

用 ``compare`` 比较两个拟合结果。若有多个结果，请将标签与结果组成的字典传给
``plot_comparison``，并用 ``reference`` 指定基准标签。

.. autoclass:: pyafs.AFSComparison
   :members: plot

.. autofunction:: pyafs.plotting.plot_comparison

旧版接口
--------

此函数保留 0.2 版的默认参数、计算方法和字典返回值。

.. autofunction:: pyafs.legacy.afs
