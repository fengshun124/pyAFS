"""Localize generated pages before Sphinx indexes them."""

import re
from pathlib import Path

EXAMPLES = {
    "plot_noise": (
        "在噪声中恢复已知连续谱",
        "比较信噪比 50 下增强 AFS 的首次拟合和迭代结果。",
    ),
    "plot_blends": (
        "比较宽吸收线和混合吸收线",
        "比较信噪比 100 下的宽吸收线和混合吸收线。",
    ),
    "plot_injection": (
        "注入吸收线检验等值宽度",
        "在 12 个位置注入吸收线，比较等值宽度误差。图中标明了数据来源。复现观测结果需要上游的两个 CSV 文件。",
    ),
    "plot_alsfs": (
        "比较两种 ALSFS 拟合结果",
        "比较经典和增强 ALSFS 的拟合结果。",
    ),
    "plot_order": (
        "拟合单个级次",
        "查看单个级次从上包络线到归一化流量的拟合过程。",
    ),
    "plot_modes": (
        "比较两种模式",
        "比较经典模式和增强模式的 AFS 连续谱拟合。",
    ),
    "plot_quantile": (
        "调整分位数",
        "在示例级次上比较分位数 0.95 和 0.90。",
    ),
    "plot_spike": (
        "剔除尖峰",
        "展示增强 AFS 剔除一个注入尖峰的结果。",
    ),
}


def configure(app, config):
    if config.language != "zh_CN":
        return
    config.html_theme_options["search_bar_text"] = "搜索文档"
    config.html_theme_options["icon_links_label"] = "相关链接"
    # Translate before execution so the downloaded scripts and notebooks match.
    gallery = Path(app.confdir) / "_build" / "zh-gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    config.sphinx_gallery_conf["examples_dirs"] = str(gallery)
    (gallery / "README.rst").write_text(
        "示例\n====\n\n下载脚本后，请在仓库根目录运行。示例包括拟合诊断、已知连续谱的模拟实验和谱线注入检验。\n",
        encoding="utf-8",
    )
    for script in (Path(app.confdir) / "gallery").glob("plot_*.py"):
        title, intro = EXAMPLES[script.stem]
        _, _, body = script.read_text(encoding="utf-8").split('"""', 2)
        (gallery / script.name).write_text(
            f'"""\n{title}\n{"==" * len(title)}\n\n{intro}\n"""{body}', encoding="utf-8"
        )
    app.connect("autodoc-process-docstring", translate_api)
    app.connect("source-read", translate_gallery)
    app.connect("html-page-context", translate_controls)


FIGURE_DESCRIPTIONS = {
    "plot_noise": "无谱线模拟中首次拟合和迭代后连续谱相对真值的偏差",
    "plot_blends": "单条宽吸收线和混合吸收线下的连续谱拟合及误差",
    "plot_injection": "两种线宽下经典模式与增强模式在十二个位置的等值宽度变化量误差",
    "plot_alsfs": "两种 ALSFS 模式的连续谱、相对差异、归一化光谱及归一化流量差",
    "plot_order": "上包络线、初始连续谱、入选像素、最终连续谱及归一化光谱",
    "plot_modes": "经典模式和增强模式的连续谱、相对差异、归一化光谱及归一化流量差",
    "plot_quantile": "分位数为 0.95 和 0.90 时的连续谱、相对差异、归一化光谱及归一化流量差",
    "plot_spike": "观测光谱、剔除的尖峰及滤波后的工作光谱",
}


def translate_controls(app, pagename, template, context, doctree):
    # Fill gaps in the theme's Simplified Chinese catalog.
    labels = {
        "System Settings": "跟随系统",
        "Color mode": "配色模式",
        "Breadcrumb": "当前位置",
    }
    gettext = app.builder.templates.environment.globals["gettext"]
    context["gettext"] = lambda message: labels.get(message) or gettext(message)
    if "body" in context:
        for original, translated in {
            "Link to this heading": "此标题的链接",
            "Link to this definition": "此定义的链接",
            "Keyword-only parameters separator (PEP 3102)": "仅限关键字参数的分隔符（PEP 3102）",
        }.items():
            context["body"] = context["body"].replace(
                f'title="{original}"', f'title="{translated}"'
            )


def translate_gallery(app, docname, source):
    if docname.endswith("sg_execution_times"):
        text = source[0].replace("Computation times", "示例运行时间")
        text = re.sub(
            r" total execution time for (\d+) files .*:", r" （共 \1 个示例）", text
        )
        source[0] = (
            text.replace("* - Example", "* - 示例")
            .replace("- Time", "- 耗时")
            .replace("- Mem (MB)", "- 内存（MB）")
        )
    elif docname.startswith("examples/plot_"):
        description = FIGURE_DESCRIPTIONS[Path(docname).name]
        text = re.sub(r":alt: .*", f":alt: {description}", source[0])
        text = re.sub(
            r"\*\*Total running time of the script:\*\* \((\d+) minutes ([\d.]+) seconds\)",
            r"**运行时间：** \1 分 \2 秒",
            text,
        )
        source[0] = (
            text.replace("Go to the end", "跳至页末")
            .replace("to download the full example code.", "下载完整示例代码。")
            .replace("Download Jupyter notebook: ", "下载 Jupyter 笔记本：")
            .replace("Download Python source code: ", "下载 Python 源码：")
            .replace("Download zipped: ", "下载压缩包：")
        )


API = {
    "pyafs.datasets.load_example": "生成包含 800 个像素和 12 条吸收线的模拟光谱。固定随机种子，连续谱信噪比为 100。返回对象的字段为 `wvl`、`flux`、`flux_err`、`lab_flux` 和 `continuum`：波长（单位为 Å）、观测流量、流量不确定度、实验室光源流量和已知连续谱。",
    "pyafs.alsfs": """用同一级次的实验室光源光谱拟合连续谱，返回 ``AFSResult``。

:param wvl: 波长（Å），须严格递增。
:param flux: 观测流量。
:param lab_flux: 同一波长网格上平滑的实验室光源流量，每个值都须为有限正数。
:param flux_err: 观测流量的不确定度。增强模式用它将残差标准化。
:param lab_wvl: 可选。传入参考波长后，程序检查两个网格是否完全一致，不做重采样。
:param mode: ``"classic"`` 沿用原版算法；``"enhanced"`` 启用尖峰剔除、按噪声选点和稳健回归。
:param alpha_radius: 缩放后的半径，默认为波长跨度的 1/6。
:param quantile: 窗口分位数，取值为 0.5 到 1，默认 0.95。
:param selection_method: 增强模式默认用概率选点，仅在首次拟合时使用全局阈值。设为 ``"noise_aware"`` 可在整个拟合中沿用该阈值。
:param span: 初始局部回归的邻域比例，默认 0.25。
:param mask: 设为 ``True`` 的观测像素不参与拟合，输出仍保留该位置。
:param outlier_method: 增强模式默认剔除窄尖峰，设为 ``None`` 可关闭。
:param denoise_method: 设为 ``"savgol"`` 可对工作光谱滤波，默认关闭。
:param initial_smoothing: 平滑上包络线，默认使用局部回归。
:param include_vertices: 设为 ``True`` 时强制保留上边界顶点。
:param config: 可复用的配置对象，不能与单独的算法参数同时使用。
:param resolving_power: 仪器分辨本领，增强模式据此限制尖峰宽度。
:param plot: 传入 ``True`` 显示过程图，传入目录路径则保存为 ``alsfs_process.png``。
:raises ValueError: 输入无效、无法确定拟合系数或连续谱出现非正值。""",
    "pyafs.afs": """拟合单个级次，返回与输入波长一一对应的 ``AFSResult``。

:param wvl: 波长（Å），须为有限值且严格递增。
:param flux: 观测流量。拟合时跳过非有限值。
:param flux_err: 测量不确定度，须为正值，单位与流量相同。增强模式还用它计算最终拟合的权重。
:param mode: 经典模式沿用 R 版算法。增强模式调整右边界、尖峰检测、选点和平滑方法。
:param alpha_radius: 缩放后的正半径，默认为波长跨度的 1/6。
:param quantile: 窗口内的选点分位数，取值为 0 到 1，默认 0.95。
:param span: 局部回归的样本比例，默认 0.25。
:param mask: 设为 ``True`` 的像素不参与拟合，但保留在输出中。
:param outlier_method: 设为 ``"hampel"`` 可剔除正向窄尖峰。默认仅增强模式启用。
:param denoise_method: 设为 ``"savgol"`` 可平滑工作光谱。两种模式默认均关闭。
:param selection_method: 经典模式默认按分位数选点（``"quantile"``）。增强模式默认迭代更新连续谱概率（``"probabilistic"``）。设为 ``"noise_aware"`` 可保留按噪声调整阈值后的首次拟合结果。
:param initial_smoothing: 平滑上包络线，默认使用局部回归。
:param final_smoothing: 用入选像素拟合连续谱。经典模式默认用局部回归，增强模式默认用 Whittaker 平滑。
:param resolving_power: 仪器分辨本领，用于限制尖峰宽度。
:param include_vertices: 是否将所有上包络线顶点加入最终拟合，默认关闭。
:param config: 可复用的配置对象，不能与单独的算法参数同时使用。
:param plot: 传入 ``True`` 显示过程图，传入目录路径则保存为 ``afs_process.png``。
:raises ValueError: 输入无效或可用于拟合的样本不足。""",
    "pyafs.AFSConfig": "用 ``outlier`` 和 ``denoise`` 设置滤波器。滤波和平滑均可传入方法名或配置对象。",
    "pyafs.AFSConfig.resolve": "返回适用于当前级次的配置副本，列出各阶段的具体设置。",
    "pyafs.config.LoessConfig": "设置局部样本比例和多项式次数（1 或 2）。",
    "pyafs.config.SplineConfig": "设置非负平滑因子和样条次数（1 至 5）。",
    "pyafs.config.WhittakerConfig": "用正系数惩罚像素序列的一阶或二阶差分。",
    "pyafs.config.HampelConfig": "设置窗口长度和正向尖峰的检测阈值。",
    "pyafs.config.SavgolConfig": "设置平滑窗口长度和多项式次数。",
    "pyafs.AFSResult": "在原始波长网格上查看拟合结果。主要字段包括 `wvl`、`flux`、`flux_err`、`blaze`、`norm_flux` 和 `norm_flux_err`。绘图时无需重新拟合。",
    "pyafs.AFSResult.blaze": "最终连续谱，单位与输入流量相同，也可通过 ``continuum`` 读取。",
    "pyafs.AFSResult.norm_flux": "归一化流量，即观测流量除以拟合连续谱。",
    "pyafs.AFSResult.norm_flux_err": "归一化流量的不确定度。未提供测量不确定度时为 ``None``。",
    "pyafs.AFSResult.config": "本次拟合实际使用的参数。",
    "pyafs.AFSResult.diagnostics": "各阶段的中间结果。",
    "pyafs.AFSResult.to_dataframe": "每个像素导出一行。各窗口的阈值请从 ``diagnostics`` 读取。",
    "pyafs.AFSResult.compare": "以当前结果为基准比较两次拟合。波长网格必须相同。",
    "pyafs.AFSResult.plot": "绘制连续谱、归一化流量和候选像素的残差。",
    "pyafs.AFSResult.plot_process": "用 ``stages`` 选择要绘制的拟合阶段，阶段名称见使用指南。",
    "pyafs.AFSResult.plot_comparison": "比较初始和最终结果，或传入另一组拟合结果进行比较。",
    "pyafs.AFSResult.plot_outliers": "对照工作光谱、原始流量和剔除的尖峰。",
    "pyafs.AFSResult.plot_alpha_shape": "绘制上包络线。设置 ``show_lower_boundary=True`` 可同时显示下边界。",
    "pyafs.AFSResult.plot_selection": "绘制入选像素。设置 ``show_windows=True`` 可标出窗口边界。",
    "pyafs.AFSResult.plot_continuum": "绘制观测流量、入选像素以及初始和最终连续谱。",
    "pyafs.AFSResult.plot_normalized": "绘制归一化流量。设置 ``show_uncertainty=True`` 可显示由输入不确定度传播得到的范围。",
    "pyafs.AFSDiagnostics": """相邻两个 ``vertex_indices`` 索引定义一个窗口，并对应 ``quantile_thresholds`` 中的一个阈值。索引从零开始。``lower_edges`` 记录下边界各线段的端点索引。ALSFS 还记录全局阈值 ``global_threshold`` 和拟合系数 ``lab_coefficients``。

采用概率选点时，``seed_mask`` 记录首次入选的像素，``continuum_probability`` 记录最后一次更新使用的概率。用 ``refinement_iterations`` 和 ``refinement_converged`` 查看迭代次数和收敛状态。""",
    "pyafs.AFSDiagnostics.snr": "初始连续谱除以估计噪声所得的信噪比。",
    "pyafs.AFSComparison": "用另一组结果减去基准结果。连续谱差异以百分比表示。",
    "pyafs.AFSComparison.plot": "在同一波长网格上绘制两次拟合及其差异。",
    "pyafs.plotting.plot_comparison": "传入至少两组波长网格相同的结果。默认以第一个标签为基准，绘制连续谱、相对差异、归一化流量及归一化流量差。",
    "pyafs.legacy.afs": """按 0.2 版接口归一化光谱，默认沿用旧版参数。
兼容入口内部调用 pyAFS 核心模块。
默认半径为波长跨度的 1/10，默认启用异常值剔除。

用 ``primitive_smooth_`` 和 ``final_smooth_`` 前缀分别设置两次平滑的参数。
局部回归使用 ``frac`` 和 ``degree``，样条使用 ``s`` 和 ``k``。
例如，``primitive_smooth_frac=0.1`` 将初始回归的邻域比例设为 0.1。

返回字典包含 ``norm_intensity``、``blaze`` 和中间结果表 ``debug``。
若输入了测量不确定度，还会返回 ``norm_intensity_err``。

此路径需要 ``legacy`` 可选依赖中的 ``alphashape`` 和 ``shapely``。
旧版的离群值剔除和局部回归都需要 ``loess``。
该包的许可仅允许非商业用途并禁止再分发代码，因此不会自动安装，请查阅许可后手动安装 ``loess``。
旧版路径可能因 ``alphashape`` 使用 ``numpy.matrix`` 而发出 NumPy 弃用警告。
1.0 不屏蔽这些已知警告，替换相关操作留待后续旧版维护版本。""",
}


def translate_api(app, what, name, obj, options, lines):
    lines[:] = API[name].splitlines() + [""]


def setup(app):
    app.connect("config-inited", configure, priority=5)
