# 项目信息

## 引用

使用 AFS 方法时，请引用 [Xu et. al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47)，
*Modeling the Echelle Spectra Continuum with Alpha Shapes and Local Regression Fitting*，
The Astronomical Journal, 157, 243。
请在分析记录中注明 pyAFS 的代码版本，并保存 `result.config` 中的参数。

## 相对 0.2 版的变化

`pyafs.afs` 默认使用经典模式，返回 `AFSResult` 对象。
实验性的增强模式可剔除尖峰、按噪声调整选点阈值，并用 Whittaker 方法平滑连续谱。
如需保留 0.2 版的计算方式，请参阅[版本迁移](migration.md)。

## 测试

安装本地代码和 pytest 后，在仓库根目录运行 `python -m pytest`。
若需与 R 版逐像素比较，请先安装 R 和 `alphahull`，再下载[指定版本的 AFS.R](https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R)。
以下命令假定文件保存在 `/tmp/AFS.R`：

```sh
Rscript tests/reference.R /tmp/AFS.R /tmp/afs-reference.csv
AFS_REFERENCE=/tmp/afs-reference.csv python -m pytest
```

## 参与开发

请在 [pyAFS 问题跟踪页](https://github.com/fengshun124/pyAFS/issues)提交问题，并附上可复现问题的小段光谱、拟合参数和预期结果。
修改数值算法时，请增加能复现偏差的测试。修改指南时，请同步更新中英文版本并检查示例。

## 构建与发布

在仓库根目录使用 Python 3.12 构建文档：

```sh
python -m pip install . -r docs/requirements.txt
sh docs/build.sh
python docs/check_site.py docs/_build/html
python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

中文首页为 `http://127.0.0.1:8000/zh-cn/`，英文首页为 `http://127.0.0.1:8000/`。

1. 将文档和 `.readthedocs.yaml` 推送到准备发布的分支。
2. 在 [Read the Docs](https://docs.readthedocs.com/platform/stable/intro/add-project.html) 中关联 GitHub，添加 `fengshun124/pyAFS`。
3. 选择包含构建配置的版本。
4. 检查构建日志，分别打开已发布的中英文页面。

每个版本都包含两种语言。切换语言后仍停留在对应页面。启用旧标签前，请先确认该版本包含可用的文档构建配置。
