# 运行环境记录

本文件记录实验所依赖的软件环境与已知限制。修改环境后必须同步更新本文件，
以保证实验可复现（规范 §8「保留完整的实验溯源信息」）。

## 硬件与系统

| 项 | 值 |
|---|---|
| 平台 | Windows（主机名 YLBOX） |
| CPU 逻辑核 | 8 |
| 内存 | 15.7 GB |
| GPU | 无（`nvidia-smi` 不存在） |

## Python

| 项 | 值 |
|---|---|
| 解释器 | `C:\Python313\python.exe`（Python 3.13.3） |
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| PyYAML | 6.0.3（仅 `C:\Python313` 有；DSH 自带运行时 Python 3.12 没有） |
| pytest | **未安装**，测试使用标准库 `unittest` |
| matplotlib | **未预装**，见下节 |
| torch / tensorflow / scipy / sklearn / statsmodels | **均未安装** |

深度学习相关实验在当前环境下不可行，除非另行安装。安装前需评估供应链风险。
统计实现因此不依赖 scipy（方案见 `docs/phase0/04-metrics-statistics.md` §4）。

## 已知限制：HTTPS 出网被拦截

实测结果：对 `pypi.org`、`mirrors.aliyun.com` 等目标的 HTTPS 请求均以
`SSL: UNEXPECTED_EOF_WHILE_READING` / `curl exit 35` 失败；同一主机的 **HTTP 请求成功**。
WinINET 配置了代理 `127.0.0.1:1099`，但通过该代理的 HTTPS 隧道会握手超时。

后果：

- `pip install` 默认走 HTTPS，**会失败**。
- 依赖只能走 HTTP 镜像，例如 `--index-url http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com`。
- 明文 HTTP 无法保证传输完整性，**必须校验 sha256**。

### matplotlib 的安装方式与校验记录

pip 在受限沙箱中解包到 `%TEMP%` 再搬运会被 `WinError 5` 拒绝，因此采用：
HTTP 镜像下载 wheel → 校验 sha256 → 直接解包到独立目录。

安装位置：`default-workspace/.pylibs`（不在本仓库内，需在 `sys.path` 中显式加入）。

已校验的 wheel（sha256 与镜像索引声明一致，9/9 通过）：

| wheel | sha256 |
|---|---|
| matplotlib-3.11.2-cp313-cp313-win_amd64 | `bc067c462a86f0e57bf52fc6e058d90171a5420007dac00c46e90153050c69a7` |
| contourpy-1.4.0-cp313-cp313-win_amd64 | `6507a016976a75a15aee47809a34605de6244ccc056e6164bf9fb14b27eecad4` |
| cycler-0.12.1-py3-none-any | `85cef7cff222d8644161529808465972e51340599459b8ac3ccbac5a854e0d30` |
| fonttools-4.67.0-cp313-cp313-win_amd64 | `7343cd0ef70edf8be7f4913cb9b55b992fb4e04055b47dcfecddcc2eb045a9d2` |
| kiwisolver-1.5.1-cp313-cp313-win_amd64 | `dc23390afe9f4ef9ac3bcc72a03a56eebbde03f4c571a32cb38f859cff9a6524` |
| packaging-26.3-py3-none-any | `d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c` |
| pillow-13.0.0-cp313-cp313-win_amd64 | `9dda0788a9932776a75d8bcc020076edc308ce2508b51f6739a45e3158b3fc42` |
| pyparsing-3.3.3-py3-none-any | `ece8c00a69cf01b45d0b1dedabb469c90d8caf996d4fda40f147627a122849a4` |
| python_dateutil-2.9.0.post0-py2.py3-none-any | `a8b2bc7bffae282281c8140a97d3aa9c14da0b136dfe83f850eea9a5f7470427` |

注意该校验的上限：它只证明「文件与镜像索引声明一致」，无法抵御同时篡改索引页与文件的
主动攻击（HTTP 明文下可能）。要防这一层需要 HTTPS 或带外可信哈希。

## 出图注意事项

- **必须设置 `MPLCONFIGDIR`** 到可写目录，否则 matplotlib 会尝试写
  `%LOCALAPPDATA%\matplotlib` 并被沙箱拒绝（表现为字体缓存写入失败、告警刷屏）。
- 默认字体 DejaVu Sans 无中文字形，中文标签会显示为方框并产生大量
  `Glyph missing` 告警。需注册 `C:\Windows\Fonts\msyh.ttc` 并设置
  `font.sans-serif`，同时 `axes.unicode_minus = False`。
- 控制台代码页为 GBK，中文输出会花屏；文件本身是 UTF-8。设
  `PYTHONIOENCODING=utf-8` 可正常显示。

## 其他

- `python -m venv` 在本机沙箱下失败（`ensurepip` 退出码 1），改用 `pip --target` 或直接解包。
- `Get-CimInstance Win32_Processor` 等 WMI 查询被拒（访问被拒绝），硬件信息需用其他途径获取。
