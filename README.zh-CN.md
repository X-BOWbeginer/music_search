# music_search

[![Linux or WSL 2](https://img.shields.io/badge/OS-Linux_%7C_WSL_2-E8B529?logo=linux&logoColor=FCC624)](#首次使用) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=93C5FD)](https://github.com/X-BOWbeginer/music_search/blob/main/CMakeLists.txt) [![Docker Compose](https://img.shields.io/badge/Docker-Compose-1675C9?logo=docker&logoColor=60C4FF)](https://github.com/X-BOWbeginer/music_search/blob/main/compose.yaml) [![CUDA 12.8.1](https://img.shields.io/badge/CUDA-12.8.1-76B900?logo=nvidia&logoColor=9BE036)](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) [![ONNX Runtime 1.22.0](https://img.shields.io/badge/ONNX_Runtime-1.22.0-65549C?logo=onnx&logoColor=CCBDFF)](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/OnnxRuntime.cmake) [![DuckDB 1.4.4](https://img.shields.io/badge/DuckDB-1.4.4-FFDB00?logo=duckdb&logoColor=FFDB00)](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/Server.cmake) [![FFmpeg 8.1.4](https://img.shields.io/badge/FFmpeg-8.1.4-167D39?logo=ffmpeg&logoColor=82E7A6)](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/FFmpeg.cmake)

[English](https://github.com/X-BOWbeginer/music_search/blob/main/README.md) · **简体中文** · [README（PDF）](https://github.com/X-BOWbeginer/music_search/blob/main/README.zh-CN.pdf)

给出一段五秒的录音，系统会按相似度列出曲库中的候选录音，并标出每条录音里最匹配的播放区间。项目使用 C++17 编写，通过 Docker 在 Linux 或 WSL 2 上编译和运行。

[用户指南 · 启动网页](#用户指南)　[项目结构](#项目结构)　[开发者指南 · 进入开发容器](#开发者指南)

**项目报告** · [简体中文 PDF](https://github.com/X-BOWbeginer/music_search/blob/main/output/pdf/final_report.zh-CN.pdf) · [英文提交版 PDF](https://github.com/X-BOWbeginer/music_search/blob/main/output/pdf/final_report.pdf)

## 用户指南

### 首次使用

在 Linux 或 WSL 2 终端中操作。需要 x86-64 处理器、NVIDIA 显卡和兼容驱动，以及 Git、GNU Make 和[支持通过 Compose 使用 GPU 的 Docker](https://docs.docker.com/reference/compose-file/container-spec/#gpus)。首次构建需要联网。

- **Linux** 用户请用 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 配置 Docker 的 GPU 支持。
- **WSL 2** 用户请启用 [Docker Desktop 的 WSL 2 后端](https://docs.docker.com/desktop/features/gpu/)，为所用发行版开启 [WSL 集成](https://docs.docker.com/desktop/features/wsl/)，将项目放在 Linux 文件系统中。

拿到 `music_search.zip` 后，先解压并进入包含 `Makefile` 的目录，跳过克隆步骤。有仓库访问权限时，也可以直接克隆源码。

```bash
git clone https://github.com/X-BOWbeginer/music_search.git
cd music_search
```

在项目根目录运行以下命令。`make download` 会下载模型和示例曲库（约 657 MiB），并覆盖 `data/` 下的同名文件。

```bash
make image
make download  # 已有完整的 data/ 目录或选择手动下载时，跳过这行
make serve
```

**手动下载**时，请[从 Google Drive 下载 data.zip](https://drive.google.com/file/d/1qJmCPiw2APOy4RDhZPU4CEB5jUviM2v6/view?usp=sharing)，在运行 `make serve` 前将压缩包解压到**项目根目录**。解压后 `data/` 应与 `Makefile` 同级，里面有 `models/` 和 `covers80/` 两个目录。

服务启动后，保持终端开启，打开 [localhost:8080](http://localhost:8080)。在 **Library** 中任选一条录音，点击 **Use as query**，拖动波形上的五秒选区，再点击 **Search library**。点击任意结果即可试听匹配片段。

按 `Ctrl+C` 停服。**下次只需运行 `make serve`。** 如果 8080 端口被占用，运行 `make serve PORT=8081`，然后打开 [localhost:8081](http://localhost:8081)。

### 网页搜索

还可以点击 **Upload audio** 选择本地文件，或点击 **Record audio** 录音。录满五秒后即可点击 **Stop recording**。浏览器录音需要麦克风权限和 localhost 或 HTTPS。

搜索前可以拖动选区并试听。浏览器只提交选中的五秒音频。点击搜索结果后，可以从匹配位置开始播放，也可以拖动进度条试听整条录音。

### 曲库管理

打开 **Library** 可以按标题或艺人查找录音，排序、试听和管理歌曲。连接到同一服务的浏览器共享一份曲库。本地应用没有注册、登录或分用户保存的功能。

| 操作 | 对曲库的影响 |
|---|---|
| **Upload audio** | 仅用于临时查询，曲库内容不变。 |
| **Add music** | 保存整条录音并在后台建立索引。每批最多 32 个文件，合计不超过 80 MiB。 |
| **Edit / Delete** | 编辑标题或艺人，或删除录音、对应的索引和不再使用的音频副本。 |
| **Reset Library** | 用初始曲库恢复工作副本。此操作会丢弃网页中所有新增、删除和编辑记录。 |

**Add music** 支持 MP3、PCM WAV、FLAC、Ogg（Vorbis / Opus）和 WebM（Vorbis / Opus）。单条时长 5 秒至 15 分钟，采样率 8–96 kHz，最多 8 声道。导入时会跳过内容完全相同的文件，并逐条报告无效文件。关闭对话框后导入会继续，重启服务会中断导入。

首次启动会把数据库和 160 条 MP3 复制到 `local/library/`，约占 470 MiB。网页中的增删和编辑都保存在这里。初始化和重置需要全部源录音。

备份前先停服，再复制整个 `local/library/` 目录，包括隐藏文件。同一目录只能由一个服务进程管理。

### 首次启动常见错误

| 报错 | 检查方法 |
|---|---|
| `Missing Covers80 audio` | 先从同一压缩包补齐提示中缺失的 MP3，再初始化或重置。 |
| `A complete, closed seed database is required` | 检查 `data/covers80/music.duckdb`，关闭正在写入该文件的进程。 |
| `Model mismatch` | 使用与数据库来自同一压缩包的 ONNX 模型和 Dense 权重。 |

## 项目结构

[前端](https://github.com/X-BOWbeginer/music_search/blob/main/web/src/main.tsx)通过 [POST /api/search](https://github.com/X-BOWbeginer/music_search/blob/main/modules/server/server.cc) 提交五秒音频，[检索引擎](https://github.com/X-BOWbeginer/music_search/blob/main/modules/retrieval/search.cc)返回录音排名和匹配区间。

```text
music_search/
├── web/src/          # 录音、选段与试听
├── apps/             # 服务端和命令行入口
└── modules/
    ├── server/       # 处理 HTTP 请求
    ├── audio/        # 音频解码与 MERT 特征提取
    ├── cuda/         # 在 GPU 上用 DTW 对齐片段
    ├── retrieval/    # 录音排序与匹配片段定位
    ├── library/      # 导入、编辑和删除录音
    ├── database/     # 用 DuckDB 保存曲目信息和特征
    ├── training/     # 用 SHS 训练检索权重
    └── evaluation/   # 在 Covers80 上评测检索准确率
```

## 开发者指南

### 1. 在 Docker 中开发

1. **在宿主机上**，先检查[环境要求](#首次使用)。如果已经试用过网页，按 `Ctrl+C` 停服，复用已有镜像和数据。新克隆的项目请按[首次使用](#首次使用)中的说明构建镜像，并选择自动或手动下载数据包。
2. **在 VS Code 中**，安装 [Dev Containers 扩展](https://code.visualstudio.com/docs/devcontainers/create-dev-container)，打开 Linux 或 WSL 2 下的项目目录。按 `Ctrl+Shift+P`，选择 **Dev Containers: Reopen in Container**。
3. **进入开发容器后**，等待自动执行的 `make build` 完成。在 VS Code 集成终端的 `/workspace` 下运行 `make test`。要调试网页，运行 `make serve`，通过转发的 8080 端口访问应用。

[开发容器配置](https://github.com/X-BOWbeginer/music_search/blob/main/.devcontainer/devcontainer.json) 使用 [Compose](https://github.com/X-BOWbeginer/music_search/blob/main/compose.yaml) 的 `dev` 服务，自动转发 8080 端口，并让 C++ IntelliSense 读取 `/workspace/build/docker/compile_commands.json`。项目根目录挂载到 `/workspace`，编辑器和 CMake 使用相同的路径。源码、编译产物、`data/` 和 `local/` 都保留在宿主机的项目目录中。

[开发镜像](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) 包含 Ubuntu 24.04、CUDA 12.8.1、cuDNN 9.7.1、GCC、CMake、Ninja、GDB、clang-format 和 Node.js。首次构建时，Docker、CMake 和 npm 会自动安装[第三方依赖](#第三方依赖)。

#### 容器内的常用命令

在开发容器的 `/workspace` 中运行以下命令。直接运行 `make` 即可编译，`make help` 列出[各环境可用的命令](https://github.com/X-BOWbeginer/music_search/blob/main/Makefile)。

| 命令 | 用途 |
|---|---|
| `make build` | 用 [CMake 开发预设](https://github.com/X-BOWbeginer/music_search/blob/main/CMakePresets.json) 增量编译 C++ 和 CUDA 代码，输出到 `build/docker/`。 |
| `make clean` | 清理编译产物，保留已下载的依赖和数据。 |
| `make test` | 编译并运行 CTest。 |
| `make serve` | 构建前后端并启动服务，默认端口为 8080。 |
| `make benchmark` | 运行 [Covers80 评测](#4-运行-covers80-基准测试)，将逐条排名写入 `build/rankings.csv`。 |
| `make prepare` | 按需编译 SHS 导入工具并提取[训练特征](#5-重新训练-dense-度量)。 |

在容器里运行 `nvidia-smi` 可以检查可用显卡。测试套件会使用 GPU，依赖模型或曲库的测试需要安装数据包。编译后可以用 `ctest --preset dev -R help` 单独检查命令行帮助。

#### 宿主机上的命令

在 Linux 或 WSL 2 终端的项目根目录运行以下命令。直接运行 `make` 或 `make help` 会显示命令列表。

| 命令 | 用途 |
|---|---|
| `make image` | 构建开发镜像。 |
| `make download` | 下载并解压模型和示例曲库，覆盖同名文件。也可[手动下载](#首次使用)。 |
| `make serve` | 启动容器并在本机提供网页服务，可用 `PORT=8081` 修改宿主机端口。 |
| `make e2e` | 用 Playwright 对已启动的应用运行[浏览器测试](https://github.com/X-BOWbeginer/music_search/tree/main/web/tests)。 |
| `make package` | 将模型、索引和 160 条 MP3 打包为 `build/data.zip`。 |
| `make release` | 构建[部署镜像](#3-构建部署镜像)。 |

运行端到端测试时，在宿主机的一个终端运行 `make serve`，另一个终端运行 `make e2e`。两条命令的 `PORT` 需保持一致。测试会在独立容器里发起真实搜索，曲库中需要有可播放的录音。

#### 数据目录

`make download` 将 [Google Drive 上的数据包](https://drive.google.com/file/d/1qJmCPiw2APOy4RDhZPU4CEB5jUviM2v6/view?usp=sharing) 保存为 `build/data.zip`，再解压到项目根目录，生成下方的 `data/` 目录。压缩包中包含两个模型文件、建好索引的 DuckDB 数据库，以及 [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/) 中 80 首作品的 160 条 MP3 录音。

```text
data/
├── models/
│   ├── mert-l9-pool5.onnx
│   └── pool5_int4.npz
└── covers80/
    ├── music.duckdb
    └── audio/<song>/<recording>.mp3
```

| 路径 | 用途 |
|---|---|
| `data/models/` | 命令行与网页共用的编码器和 Dense 检索权重 |
| `data/covers80/` | 初始化与重置时只读的数据库和 MP3 |
| `local/library/` | 工作数据库、音频副本和隐藏的锁文件 |
| `local/research/`、`local/logs/` | 本地实验、训练数据和保存的日志 |

发布时用 `make package` 生成 `build/data.zip`。命令只打包清单指定的 163 个文件，排除个人曲库、SHS 训练数据、特征缓存和日志。

### 2. 检索与接口

#### 命令行检索

开发容器已将 `build/docker/` 加入 `PATH`。在 `/workspace` 下可直接调用命令行工具。修改 C++ 或 CUDA 代码后，先运行 `make build`。下面用数据包中的一条 MP3 查询初始 Covers80 数据库。

```bash
music_search search data/covers80/audio/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3 --start 2.38 --top 10
```

如果要用自己的录音查询，将至少五秒的音频保存为 `local/query.wav`，运行 `music_search search local/query.wav --top 10`。要搜索包含新增和编辑记录的曲库，请使用网页。

每条结果包含排名、录音 ID、相似度分数、建议播放的起止时间（秒）和录音名称。程序从 `--start` 指定的位置读取五秒音频。可以在一条命令里传入多个查询文件，共用同一份模型和索引。如果索引中包含查询所用的原始录音，搜索结果也可能返回它。

用 `music_search search --help` 查看选项。路径中有空格时，请用引号括起来，例如 `music_search search "local/my query.wav" --top 5`。

#### 本地 HTTP API

在开发容器中运行 `make serve`，通过 VS Code 转发的端口在宿主机上用 `curl --fail http://127.0.0.1:8080/api/health` 检查服务状态。设置 `SPDLOG_LEVEL=debug` 可以查看编码与匹配耗时。完整接口见[英文版 HTTP API](https://github.com/X-BOWbeginer/music_search/blob/main/README.md#local-http-api)。

#### GPU 兼容性

不同型号的受支持 GPU 可以共用同一份 `mert-l9-pool5.onnx`。文件使用标准 ONNX 格式（opset 17）保存模型的计算图和权重。[ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) 会根据可用硬件选择各个算子的实现。

当前搜索程序需要 NVIDIA GPU。[音频编码器](https://github.com/X-BOWbeginer/music_search/blob/main/modules/audio/encoder.cc) 使用 [CUDA 执行提供程序](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)，[DTW 检索](https://github.com/X-BOWbeginer/music_search/tree/main/modules/cuda)也使用 CUDA 内核。更换 GPU 架构时，保留原来的模型文件即可。部署时选用覆盖目标 GPU 架构的镜像，开发时可在新机器上运行 `make clean && make build` 重新编译。

#### 编码器格式

ONNX 编码器包含 [Li 等人发布的 MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M) 的前九层 Transformer，沿用 [CC BY-NC 4.0 许可协议](https://creativecommons.org/licenses/by-nc/4.0/)。模型每五个连续特征向量取一次平均。输入 `audio` 的采样率为 24 kHz，形状为 `[1, 120080]`，输出 `frames` 的形状为 `[1, 75, 1024]`。加载曲库时，程序会检查编码器和检索权重是否与索引匹配。

### 3. 构建部署镜像

需要发布时，在**宿主机**上执行下面的命令。[部署镜像](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile)包含 `music_search_server`、`music_search`、运行库、Covers80 清单和网页。将 `data/` 只读挂载，给 `local/library/` 保留写权限。先停掉使用同一工作目录的其他服务。

```bash
make release
mkdir -p local/library
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/local/library:/app/local/library" \
  --entrypoint music_search_server music_search:local --host 0.0.0.0
```

构建部署镜像时，即使构建机没有 GPU，也可以为多种 GPU 架构编译。如果只需支持一种[计算能力（Compute Capability）](https://developer.nvidia.com/cuda/gpus)，可以显式指定目标。例如，针对计算能力 8.9 的显卡，运行 `make release CUDA_ARCHITECTURES=89`。

### 4. 运行 Covers80 基准测试

在**开发容器**中运行基准测试。数据包已经包含完整索引与 MP3。[录音清单](https://github.com/X-BOWbeginer/music_search/blob/main/assets/covers80.csv)指定 160 条录音，[查询清单](https://github.com/X-BOWbeginer/music_search/blob/main/assets/queries.csv)指定五秒片段的位置。安装后只需执行一条命令。

```bash
make benchmark
```

`make benchmark` 会显示汇总指标并覆盖 `build/rankings.csv`。若要重新建库，先用 `music_search_encode` 将曲库录音的窗口特征写入 `local/research/covers80/features/`，再用 `music_search build` 生成 `local/research/covers80/music.duckdb`。用 `music_search benchmark --database local/research/covers80/music.duckdb` 评测新库。

每条查询搜索 80 条候选录音。在 1,600 条查询中，正确版本有 **927 次**排在首位，**1,197 次**进入前十。详见[项目报告第 5.2 节](https://github.com/X-BOWbeginer/music_search/blob/main/output/pdf/final_report.zh-CN.pdf)。

### 5. 重新训练 Dense 度量

需要重新训练检索权重时，在**开发容器**中完成以下步骤。安装数据包后，将 [SHS100K-A2A 的 corpus 目录](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/main/corpus)下的 52 个 `test-*-of-00052.parquet` 文件直接放在 `local/research/shs/corpus/` 中，合计约 24.7 GB。只需下载 `corpus`。训练使用[清单](https://github.com/X-BOWbeginer/music_search/blob/main/assets/shs_split.csv)中的 2,400 条录音，其中可能包含与 Covers80 同名的作品。MERT 保持冻结，线性变换从单位矩阵开始训练。

```bash
make prepare
music_search_pack --discard-intermediate
music_search_train local/research/shs/refit.npz 7 42
```

以下命令在独立的实验数据库上评测新权重。

```bash
music_search_encode
music_search build --checkpoint local/research/shs/refit.npz --database local/research/covers80/refit.duckdb
music_search benchmark --database local/research/covers80/refit.duckdb --output build/refit.csv
```

- `make prepare` 编译导入工具，从 Parquet 文件中读取并解码 M4A，将临时 FP16 特征保存到 `local/research/shs/pool5/`。
- `music_search_pack` 重新估计各维均值和标准差，将训练输入压缩到 `local/research/shs/int4/`。可选参数 `--discard-intermediate` 会逐个验证 INT4 文件，再移除对应的临时 FP16 特征，保留源音频。
- `music_search_train` 从单位矩阵开始训练，保留已有权重文件。网页继续使用 `data/models/pool5_int4.npz`。

### 第三方依赖

#### C++ 与 CUDA

[Dockerfile](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) 提供 GPU 运行环境和 Ubuntu 24.04 系统库。下表中未标版本的系统库使用镜像构建时安装的版本。[CMake](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/Dependencies.cmake) 按 Git 版本标签获取源码，[DuckDB](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/Server.cmake) 和 [ONNX Runtime GPU](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/OnnxRuntime.cmake) 默认使用 Linux 预编译库。

| 库与版本 | 项目中的用途 |
|---|---|
| ONNX Runtime GPU 1.22.0 | 通过 CUDA 后端运行 MERT 编码器。 |
| CUDA Runtime、cuBLAS（CUDA 12.8.1） | 管理显存，执行训练和帧间相似度计算所需的矩阵乘法。[子序列 DTW](https://github.com/X-BOWbeginer/music_search/blob/main/modules/cuda/alignment.cu) 由项目自行编写的 CUDA 内核实现。 |
| cuDNN 9.7.1.26 | 为 ONNX Runtime 的 GPU 推理提供神经网络算子。 |
| [FFmpeg n8.1.4](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/FFmpeg.cmake) | 解码音频、读取元数据，为搜索、曲库导入和训练重采样。 |
| DuckDB 1.4.4 | 存储录音元数据和帧向量，离线导入时还用于读取 Parquet 文件。 |
| libarchive | 读写 NPZ 权重和特征文件的 ZIP 容器。 |
| zlib (`zlib1g`) | 为部署镜像中的运行库提供压缩支持。 |
| rapidcsv 8.84 | 读取 Covers80 曲目清单、查询起点和 SHS 训练清单。 |
| CLI11 2.5.0、spdlog 1.17.0 | 分别负责命令行参数解析和运行日志。 |
| cpp-httplib 0.28.0、nlohmann/json 3.12.0 | 分别负责静态网页与 HTTP 接口，以及 JSON 解析和序列化。 |
| GoogleTest 1.17.0 | 启用 `BUILD_TESTING` 时用于 C++ 和 CUDA 单元测试。 |

#### 网页与浏览器测试

前端使用 Node.js 22 构建。下表列出 [package.json](https://github.com/X-BOWbeginer/music_search/blob/main/web/package.json) 中的全部直接依赖。包括间接依赖在内的完整版本清单见 [package-lock.json](https://github.com/X-BOWbeginer/music_search/blob/main/web/package-lock.json)。

| 库与版本 | 项目中的用途 |
|---|---|
| `react` 18.3.1、`react-dom` 18.3.1 | 渲染搜索界面和曲库管理组件。 |
| `wavesurfer.js` 7.11.1、`@wavesurfer/react` 1.0.12 | 显示波形，通过 Record 和 Regions 插件录音并选取五秒片段。 |
| `audiobuffer-to-wav` 1.0.0 | 将选中的音频编码为 WAV，供试听和检索使用。 |
| `lucide-react` 0.468.0 | 提供界面图标。 |
| `@fontsource-variable/dm-sans` 5.3.1、`@fontsource-variable/space-grotesk` 5.3.1 | 随网页打包两款本地字体。 |
| `typescript` 5.9.3、`vite` 7.3.5 | 检查前端类型并构建静态网页资源。 |
| `@types/react` 18.3.27、`@types/react-dom` 18.3.7、`@types/audiobuffer-to-wav` 1.0.4 | 开发时提供 TypeScript 类型声明。 |
| `@playwright/test` 1.56.1 | 通过 `make e2e` 运行浏览器端到端测试。 |
