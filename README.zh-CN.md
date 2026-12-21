# music_search

[English](README.md) · **简体中文**

给出一段五秒的录音，系统会按相似度列出曲库中的候选录音，并标出每条录音里最匹配的播放区间。项目使用 C++17 编写，通过 Docker 在 Linux 或 WSL 2 上编译和运行。

**简体中文报告** · [旧版 PDF](output/pdf/final_report.zh-CN.pdf) · [Markdown](FINAL_REPORT.zh-CN.md)

**英文提交版** · [旧版 PDF](output/pdf/final_report.pdf) · [Markdown](FINAL_REPORT.md)

报告介绍方法设计、实验结果和局限性。本指南介绍如何搭建环境和使用程序。第一次试用请从下方的[首次使用](#首次使用)开始。

## 首次使用

请在 Linux 或 WSL 2 终端里运行。需要 Git、GNU Make、Docker Compose 和 NVIDIA 显卡，详见 [Docker 环境](#1-在-docker-中开发)。已有源码时，在项目根目录执行最后两条命令即可。

```bash
git clone https://github.com/X-BOWbeginer/music_search.git
cd music_search
make image
make run CMD=nvidia-smi
```

确认命令列出了显卡后，运行下面两条命令。`make download` 会从 [Google Drive 下载 data.zip](https://drive.google.com/file/d/1qJmCPiw2APOy4RDhZPU4CEB5jUviM2v6/view?usp=sharing)（约 657 MiB）并自动解压。压缩包中包含两个模型文件、建好索引的 DuckDB 数据库，以及 [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/) 中 80 首作品的 160 条 MP3 录音。

```bash
make download
make serve
```

打开 [localhost:8080](http://localhost:8080)，在 **Library** 中任选一条录音，点击 **Use as query**，截取五秒后点击 **Search library**。按 Ctrl+C 停服。下次只需运行 `make serve`。

### 数据目录

每次运行 `make download` 都会重新下载并覆盖 `build/data.zip`，解压时覆盖 `data/` 下的同名文件。

```text
data/
├── models/
│   ├── mert-l9-pool5.onnx
│   └── pool5_int4.npz
└── covers80/
    ├── music.duckdb
    └── audio/<song>/<recording>.mp3
```

每个新安装的曲库都从这 160 条录音开始。首次启动会把数据库和 MP3 复制到 `local/library/`。此后网页中的增删和编辑都保存在这里。**Reset Library 会丢弃这些修改，将曲库恢复为最初的 160 条录音。**

发布时用 `make package` 生成 `build/data.zip`。命令只打包清单指定的 163 个文件，排除个人曲库、SHS 训练数据、特征缓存和日志。

## 1. 在 Docker 中开发

请在 Linux 或 WSL 2 终端中进入项目根目录，再执行下文的命令。宿主机需要 x86-64 CPU、NVIDIA GPU 及兼容的显卡驱动，并安装 GNU Make 和[支持通过 Compose 使用 GPU 的 Docker](https://docs.docker.com/reference/compose-file/container-spec/#gpus)。

- Windows 用户请启用 [Docker Desktop 的 WSL 2 后端](https://docs.docker.com/desktop/features/gpu/)，并为所用的 Linux 发行版开启 [WSL 集成](https://docs.docker.com/desktop/features/wsl/)。建议将项目放在 WSL 的 Linux 文件系统中。
- Linux 用户请使用 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 配置 Docker 的 GPU 支持。

[开发镜像](Dockerfile)包含 Ubuntu 24.04、CUDA 12.8.1、cuDNN 9.7.1、GCC、CMake、Ninja、GDB 和 clang-format。编译和测试都在容器内进行。

完成[首次使用](#首次使用)中的环境配置后，可以通过 `make test` 编译项目并运行测试。

首次构建需要联网。Docker、CMake 和 npm 会自动安装[第三方依赖](#第三方依赖)。测试套件使用 GPU，依赖编码器或示例曲库的测试会在相应文件就绪时运行。

### 常用命令

| 命令 | 用途 |
|---|---|
| `make` 或 `make build` | 配置项目，增量编译 C++ 和 CUDA 代码。 |
| `make test` | 编译并运行 CTest。用 `make test ARGS='-R help'` 可以只运行命令行工具的帮助测试。 |
| `make clean` | 清理编译产物，保留已下载的依赖和数据。 |
| `make shell` | 进入 GPU 容器的 Bash 终端，输入 `exit` 退出。 |
| `make run CMD='music_search --help'` | 在开发环境中执行指定命令。 |
| `make image` | 在宿主机上构建开发镜像。工具链更新后可重新执行。 |
| `make web` | 单独构建前端，不使用 GPU。 |
| `make download` | 从 Google Drive 重新下载并覆盖安装数据包。 |
| `make package` | 将两个模型、Covers80 索引与 160 条 MP3 打包到 `build/data.zip`。 |
| `make serve` | 打开持久化曲库并启动网页服务。 |
| `make e2e` | 针对已运行的网页服务执行浏览器测试。 |
| `make release` | 在宿主机上构建部署镜像。 |

从宿主机执行开发命令时，[Makefile](Makefile) 会使用当前 Linux 用户和用户组的 ID 启动[临时 Compose 容器](https://docs.docker.com/reference/cli/docker/compose/run/)。[Compose](compose.yaml) 将项目根目录挂载到容器内的 `/workspace`。退出容器后，源码修改、编译产物和 `data/`、`local/` 下的文件都会保留在宿主机上。传入文件路径时，请使用相对于项目根目录的路径。

[CMake 开发预设](CMakePresets.json) 会针对容器可见的 GPU 编译，保留调试符号，并将编译产物写入独立目录 `build/docker/`。更换 GPU 架构后，运行 `make build BUILD_ARGS=--clean-first` 重新编译 CUDA 内核。

`index`、`search`、`benchmark`、`encode` 和 `train` 都会先编译所需工具。用 `ARGS` 传递参数。路径中有空格时可写成 `make search ARGS='"local/my query.wav" --top 5'`。

### 首次启动常见错误

| 报错 | 检查方法 |
|---|---|
| `Missing Covers80 audio` | 先从同一压缩包补齐提示中缺失的 MP3，再初始化或重置。 |
| `A complete, closed seed database is required` | 检查 `data/covers80/music.duckdb`，关闭正在写入该文件的进程。 |
| `Model mismatch` | 使用与数据库来自同一压缩包的 ONNX 模型和 Dense 权重。 |

### VS Code

在 VS Code 中打开 Linux 文件系统里的项目目录，从命令面板选择 **Dev Containers: Reopen in Container**。[开发容器配置](.devcontainer/devcontainer.json) 使用同一个 Compose 服务，创建容器时自动运行 `make build`，并根据 `build/docker/compile_commands.json` 配置 C++ IntelliSense。在 [Dev Container](https://code.visualstudio.com/docs/devcontainers/create-dev-container) 的终端里，Make 会直接在当前容器内执行开发命令。

## 2. 搜索自己的曲库

### 命令行检索

命令行默认检索初始 Covers80 数据库。可以直接使用数据包里的录音。

```bash
make search ARGS='data/covers80/audio/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3 --start 2.38 --top 10'
```

如果要用自己的录音查询，将至少五秒的音频保存为 `local/query.wav`，运行 `make search ARGS='local/query.wav --top 10'`。要搜索包含新增和编辑记录的曲库，请使用网页。

每条结果包含排名、录音 ID、相似度分数、建议播放的起止时间（秒）和录音名称。程序从 `--start` 指定的位置读取五秒音频。可以在一条命令里传入多个查询文件，共用同一份模型和索引。如果索引中包含查询所用的原始录音，搜索结果也可能返回它。

### 网页搜索

打开 [localhost:8080](http://localhost:8080)。点击 **Record audio** 录音，录满五秒后可随时点击 **Stop recording**。也可以选择 **Upload audio** 打开音频文件，或在曲库中点击 **Use as query**。三种方式都能拖动选区、试听并截取五秒。点击 **Search library** 后，浏览器只提交选中的五秒。点击搜索结果可从建议的匹配位置开始播放。

浏览器录音需要麦克风权限和 localhost 或 HTTPS。端口被占用时，可以用 `make serve PORT=8081` 改用 8081。

### 曲库管理

打开 **Library** 可以按标题或艺人查找录音，排序、试听和管理歌曲。连接到同一服务的浏览器共享一份曲库。本地应用没有注册、登录或分用户保存的功能。

| 操作 | 对曲库的影响 |
|---|---|
| **Upload audio** | 仅用于临时查询，曲库内容不变。 |
| **Add music** | 保存整条录音并在后台建立索引。每批最多 32 个文件，合计不超过 80 MiB。单条时长 5 秒至 15 分钟，采样率 8–96 kHz，最多 8 声道。 |
| **Edit / Delete** | 编辑标题或艺人，或删除录音、对应的索引和不再使用的音频副本。 |
| **Reset Library** | 用初始曲库恢复工作副本。此操作会丢弃网页中所有新增、删除和编辑记录。 |

一份新的工作副本约占 470 MiB。首次启动和重置都需要完整的 160 条源录音。备份前先停服，再复制整个工作目录，包括隐藏文件。同一目录只能由一个服务进程管理。程序接口见 [HTTP API](README.md#local-http-api)。

| 路径 | 用途 |
|---|---|
| `data/models/` | 命令行与网页共用的编码器和 Dense 检索权重 |
| `data/covers80/` | 初始化与重置时只读的数据库和 MP3 |
| `local/library/` | 工作数据库、音频副本和隐藏的锁文件 |
| `local/research/`、`local/logs/` | 本地实验、训练数据和保存的日志 |

### GPU 兼容性

不同型号的受支持 GPU 可以共用同一份 `mert-l9-pool5.onnx`。文件使用标准 ONNX 格式（opset 17）保存模型的计算图和权重。[ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) 会根据可用硬件选择各个算子的实现。

当前搜索程序需要 NVIDIA GPU。[音频编码器](modules/audio/encoder.cc) 使用 [CUDA 执行提供程序](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)，[DTW 检索](modules/cuda)也使用 CUDA 内核。更换 GPU 架构时，保留原来的模型文件即可。部署时选用覆盖目标 GPU 架构的镜像，开发时可在新机器上运行 `make build BUILD_ARGS=--clean-first` 重新编译。

### 编码器格式

ONNX 编码器包含 [Li 等人发布的 MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M) 的前九层 Transformer，沿用 [CC BY-NC 4.0 许可协议](https://creativecommons.org/licenses/by-nc/4.0/)。模型每五个连续特征向量取一次平均。输入 `audio` 的采样率为 24 kHz，形状为 `[1, 120080]`，输出 `frames` 的形状为 `[1, 75, 1024]`。加载曲库时，程序会检查编码器和检索权重是否与索引匹配。

## 3. 构建部署镜像

[部署镜像](Dockerfile)包含可执行文件、运行库、清单和网页。将 `data/` 只读挂载，给 `local/library/` 保留写权限。先停掉使用同一工作目录的其他服务。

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

## 4. 运行 Covers80 基准测试

数据包已经包含完整索引与 MP3。[录音清单](assets/covers80.csv)指定 160 条录音，[查询清单](assets/queries.csv)指定五秒片段的位置。安装后只需执行一条命令。

```bash
make benchmark ARGS='--output build/rankings.csv'
```

若要重新建库，运行 `make encode` 将特征缓存到 `local/research/covers80/features/`，再用 `make index` 生成 `local/research/covers80/music.duckdb`。通过 `make benchmark ARGS='--database local/research/covers80/music.duckdb'` 评测新库。

每条查询搜索 80 条候选录音。在 1,600 条查询中，[本次评测](results/pool5_int4/README.md)有 920 条首位命中，1,199 条进入前十。另见[逐条排名与试听区间](results/pool5_int4/rankings.csv)。

## 5. 重新训练 Dense 度量

这一步只在重新训练检索权重时需要。安装数据包后，将 [SHS100K-A2A 的 corpus 目录](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/main/corpus)下的 52 个 `test-*-of-00052.parquet` 文件直接放在 `local/research/shs/corpus/` 中，合计约 24.7 GB。只需下载 `corpus`。训练使用[清单](assets/shs_split.csv)中的 2,400 条录音，其中可能包含与 Covers80 同名的作品。MERT 保持冻结，线性变换从单位矩阵开始训练。

```bash
make prepare
make pack ARGS='--discard-intermediate'
make train ARGS='local/research/shs/refit.npz 7 42'
```

以下命令在独立的实验数据库上评测新权重。

```bash
make encode
make index ARGS='--method local/research/shs/refit.npz --database local/research/covers80/refit.duckdb'
make benchmark ARGS='--database local/research/covers80/refit.duckdb --output build/refit.csv'
```

只有离线导入工具使用 [FFmpeg](cmake/ShsAudio.cmake)，由 CMake 按 Git 标签 `n8.1.4` 获取源码。`make pack` 重新估计各维均值和标准差，将训练输入压缩到 `local/research/shs/int4/`。可选参数 `--discard-intermediate` 会逐个验证 INT4 文件，再移除对应的临时 FP16 特征，保留源音频。新训练不会覆盖现有权重。网页继续使用 `data/models/pool5_int4.npz`。

## 第三方依赖

### C++ 与 CUDA

[Dockerfile](Dockerfile) 提供 GPU 运行环境和 Ubuntu 24.04 系统库。下表中未标版本的系统库使用镜像构建时安装的版本。[CMake](cmake/Dependencies.cmake) 按 Git 版本标签获取源码，[DuckDB](cmake/Server.cmake) 和 [ONNX Runtime GPU](cmake/OnnxRuntime.cmake) 默认使用 Linux 预编译库。

| 库与版本 | 项目中的用途 |
|---|---|
| ONNX Runtime GPU 1.22.0 | 通过 CUDA 后端运行 MERT 编码器。 |
| CUDA Runtime、cuBLAS（CUDA 12.8.1） | 管理显存，执行训练和帧间相似度计算所需的矩阵乘法。[子序列 DTW](modules/cuda/alignment.cu) 由项目自行编写的 CUDA 内核实现。 |
| cuDNN 9.7.1.26 | 为 ONNX Runtime 的 GPU 推理提供神经网络算子。 |
| libsndfile | 解码音频文件，读取文件中已有的曲名和艺人标签。 |
| libsoxr | 将音频重采样到 MERT 使用的 24 kHz。 |
| DuckDB 1.4.4 | 存储录音元数据和帧向量，离线导入时还用于读取 Parquet 文件。 |
| libarchive | 读写 NPZ 权重和特征文件的 ZIP 容器。 |
| zlib (`zlib1g`) | 为部署镜像中的运行库提供压缩支持。 |
| rapidcsv 8.84 | 读取 Covers80 曲目清单、查询起点和 SHS 训练清单。 |
| CLI11 2.5.0、spdlog 1.17.0 | 分别负责命令行参数解析和运行日志。 |
| cpp-httplib 0.28.0、nlohmann/json 3.12.0 | 分别负责静态网页与 HTTP 接口，以及 JSON 解析和序列化。 |
| [FFmpeg n8.1.4](cmake/ShsAudio.cmake) | 仅 `make prepare` 使用 `libavformat`、`libavcodec`、`libswresample` 和 `libavutil` 解码并重采样 SHS 音频。网页服务无需 FFmpeg。 |
| GoogleTest 1.17.0 | 启用 `BUILD_TESTING` 时用于 C++ 和 CUDA 单元测试。 |

### 网页与浏览器测试

前端使用 Node.js 22 构建。下表列出 [package.json](web/package.json) 中的全部直接依赖。包括间接依赖在内的完整版本清单见 [package-lock.json](web/package-lock.json)。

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

## 源码导览

[命令行程序](apps)调用[各模块的 C++ 接口](modules)。主要实现按功能划分为[音频编码](modules/audio)、[文件格式](modules/io)、[CUDA 内核](modules/cuda)、[检索](modules/retrieval)、[训练](modules/training)和[评测](modules/evaluation)。[单元测试](modules)与各模块的实现放在一起。
