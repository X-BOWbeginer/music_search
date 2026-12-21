# music_search

[English](README.md) · **简体中文**

给出一段五秒的录音，系统会按相似度列出曲库中的候选录音，并标出每条录音里最匹配的播放区间。项目使用 C++17 编写，通过 Docker 在 Linux 或 WSL 2 上编译和运行。

**简体中文报告** · [旧版 PDF](output/pdf/final_report.zh-CN.pdf) · [Markdown](FINAL_REPORT.zh-CN.md)

**英文提交版** · [旧版 PDF](output/pdf/final_report.pdf) · [Markdown](FINAL_REPORT.md)

报告介绍方法设计、实验结果和局限性。本指南介绍如何搭建环境和使用程序。如果只想搜索自己的曲库，完成第 1、2 节即可。

默认配置采用 Pooling 5 和 INT4，每个五秒片段保留 75 帧。旧版 25 帧曲库需从原始音频重新建库，请先保留旧数据库和工作副本中的个人录音。在独立目录准备[原始编码器](https://drive.google.com/file/d/1vzcyFxUnKU82LvzA71A2mP722p-BWdSn/view?usp=drive_link)和对应的新版曲库。没有新库时，可按第 2 节或第 4 节从音频建库。

```text
data/music.duckdb
data/onnx/mert-l9.onnx
```

```bash
make image
make encoder
make serve
```

[http://localhost:8080](http://localhost:8080) · [Web app and HTTP API (English)](README.md#search-in-the-browser) · [Library management and Reset Library (English)](README.md#library-management) · [Docker volumes (English)](README.md#3-build-a-deployment-image)

## 1. 在 Docker 中开发

请在 Linux 或 WSL 2 终端中进入项目根目录，再执行下文的命令。宿主机需要 x86-64 CPU、NVIDIA GPU 及兼容的显卡驱动，并安装 GNU Make 和[支持通过 Compose 使用 GPU 的 Docker](https://docs.docker.com/reference/compose-file/container-spec/#gpus)。

- Windows 用户请启用 [Docker Desktop 的 WSL 2 后端](https://docs.docker.com/desktop/features/gpu/)，并为所用的 Linux 发行版开启 [WSL 集成](https://docs.docker.com/desktop/features/wsl/)。建议将项目放在 WSL 的 Linux 文件系统中。
- Linux 用户请使用 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 配置 Docker 的 GPU 支持。

[开发镜像](Dockerfile)包含 Ubuntu 24.04、CUDA 12.8.1、cuDNN 9.7.1、GCC、CMake、Ninja、GDB 和 clang-format。编译和测试都在容器内进行。

依次构建开发镜像、检查容器能否识别 GPU，然后编译并运行测试。

```bash
make image
make run CMD=nvidia-smi
make test
```

首次构建需要联网。CMake 通过 [FetchContent](cmake/Dependencies.cmake) 下载指定版本的 CLI11、rapidcsv、GoogleTest 和 [ONNX Runtime GPU 1.22.0](cmake/OnnxRuntime.cmake)。基础测试无需下载模型或准备实验数据。如果本地已有示例 MP3、模型和 Covers80 索引，CTest 还会运行一次真实音频检索测试。

### 常用命令

| 命令 | 用途 |
|---|---|
| `make` 或 `make build` | 配置项目，增量编译 C++ 和 CUDA 代码。 |
| `make test` | 编译并运行 CTest。用 `make test ARGS='-R help'` 可以只运行三个命令行工具的帮助测试。 |
| `make clean` | 清理编译产物，保留已下载的依赖和数据。 |
| `make shell` | 进入 GPU 容器的 Bash 终端，输入 `exit` 退出。 |
| `make run CMD='music_search --help'` | 在开发环境中执行指定命令。 |
| `make image` | 在宿主机上构建开发镜像。工具链更新后可重新执行。 |
| `make release` | 在宿主机上构建部署镜像。 |

从宿主机执行开发命令时，[Makefile](Makefile) 会使用当前 Linux 用户和用户组的 ID 启动[临时 Compose 容器](https://docs.docker.com/reference/cli/docker/compose/run/)。[Compose](compose.yaml) 将项目根目录挂载到容器内的 `/workspace`。退出容器后，源码修改、编译产物和 `data/` 下的文件都会保留在宿主机上。传入文件路径时，请使用相对于项目根目录的路径。

[CMake 开发预设](CMakePresets.json) 会针对容器可见的 GPU 编译，保留调试符号，并将编译产物写入独立目录 `build/docker/`。更换 GPU 架构后，运行 `make build BUILD_ARGS=--clean-first` 重新编译 CUDA 内核。

`index`、`search`、`benchmark`、`encode` 和 `train` 都会先编译所需工具。用 `ARGS` 传递参数。路径中有空格时可写成 `make search ARGS='"data/my query.wav" --top 5'`。

### VS Code

在 VS Code 中打开 Linux 文件系统里的项目目录，从命令面板选择 **Dev Containers: Reopen in Container**。[开发容器配置](.devcontainer/devcontainer.json) 使用同一个 Compose 服务，创建容器时自动运行 `make build`，并根据 `build/docker/compile_commands.json` 配置 C++ IntelliSense。在 [Dev Container](https://code.visualstudio.com/docs/devcontainers/create-dev-container) 的终端里，Make 会直接在当前容器内执行开发命令。

## 2. 搜索自己的曲库

**[从 Google Drive 下载 mert-l9.onnx](https://drive.google.com/file/d/1vzcyFxUnKU82LvzA71A2mP722p-BWdSn/view?usp=drive_link)**（约 242 MiB）。

```bash
mkdir -p data/onnx data/music
```

将下载的模型保存为 `data/onnx/mert-l9.onnx`。把要建立索引的录音放进 `data/music/`，另外准备一个查询文件 `data/query.wav`。快速试用时，也可以直接用曲库中的录音作为查询。程序支持 MP3、WAV、FLAC 和 Ogg，每段录音至少需要五秒。

先运行 `make encoder` 生成 `data/onnx/mert-l9-pool5.onnx`。仓库已包含[训练好的检索权重](models/pool5_int4.npz)。先为曲库建立一次本地索引，再运行搜索命令。换查询时只需重复第二条命令。曲库内容或检索权重发生变化后，需要重建索引。

```bash
make index ARGS='--folder data/music --database data/native/mine.duckdb'
make search ARGS='data/query.wav --start 0 --top 10 --database data/native/mine.duckdb'
make serve ARGS='--database data/native/mine.duckdb'
```

每条结果包含排名、录音 ID、相似度分数、建议播放的起止时间（秒）和录音名称。程序从 `--start` 指定的位置读取五秒音频。可以在一条命令里传入多个查询文件，共用同一份模型和索引。如果索引中包含查询所用的原始录音，搜索结果也可能返回它。

### GPU 兼容性

不同型号的受支持 GPU 可以共用同一份 `mert-l9-pool5.onnx`。文件使用标准 ONNX 格式（opset 17）保存模型的计算图和权重。[ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) 会根据可用硬件选择各个算子的实现。

当前搜索程序需要 NVIDIA GPU。[音频编码器](modules/audio/encoder.cc) 使用 [CUDA 执行提供程序](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)，[DTW 检索](modules/cuda)也使用 CUDA 内核。更换 GPU 架构时，保留原来的模型文件即可。部署时选用覆盖目标 GPU 架构的镜像，开发时可在新机器上运行 `make build BUILD_ARGS=--clean-first` 重新编译。

### 编码器格式与文件校验

本项目将 [Li 等人发布的 MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M) 的前九层 Transformer 导出为 ONNX，沿用 [CC BY-NC 4.0 许可协议](https://creativecommons.org/licenses/by-nc/4.0/)。[转换工具](tools/pool5.mjs) 只将最后的分组长度从 15 改为 5，保留原始预训练权重。输入 `audio` 的形状为 `[1, 120080]`，采样率为 24 kHz，输出 `frames` 的形状为 `[1, 75, 1024]`。

首次运行 `make encoder` 时需要原始导出文件。转换成功后，后续运行会直接校验 `mert-l9-pool5.onnx` 的 SHA-256，运行时只需保留转换后的编码器。原始下载文件可按以下命令校验。

```bash
echo 'afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba  data/onnx/mert-l9.onnx' | sha256sum -c -
```

## 3. 构建部署镜像

[多阶段 Dockerfile](Dockerfile) 使用与开发环境相同的工具链编译 Release 版本。最终镜像包含三个可执行程序、运行库、数据清单和检索权重。运行时挂载 `data/` 目录，提供编码器、音频和索引。[构建上下文配置](.dockerignore) 会排除本地数据、编译产物和 Git 历史。

```bash
make release
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data" music_search:local \
  build --folder data/music --database data/native/mine.duckdb
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data:ro" music_search:local \
  search data/query.wav --start 0 --top 10 --database data/native/mine.duckdb
```

如果已按第 2 节生成 `data/native/mine.duckdb`，构建镜像后就可以跳过建索引的步骤，直接执行最后一条搜索命令。镜像默认运行 `music_search`。要运行另外两个工具，在镜像名前加入 `--entrypoint music_search_encode` 或 `--entrypoint music_search_train`。

构建部署镜像时，即使构建机没有 GPU，也可以为多种 GPU 架构编译。如果只需支持一种[计算能力（Compute Capability）](https://developer.nvidia.com/cuda/gpus)，可以显式指定目标。例如，针对计算能力 8.9 的显卡，运行 `make release CUDA_ARCHITECTURES=89`。

## 4. 运行 Covers80 基准测试

把 160 条 MP3 原始录音放入 `data/audio/coversongs/covers32k/`。评测使用固定的[录音清单](assets/covers80.csv)和[五秒查询位置](assets/queries.csv)。

```bash
make encode
make index
make benchmark ARGS='--output build/rankings.csv'
```

编码器将临时特征保存在 `data/native/features/`，建库生成 `data/music.duckdb`。已有新库和 MP3 时，只需运行最后一条命令。默认直接从原始 MP3 编码查询，另加 `--features data/native/features` 才会使用临时缓存。每条查询搜索另一侧的 80 个候选版本，共 1,600 条。可对照[逐条排名与播放区间](results/pool5_int4/rankings.csv)。网页服务不需要这些临时特征。

## 5. 重新训练 Dense 度量

在独立的工作目录中，把 52 个 SHS 原始 Parquet 文件放进 `data/shs/corpus/`。本次使用[录音清单](assets/shs_split.csv)中可用的全部 2,400 条录音，包含曲名可能与测试集重叠的作品。MERT 保持冻结，Dense 从单位矩阵开始训练。

```bash
make prepare
make pack ARGS='--discard-intermediate'
make train ARGS='data/native/refit.npz 7 42'
make encode
make index ARGS='--method data/native/refit.npz --database data/native/refit.duckdb'
make benchmark ARGS='--database data/native/refit.duckdb --output build/refit.csv'
```

只有离线导入工具使用 [FFmpeg](cmake/ShsAudio.cmake)，由 CMake FetchContent 固定版本并校验。`make pack` 重新估计各维均值和标准差，将训练输入压缩到 `data/shs/int4/`。可选参数 `--discard-intermediate` 会逐个验证 INT4 文件，再移除对应的临时 FP16 特征，保留源音频。新训练不会覆盖现有权重。用 `make serve ARGS='--database data/native/refit.duckdb'` 启动新模型的网页。

## 源码导览

[命令行程序](apps)调用[各模块的 C++ 接口](modules)。主要实现按功能划分为[音频编码](modules/audio)、[文件格式](modules/io)、[CUDA 内核](modules/cuda)、[检索](modules/retrieval)、[训练](modules/training)和[评测](modules/evaluation)。[单元测试](modules)与各模块的实现放在一起。
