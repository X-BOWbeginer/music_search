# CS 6913 Course Project 选题阅读与比较

**课程：** Web Search Engines，Fall 2026  
**阅读日期：** 2026 年 11 月 17 日  
**覆盖范围：** Course Projects 下的全部 5 个页面，共 21 个选题（Project #1-#21）。

本文用中文解释选题，保留英文专业术语（English terms），方便对照课程材料、阅读论文和查找实现。每项中的**老师给出的方向**概括课程网页；**建议实施范围、难度、资源判断和推荐**是本文的分析，不属于额外课程要求。建议默认采用范围明确的实验，尽量复用已有软件和预训练模型（pretrained models）。

## 目录

1. [信息来源与课程要求](#1-信息来源与课程要求)
2. [先理解这些术语](#2-先理解这些术语)
3. [全部 21 个选题对比](#3-全部-21-个选题对比)
4. [Project #1-#4：索引结构与检索效率](#4-project-1-4索引结构与检索效率)
5. [Project #5-#9：检索方法与网页内容](#5-project-5-9检索方法与网页内容)
6. [Project #10-#13：反馈、学习与压缩](#6-project-10-13反馈学习与压缩)
7. [Project #14-#15：爬虫与重复检测](#7-project-14-15爬虫与重复检测)
8. [Project #16-#21：神经检索与近期研究](#8-project-16-21神经检索与近期研究)
9. [容易混淆的选题有什么区别](#9-容易混淆的选题有什么区别)
10. [建议优先考虑的方向](#10-建议优先考虑的方向)
11. [数据、评估与选题说明准备](#11-数据评估与选题说明准备)
12. [论文资料与阅读范围](#12-论文资料与阅读范围)

## 1. 信息来源与课程要求

### 五个选题页面

[课程资源主页](https://research.engineering.nyu.edu/~suel/cs6913/projects.html)的 Course Projects 下有 5 个链接，选题编号连续排列：

| 来源 | 选题编号 | 主要内容 |
| --- | --- | --- |
| [选题页面 1](https://research.engineering.nyu.edu/~suel/cs6913/courseproj1.html) | #1-#4 | 索引剪枝（pruning）、选择性检索（selective search）、量化（quantization）、分层索引（tiering） |
| [选题页面 2](https://research.engineering.nyu.edu/~suel/cs6913/courseproj2.html) | #5-#9 | ANN、混合检索（hybrid retrieval）、文档扩展（document expansion）、摘要片段（snippets）、模板内容（boilerplate） |
| [选题页面 3](https://research.engineering.nyu.edu/~suel/cs6913/courseproj3.html) | #10-#13 | 相关性反馈（relevance feedback）、学习式压缩（learned compression）、排序蒸馏（ranking distillation）、文档重排（document reordering） |
| [选题页面 4](https://research.engineering.nyu.edu/~suel/cs6913/courseproj4.html) | #14-#15 | 新网页发现（new-page discovery）、近重复检测（near-duplicate detection） |
| [选题页面 5](https://research.engineering.nyu.edu/~suel/cs6913/courseproj5.html) | #16-#21 | 编码器（encoders）、RAG、DIME、SPLADE、神经索引剪枝、学习式 ANN 终止条件 |

老师允许学生提出相关的自选题目。网页中的排列顺序不代表老师的偏好。页面 1 还提到，可以提供 DeepImpact 等学习式稀疏索引（learned sparse indexes）；具体文件及获取方式需要在确定方案时核实。

### 本地课程说明中的要求

工作目录中的[项目说明](projects.pdf)日期为 **2026 年 11 月 10 日**，补充了以下要求：

| 项目 | 课程说明要求 |
| --- | --- |
| 人数 | 1 人或 2 人；两人组需要完成更多工作。 |
| 工作量 | 大致以每人的工作量略高于 Assignment 2 为参考。 |
| 选题说明（proposal） | 约 1 页，提交 PDF，说明选题、目标、数据集、评估方式和参与人员。 |
| Proposal 截止日期 | 文件写的是 **2026 年 11 月 16 日**。相对于本文阅读日期已经过去，是否延期或有新通知尚未核实。 |
| 最终截止日期 | 约 **2026 年 12 月 20 日**；文件给出的是大致时间。 |
| 最终交付 | 代码与报告（report）；演示（demo）可选。 |
| 报告长度 | 1 人约 10 页，2 人约 15 页，11pt 字号。若整个项目只写论文，则预期篇幅更长。 |
| 报告内容 | 做了什么、如何实现、考虑过哪些其他方法、实验结果，以及相关研究引用。 |

说明中明确把数据寻找、获取和预处理（preprocessing）视为项目工作的一部分。因此，选题时不仅要看算法是否容易，也要确认数据是否拿得到、格式能否使用。

## 2. 先理解这些术语

| 中文与英文术语 | 在这些选题中的含义 |
| --- | --- |
| BM25 / 词法检索（lexical retrieval） | 根据查询词匹配、词频和文档长度等信号进行排序，是常用的比较基线（baseline）。 |
| 倒排索引（inverted index） | 从一个词定位到包含它的文档，或对它具有非零学习权重的文档。 |
| 倒排项（posting） | 倒排列表中的一条记录，通常包含 document ID，以及词频或分数信息。 |
| 影响分数（impact score） | 预先计算好的某个词对某篇文档检索得分的贡献。 |
| 稀疏神经检索（sparse neural retrieval） | 模型输出词表空间中的稀疏向量，大多数位置为零，非零权重可用倒排索引检索。DeepImpact、SPLADE 属于这个大类。 |
| 稠密检索（dense retrieval） | 把查询和文档转换为嵌入向量（embeddings），通过向量相似度排序。 |
| 近似最近邻检索（approximate nearest-neighbor search, ANN） | 不与全部向量逐一比较，尽量快速找出相似向量，以部分精确性换取效率。 |
| HNSW / Vamana / NSG | 图式 ANN 方法（graph-based ANN）的例子，通过遍历向量之间的图结构完成检索。 |
| 重排序（reranking） | 先用便宜的方法召回候选文档（candidates），再用更复杂的方法对候选重新打分。 |
| 排名融合（rank fusion） | 根据多个结果列表中的排名合并结果，例如倒数排名融合（reciprocal rank fusion, RRF）。 |
| 相关性反馈（relevance feedback） | 利用已被判断为相关的文档改进检索。伪相关性反馈（pseudo-relevance feedback, PRF）则假设初次检索的部分高排名文档是相关的。 |
| 相关性标注（qrels） | 查询与文档之间的相关性判断，用来评估检索结果。 |
| 检索增强生成（retrieval-augmented generation, RAG） | 先检索证据，再让语言模型根据证据生成回答。 |
| 帕累托权衡（Pareto trade-off） | 某个方案无法在所有目标上同时更好，例如更快的检索可能需要牺牲一点质量。 |

## 3. 全部 21 个选题对比

难度按后文建议的范围判断：**中等**表示基线清晰、实现范围容易控制；**较高**表示需要较多系统整合、实验或数据工作；**很高**表示研究问题与底层实现风险相互叠加。难度判断不等于成绩预测。

**资源说明：** CPU 方向仍可能消耗较多内存（RAM）和磁盘。神经检索方向通常可用 GPU 加速编码（encoding）或推理（inference）；若能获取预计算 embeddings、现成索引或较小模型，资源要求可以降低。实际需求取决于数据规模与实现。

| # | 选题 | 核心问题 | 难度 | 资源特点 | 主要难点 |
| --- | --- | --- | --- | --- | --- |
| 1 | 静态剪枝（static pruning） | 哪些 postings 可以删除，同时保留检索质量？ | 较高 | CPU、索引存储 | 索引变小不一定带来等比例加速。 |
| 2 | 选择性检索分片（selective-search sharding） | 如何分组，使每个查询只搜索少量 shards？ | 较高 | CPU；可选 embedding 推理 | 区分分片质量与路由质量的影响。 |
| 3 | 分数量化（impact-score quantization） | 检索分数需要保留多少精度？ | 中等 | CPU | 真正紧凑地存储，并分析排名变化。 |
| 4 | 索引分层（index tiering） | 哪些文档和查询需要更昂贵的搜索？ | 较高 | CPU；可选 ML | 同时设计文档分层和查询升级策略。 |
| 5 | ANN 与混合检索（hybrid retrieval） | 哪种配置的质量与成本权衡更好？ | 中等至较高 | CPU/RAM；编码可用 GPU | 固定 embeddings 和预算后公平比较。 |
| 6 | 词法种子与图探索（lexical seeds + graph exploration） | 能否用 BM25 结果引导 dense search？ | 较高 | Embeddings、图存储 | 构建或获取文档邻居图。 |
| 7 | 文档扩展（document expansion） | 增加词语能否找回用词不同的相关文档？ | 中等至较高 | 生成或编码算力 | 索引膨胀、生成内容不准确。 |
| 8 | 搜索片段（snippet generation） | 怎样的短片段最能说明结果与查询的关系？ | 中等至较高 | CPU；可选 LLM | 设计可信的质量评估。 |
| 9 | 模板与冗余内容检测（boilerplate detection） | 如何区分网页正文和重复组件？ | 中等至较高 | CPU、原始 HTML | 代表性 HTML 与正文标注。 |
| 10 | 反馈与查询扩展（feedback / query expansion） | 初次结果能否帮助构造更好的查询？ | 中等 | CPU；可选 LLM | 查询漂移（query drift）与参数选择。 |
| 11 | 学习式索引压缩（learned index compression） | ML 能否利用聚类后 postings 的规律？ | 很高 | CPU、ML 训练 | 保证可解码，并使总成本具有竞争力。 |
| 12 | 排序蒸馏（ranking distillation） | 能否学习大型搜索引擎的排序偏好？ | 较高 | 教师结果、ML 训练 | 教师数据与实验语料对齐。 |
| 13 | 文档 ID 重排（document ID reordering） | 修改 ID 顺序能否改善压缩或速度？ | 中等至较高 | CPU/RAM | 集成到索引和查询处理流程。 |
| 14 | 新 URL 发现（new-URL discovery） | 爬虫该优先重访哪些页面？ | 较高 | 爬虫或时间序列数据 | 时间信息与发现任务的真实标签。 |
| 15 | 近重复检测（near-duplicate detection） | 如何避免对所有网页两两比较？ | 中等 | CPU/RAM | 同时衡量候选减少量和漏检量。 |
| 16 | Bi-encoder 与 cross-encoder | 排序质量与推理成本有何差别？ | 中等至较高 | GPU 有帮助 | 候选集合相同，计时方式一致。 |
| 17 | RAG 方法 | 什么检索策略能改善有证据支持的回答？ | 较高 | 检索与 LLM 推理 | 范围容易过大，回答质量不易评估。 |
| 18 | DIME / Rational Retrieval Acts | 训练后还能否改善已有表示？ | 较高 | Embeddings 或稀疏索引 | 正确复现及满足各方法的数据条件。 |
| 19 | SPLADE | 模型版本如何影响质量、稀疏度与效率？ | 中等至较高 | 编码时 GPU 有帮助 | 收敛到明确问题，而非堆砌模型运行结果。 |
| 20 | 神经索引剪枝（neural index pruning） | 学习式 sparse postings 应该如何删除？ | 较高 | 学习式稀疏索引、CPU | 相比已有剪枝基线取得有意义的改善。 |
| 21 | 学习式 ANN 停止条件（learned ANN termination） | 简单查询能否更早停止图搜索？ | 很高 | 可修改的 ANN、ML | 搜索循环、训练标签与控制器开销。 |

## 4. Project #1-#4：索引结构与检索效率

本节课程方向来自[选题页面 1](https://research.engineering.nyu.edu/~suel/cs6913/courseproj1.html)。

### Project #1：静态索引剪枝（Static Index Pruning）

**老师给出的方向：** 在 BM25 或学习式稀疏索引上研究剪枝，重点比较：在检索质量固定时，追求最小存储与追求最快查询，会不会得到不同方案？

**直观理解：** 一篇文档中的许多词，几乎不会帮助它成为有用的搜索结果。删除对应 postings 可以省空间，但查询速度还取决于剩下哪些列表和数据块。因此，即使删除数量相同，不同删除策略带来的加速也可能不同。

**建议实施范围：** 固定一种 scoring model，建立不剪枝的 baseline。比较全局 impact threshold 与每篇文档最多保留若干 postings 的策略，扫描参数，在相近 nDCG@10 等质量水平下比较索引大小和延迟。完成后可增加考虑 query frequency 的策略。

**如何评估：** 压缩后字节数、保留 postings 数量、平均与 p95 查询延迟、检索质量；画出质量、大小、延迟之间的 trade-off。

**主要难点：** 需要实际修改索引并运行 query processor。只在已经召回的结果中删文档，不能证明静态索引剪枝的效果。

**适合谁：** 对索引和性能优化感兴趣，愿意处理底层结构。主要依赖 CPU。参考[2018 年大小与速度权衡论文](http://engineering.nyu.edu/~suel/papers/prunetrade-bd18.pdf)及[神经检索剪枝研究](https://arxiv.org/abs/2304.12702)。

### Project #2：为选择性检索设计分片（Sharding for Selective Search）

**老师给出的方向：** 重点研究如何把文档划分为 shards，使查询只需搜索部分相关分片。可以基于 BM25、学习式 sparse retrieval 或 dense retrieval。

**直观理解：** 把主题相近的文档放在一起，查询就可能只访问几个主题分片。困难在于既要主题聚集，又不能让少数分片特别大或特别慢。

**建议实施范围：** 比较随机分片（random partitioning）、词法聚类（lexical clustering）或 embedding clustering。研究分片时固定 shard 数量与 query routing 策略，再测试大小均衡等改进。可以先用各分片的代表向量实现简单 router。

**如何评估：** 检索质量、相关文档覆盖率、访问 shard 数量、处理文档或 postings 数量、分片大小均衡程度，以及总计算工作量。

**主要难点：** Sharding 与 routing 相互影响。如果每种分片都使用不同 router，就难以判断提升来自哪一部分。单机模拟可以研究计算量减少，但不能据此直接声称分布式实际耗时得到相同加速。

**适合谁：** 对分布式搜索架构和 clustering 感兴趣。课程参考为 [Kulkarni 与 Callan 的 selective search 研究](https://dl.acm.org/doi/10.1145/2738035)。

### Project #3：索引分数量化（Index Quantization）

**老师给出的方向：** 比较 impact score 的不同量化方法，包括位数、非线性映射、压缩，以及只量化部分索引。

**直观理解：** 分数 0.713829 可能不需要保留那么多位，也能得到相近排名。把大量分数改存为较小整数可以节省空间、简化计算，但舍入误差可能改变文档顺序。

**建议实施范围：** 用浮点 impact scores 作为 baseline，比较线性量化（linear quantization）与对数量化（logarithmic quantization），例如分别测试 4、6、8 bits。明确采用全局映射还是每个 term 单独映射；若按 term 映射，需要在累加前恢复到可比较尺度。存储时真正实现 bit packing。

**如何评估：** nDCG@10 或 MRR@10、与浮点基线的排名重合度、bytes per posting、查询延迟。把“预计算 BM25 的收益”和“量化本身的收益”分开测量。

**主要难点：** 用一个 Python integer 保存所谓 4-bit 分数，并不代表实际只占 4 bits。编码、scale metadata、解码和分数累加都会影响结论。

**适合谁：** 想做范围清晰的系统实验，或想使用 C++ 研究存储与性能。CPU 即可，是值得优先考虑的方向。

### Project #4：索引分层与查询升级（Index Tiering）

**老师给出的方向：** 把文档分为多个 tiers，决定文档放在哪层，并判断哪些查询需要访问后续层。也可研究 dense retrieval 的分层。

**直观理解：** 第一层只放较少、但容易满足常见查询的文档。简单查询在第一层结束，困难查询再搜索第二层。

**建议实施范围：** 做两层 BM25。先使用简单的文档优先级信号分层，以始终搜索两层作为一个 baseline，再比较只搜第一层，以及根据第一层分数或置信度决定是否升级（escalation）的策略。之后可加入学习式升级模型。

**如何评估：** nDCG@10、Recall@k、升级比例、平均计算量、p95 延迟。升级查询必须计入第一阶段的开销；合并不同索引的结果时，需要保证评分统计具有可比性。

**主要难点：** 文档分层与升级策略都要有效。表面上很省计算的策略，可能漏掉第一层之外的相关文档。

**适合谁：** 喜欢检索 pipeline 和成本优化。相比 #3、#10，需要同时处理更多模块。

## 5. Project #5-#9：检索方法与网页内容

本节课程方向来自[选题页面 2](https://research.engineering.nyu.edu/~suel/cs6913/courseproj2.html)。

### Project #5：ANN 检索与混合检索（ANN and Hybrid Retrieval）

**老师给出的方向：** 比较 ANN 算法、研究 ANN graph 更新，或通过 rank fusion 把 ANN 与 BM25、DeepImpact 结合。

**直观理解：** Dense embeddings 可以连接用词不同但语义接近的文本；逐个比较所有向量成本较高，ANN 通过近似搜索加速。再加入 lexical retrieval，可以保留关键词匹配的优势。

**建议实施范围：** 先选一条主线：在相同 embeddings 上比较两种 ANN 方法，或研究 HNSW 参数与 BM25 + RRF。用规模可控的数据运行精确向量搜索（exact vector search）作为参考，改变 search effort，比较质量与成本曲线。

**如何评估：** 相对精确近邻的 ANN Recall@k、基于 qrels 的检索质量、延迟、内存、建索引时间。这两种“召回”对应不同问题，需要分开报告。

**主要难点：** Encoder、硬件、线程数、内存预算不同，可能掩盖 ANN 方法本身的差异。动态图更新建议作为独立主线，不要同时全部开展。

**适合谁：** 想研究 vector search 或 hybrid retrieval。已有 embeddings 后，图搜索可主要在 CPU 上完成，编码可用 GPU 加速。

### Project #6：用词法结果引导稠密检索（Lexically-Accelerated Dense Retrieval, LADR）

**老师给出的方向：** 复现或扩展 [LADR](https://arxiv.org/abs/2307.16779)，例如改变邻居数量、图遍历深度，或根据 BM25 rank 分配不同探索预算。

**直观理解：** 先用 BM25 找到一批文档作为种子（seeds），再沿着 embedding space 中的文档邻居图，寻找语义上相近的其他文档，并计算 dense scores。BM25 提供图搜索的起点。

**建议实施范围：** 先实现 lexical seeds + neighbor expansion，与 BM25、dense retrieval、RRF 比较。然后只测试一个改进，例如给 BM25 排名更高的 seeds 分配更多扩展机会，同时尽量固定总候选预算。

**如何评估：** nDCG@10、Recall@k、dense scoring 次数、访问图节点数，以及包含 BM25 阶段的总延迟。图构建时间和存储另行统计。

**主要难点：** 获取或构建 document proximity graph。仅对 BM25 原有候选做 reranking，并没有检验邻居扩展的作用。

**适合谁：** 希望围绕一篇明确论文做复现与小幅改进。比简单比较 RRF 需要更多工程工作。

### Project #7：在索引前扩展文档（Document Expansion）

**老师给出的方向：** 比较文档扩展方法、写相关综述（survey），或用语言模型提出新扩展方法。网页列举 Doc2Query、docT5query、Doc2Query--、SparTerm。

**直观理解：** 文档写的是“心肌梗死（myocardial infarction）”，查询用的是“heart attack”，两者相关但词面不同。提前给文档添加相关术语或可能被问到的问题，可以帮助 BM25 找到它。

**建议实施范围：** 比较原始 BM25、使用 pretrained query generator 扩展的 BM25，以及过滤低质量扩展后的版本。改变每篇文档的生成查询数量或过滤阈值。若有现成 expansions，可以降低生成成本。

**如何评估：** 检索质量、索引增长、建索引时间、查询延迟、离线生成成本。分析扩展有效和引入噪声的具体例子。

**主要难点：** 生成内容可能不准确。Doc2Query-- 研究在建索引前过滤有害生成查询；SparTerm 则学习词表权重和激活，不是简单追加生成文本。参考 [Doc2Query](https://arxiv.org/abs/1904.08375)、[Doc2Query--](https://arxiv.org/abs/2301.03266)、[SparTerm](https://arxiv.org/abs/2010.00768)。

**适合谁：** 对 NLP 和检索结合感兴趣。可以只做预训练模型推理；自行训练模型属于更大的范围。

### Project #8：生成搜索结果片段（Snippet Generation）

**老师给出的方向：** 阅读、实现并比较 snippet 方法，可以采用人工评估（human evaluation）、passage-based evaluation，也可使用 LLM 生成或评估。

**直观理解：** Snippet 要帮助用户判断“这条结果是否与我的查询有关”。一段通顺的全文摘要，如果没有呈现查询对应的信息，也可能不是好的搜索片段。

**建议实施范围：** 在相同文档和长度限制下，比较文档开头截取、query-biased sentence/window selection，以及可选的 LLM snippet。设计小规模盲测（blinded pairwise evaluation），比较相关性、可读性和忠实性。

**如何评估：** 人类偏好、证据覆盖、事实支持程度、延迟及模型成本。报告标注者一致性或不确定性。LLM judge 可以辅助，但应与人工判断做一定核对。

**主要难点：** 评估设计与生成算法同样重要。如果评审知道片段来自哪种方法，结果可能受偏好影响。

**适合谁：** 对搜索体验和语言生成感兴趣。应尽早确定数据和评估方式。

### Project #9：网页模板与冗余内容检测（Template and Boilerplate Detection）

**老师给出的方向：** 检测网页中的重复结构和重复文本。对于工作量更大的两人项目，还可以评估清理这些内容对 retrieval quality 的影响。

**直观理解：** 菜单、导航栏、cookie 提示、版权声明经常重复出现，但不代表网页主体内容。去除这些内容可能改善用于索引的文档表示。

**建议实施范围：** 从多个网站的原始 HTML 开始，比较简单 text-density rule 与利用跨页面重复 DOM blocks 或重复文本的方法。人工标注一部分 content blocks，先测正文提取质量，再考虑增加清理前后的 BM25 实验。

**如何评估：** 正文识别 precision / recall、处理速度、保留文本量，以及可选的检索质量。测试网站应包含没有参与规则调参的网站。

**主要难点：** 纯文本数据集可能已经丢失 HTML 结构；过度清理还可能删除重要的重复信息，例如商品属性。

**适合谁：** 喜欢实用的 web data processing。算力需求通常可控，但需要认真准备 HTML 数据与标注。

## 6. Project #10-#13：反馈、学习与压缩

本节课程方向来自[选题页面 3](https://research.engineering.nyu.edu/~suel/cs6913/courseproj3.html)。

### Project #10：相关性反馈与查询扩展（Relevance Feedback and Query Expansion）

**老师给出的方向：** 在带相关性标注的数据集上研究 query expansion 和 relevance feedback。可以复用作业系统，或使用 Lucene、PISA 等，也可以探索 LLM 方案。

**直观理解：** 初次搜索的结果提供了与查询相关的词汇。用这些词再次搜索，可能找到更好的结果；但如果初次结果就错了，新词也可能让查询偏离原意，这就是 query drift。

**建议实施范围：** 比较 BM25、传统 PRF 方法（例如 RM3），以及可选的 LLM expansion。改变 feedback depth、扩展词数量和原查询权重。用 development queries 调参，保留独立 test queries 做最终评价。

**如何评估：** 根据数据集选用 MAP、nDCG@10、MRR、P@k，并记录延迟。除了平均提升，还应报告多少查询变好、多少查询变差。

**主要难点：** 控制 query drift，避免 evaluation leakage。如果直接使用真实相关性标签做反馈，需要明确说明这是模拟的显式反馈（explicit feedback），与无监督的 PRF 不同。

**适合谁：** 已有 BM25 与 qrels，希望快速进入有明确对照组的检索实验。属于较容易控制范围的方向；不用 LLM 时主要依赖 CPU。

### Project #11：用机器学习改进索引压缩（ML for Clustered Index Compression）

**老师给出的方向：** 对聚类后的索引数据（clustered index data），研究 ML 能否改进 IPC 等压缩方法。老师明确提到需要 ML 背景。

**直观理解：** 相似文档经常具有相近的词语分布。模型可能利用这种规律，预测 postings 的某些属性，从而比通用编码方法更省空间。

**建议实施范围：** 先复现传统 clustered-index compression baseline，再针对一个组件，例如 document ID gaps 或 block properties，使用小模型预测，并明确 residual encoding 如何工作。先在小数据上保证可以正确解码，再扩大规模。

**如何评估：** 总压缩大小，包含模型和 metadata；编码时间；解码吞吐量（decoding throughput）；查询性能。如果声称无损压缩（lossless compression），必须验证精确恢复。使用未参与训练的 blocks 或 partitions 评估。

**主要难点：** 预测准确不代表完整系统更小、更快。Decoder 只能使用解码时实际可获得的信息，模型本身和残差也需要存储。

**适合谁：** 熟悉 compression、index internals 和 ML，并愿意承担较高研究风险。没有现成基础设施时，不太适合作为短期单人项目的首选。

### Project #12：向大型搜索引擎学习排序（Ranking Distillation）

**老师给出的方向：** 把大型搜索引擎的排序作为训练信号，训练更复杂的 second-stage ranker，再检查它是否能改善标准数据集上的检索结果。

**直观理解：** 搜索引擎作为教师（teacher），提供“哪些文档应该排在前面”的例子。学生模型（student model）学习这些偏好，再对 BM25 等初次召回结果进行 reranking。

**建议实施范围：** 先确认如何获取 teacher result lists，以及如何将其中的文档映射到实验语料。用简单特征训练小型 pairwise ranker，再考虑 neural distillation。最后在独立查询和独立 qrels 上与 BM25 比较。

**如何评估：** 分开报告与教师排序的一致程度（teacher agreement）和真实相关性质量；另测 candidate Recall@k 与 reranking latency。更像老师不自动等于更相关。

**主要难点：** 大型搜索引擎返回的网页与固定 benchmark 不一定相同。数据对齐、教师结果收集与可复现性可能比训练模型更费时。

**适合谁：** 对 learning-to-rank 和 distillation 感兴趣，但前提是先证明 teacher-data plan 可行。

### Project #13：调整文档 ID 顺序（Document Reordering）

**老师给出的方向：** 研究现有 document reordering 方法，或提出新方法，观察压缩大小及查询速度。可以利用 embeddings 或 ANN graph structure。

**直观理解：** 倒排列表常常按 docID 排序，再存储相邻 ID 的差值（gaps）。如果相似文档的 ID 靠近，某些列表更容易压缩。ID 布局也可能影响 query processor 跳过计算的方式。

**建议实施范围：** 比较原始顺序、随机顺序，以及词法聚类或 embedding clustering 得到的顺序。条件允许时加入[课程链接的 KDD 方法](https://www.kdd.org/kdd2016/papers/files/rpp0883-dhulipalaAemb.pdf)。保持 posting codec 与 retrieval method 不变。

**如何评估：** 压缩后索引大小、bytes per posting、预处理时间、解码吞吐量和查询延迟。检查重映射前后文档分数和相关性结果一致，允许同分文档的 tie ordering 发生变化。

**主要难点：** 所有 docID 引用都需要正确 remap。压缩率提高不保证查询更快。

**适合谁：** 对数据布局和系统效率感兴趣。如果希望研究压缩，但不想开发 ML compressor，这个方向通常比 #11 更容易控制。

## 7. Project #14-#15：爬虫与重复检测

本节课程方向来自[选题页面 4](https://research.engineering.nyu.edu/~suel/cs6913/courseproj4.html)。

### Project #14：更快发现新网页（Discovering New Pages）

**老师给出的方向：** 研究发现新 URL 的策略，例如利用 sitemaps，或优先重访经常链接到新内容的页面，同时关注新内容是否有价值、是否重复。

**直观理解：** 重访一篇旧文章，是检查它有没有更新；重访新闻首页，则可能发现好几篇新文章。负责发现新页面的最佳重访策略，不一定与保持旧页面新鲜度的策略相同。

**建议实施范围：** 使用带时间戳的网页快照，或持续监控一组规模有限的网站。在固定请求预算下，比较 round-robin 重访、sitemap discovery，以及优先重访最近新链接产出较高页面的策略。区分“首次见到的 URL”和“真正新的内容”。

**如何评估：** Discovery delay、每次请求发现的新且有用的页面数量、重复率、域名覆盖率。说明使用哪个时间戳近似网页真实创建或可访问的时间。

**主要难点：** 静态 crawl 通常无法说明链接何时出现。做 temporal replay 时，调度决策不能偷看未来链接或未来标签。

**适合谁：** 对 crawling 与 scheduling 感兴趣，尤其是已有 temporal crawl data 的情况。确定选题前应先解决数据来源。

### Project #15：可扩展近重复检测（Scalable Near-Duplicate Detection）

**老师给出的方向：** 比较高效 near-duplicate detection 方法，例如 LSH、URL pattern heuristics 或组合方法，分析速度与重复覆盖率。

**直观理解：** Hash 很容易找出完全相同的页面，但修改几句话后 hash 就变了。近重复检测需要容忍小改动，同时避免 O(n²) 的两两比较。

**建议实施范围：** 用 word shingles 的 Jaccard similarity 定义重复程度。在小验证集上做 exhaustive comparison，再比较 MinHash + locality-sensitive hashing（LSH）候选生成，并加入 URL-based heuristic。对候选 pairs 使用同一种精确相似度进行复核。

**如何评估：** Pair precision / recall、候选 pair 减少比例、runtime、memory，以及随语料规模增长的变化。加入已知重复对和人工核对样本；只使用人工制造的小改动，结论会比较有限。

**主要难点：** 返回的 pairs 很准，不代表没有漏掉大量重复对。需要明确阈值并测 recall。如果比较 SimHash，应说明其原生相似度与 shingle Jaccard 不同。

**适合谁：** 想做算法与扩展性实验，且希望主要使用 CPU。问题和评价目标都比较清晰。参考[课程链接的 LSH 资料](http://ilpubs.stanford.edu:8090/445/1/2000-23.pdf)。

## 8. Project #16-#21：神经检索与近期研究

本节课程方向来自[选题页面 5](https://research.engineering.nyu.edu/~suel/cs6913/courseproj5.html)。

### Project #16：比较双编码器与交叉编码器（Bi-Encoders vs. Cross-Encoders）

**老师给出的方向：** 在 passage 或 document 数据上比较 transformer encoders，也可以训练模型或研究跨数据集泛化（domain transfer）。

**直观理解：** 常见的 dense bi-encoder 分别编码 query 和 document，因此文档向量可以预计算。Cross-encoder 把 query-document pair 一起输入模型，能直接建模两者交互，但每一对都要推理，通常用于有限候选集的 reranking。

**建议实施范围：** 使用预训练模型，比较两个 bi-encoder retrievers 与两个 cross-encoder rerankers。Cross-encoders 使用同一候选池，测试不同 candidate depths；有余力再增加另一个 domain。

**如何评估：** nDCG@10 或 MRR@10、candidate Recall@k、end-to-end latency、throughput、indexing cost。区分共同候选集上的 reranking quality 与整条 pipeline 的效果。

**主要难点：** Cross-encoder 无法找回候选池外的相关文档。Document truncation、batch size 和硬件也可能显著影响结论。

**适合谁：** 想研究 neural retrieval，且能够使用 GPU 推理。训练新 encoder 应视为范围更大的替代方案。

### Project #17：检索增强生成方法（RAG Methods）

**老师给出的方向：** 比较或提出 RAG 方法，也可以探索多步检索（multi-step retrieval）。网页提到 BRIGHT 和 TREC RAG 等 benchmark。

**直观理解：** 最终回答同时取决于检索到什么证据，以及模型如何使用证据。回答很流畅，仍可能缺少关键事实或含有无依据内容。

**建议实施范围：** 固定 generator、prompt 和 context budget，比较 BM25、dense、hybrid 或 reranked evidence。在一个范围明确的 query set 上完成基本对照后，再考虑 multi-step retrieval。

**如何评估：** Retrieval quality、回答正确性或信息覆盖、证据支持、引用质量、延迟、token 用量与模型成本。使用明确 rubric，并人工检查一部分自动评分。

**主要难点：** 可变模块太多，容易无法解释提升来自哪里。[BRIGHT](https://brightbenchmark.github.io/)主要评估 reasoning-intensive retrieval，单独使用它并不自动具备完整的回答生成评价。[TREC RAG](https://trec-rag.github.io/)提供检索与生成任务，但不同年份的数据和协议需要分别确认。

**适合谁：** 想做 LLM systems，并能把范围缩小到一个问题。Chatbot demo 可以作为展示，研究主体仍需要可控实验。

### Project #18：表示后处理（DIME / Rational Retrieval Acts）

**老师给出的方向：** 复现、比较或扩展通过调整 dense dimensions 或 sparse term impacts 来改善检索的方法。

**直观理解：** 对不同 query，同一个表示中的不同部分可能具有不同价值。DIME 研究 dense space 中与查询相关的维度选择；Rational Retrieval Acts 利用整个 collection 的信息调整稀疏词项权重。两者操作的表示空间不同。

**建议实施范围：** 先选择一个方法族。做 DIME，可以固定 embeddings，复现 PRF 版本，改变反馈深度和保留维度数量。做 Rational Retrieval Acts，则在一种 learned sparse retriever 上复现 reweighting，以未调整模型作为 baseline。

**如何评估：** 独立 development/test 设置下的检索质量、online latency、offline transformation cost，以及哪些 queries 退化。有条件再测试另一个 domain。

**主要难点：** 论文的数据假设不同。CoDIME 使用基于点击的隐式反馈（click-based implicit feedback），需要相应数据；DIME 家族也包含显式反馈和 LLM 版本。Dense coordinate mask 与 sparse term weighting 不能直接当作同一种操作。参考 [CoDIME 摘要](https://sigir2025.dei.unipd.it/detailed-program/paper?paper=fb7b9ffa5462084c5f4e7e85a093e6d7)、[DIME 后续研究摘要](https://iris.uniroma1.it/handle/11573/1775774)、[Rational Retrieval Acts 摘要](https://arxiv.org/abs/2505.03676)。

**适合谁：** 希望做 paper reproduction + 小幅扩展。阅读和环境搭建成本较高，但不一定需要训练大型模型。

### Project #19：研究 SPLADE（Adventures with SPLADE）

**老师给出的方向：** 写 SPLADE 文献综述、比较不同版本在各数据集的表现，或研究更快的 query processing。

**直观理解：** SPLADE 学习词表空间中的 sparse representation，可以给原文没有出现的相关词赋予权重。它把神经表示与 inverted index 结合。[官方仓库](https://github.com/naver/splade)提供 pretrained models、indexing、retrieval 和 evaluation 流程。

**建议实施范围：** 在一到两个数据集上比较两个预训练 SPLADE 版本与 BM25。分析 query/document sparsity、expansion terms、质量、索引大小和延迟。围绕一个问题组织实验，例如更强的扩展在跨领域时是否仍然有帮助。

**如何评估：** nDCG@10、Recall@k、每个表示的非零权重数量、index bytes、encoding time、search latency。把 query encoding 与 index traversal 分开计时。

**主要难点：** 不同模型在质量、稀疏度和计算量之间有不同权衡。向量稀疏不代表编码或检索一定很便宜。自行训练比直接使用 checkpoints 工作量大得多。

**适合谁：** 想连接 neural IR 与索引工程。如果主要贡献变成 pruning，可以按 #20 描述项目。

### Project #20：稀疏神经索引剪枝（Static Pruning for Sparse Neural Retrievers）

**老师给出的方向：** 重新研究 sparse neural pruning，探索固定质量下大小与速度的权衡，或通过选择性删除 postings 获得更高效的 SPLADE 方案。

**直观理解：** Learned expansion 会增加大量 term-document entries。有些能改善相关性，有些却主要增加存储与遍历工作。目标是识别并保留更有价值的部分。

**建议实施范围：** 固定一个预训练 SPLADE 索引，复现[2023 年剪枝研究](https://arxiv.org/abs/2304.12702)中的 document-oriented、term-oriented 或 global threshold baselines。再验证一个假设，例如原文词与扩展词采用不同 pruning budgets。比较整条 trade-off 曲线。

**如何评估：** 索引字节数、保留 postings 数量、平均/p95 延迟、nDCG@10、candidate Recall@k。宣称改进大小与速度权衡时，应比较相近质量水平。

**主要难点：** 已有 baseline 可能很强。课程链接的第二篇 [LADR](https://arxiv.org/abs/2307.16779)研究 lexical seeding 与 dense graph exploration，提供潜在 hybrid 思路，并不是另一篇静态剪枝算法论文。

**适合谁：** 对 learned sparse retrieval 的效率感兴趣，且能尽早拿到索引与可运行的 query engine。与 #1 有明显重叠。

### Project #21：学习图式 ANN 的停止条件（Learned ANN Termination）

**老师给出的方向：** 复现 learned termination，测试 Vamana、NSG 等图结构、扩展到 top-100，或设计新停止模型。

**直观理解：** 有的 query 很快就找到好邻居，有的需要更多探索。学习式控制器可以根据当前 search state 判断是否值得继续。Beam/search width 会影响探索量，具体终止逻辑取决于 ANN 实现。

**建议实施范围：** 先修改一种 ANN 实现以记录搜索过程。用训练 queries 收集 search-state features，并估计达到指定 exact-neighbor recall 所需工作量，训练小型 stopping model。用独立 queries 与 fixed-effort search 比较，之后再考虑其他图或 top-100。

**如何评估：** 相对精确邻居的 ANN Recall@k、distance computations、平均及尾部延迟、模型开销，以及未见 queries 上的稳定性。计时必须包括 controller inference。

**主要难点：** 许多高层 vector database APIs 不暴露 search loop。构造训练标签、集成停止决策、避免测试数据泄漏都需要底层工作。[论文的机构摘要](https://experts.illinois.edu/en/publications/improving-approximate-nearest-neighbor-search-through-learned-ada/)描述了使用 gradient-boosted decision trees 的自适应停止方法。

**适合谁：** 熟悉 ANN internals 与 ML，希望挑战较强研究性项目。最好已经具备可修改的底层实现。

## 9. 容易混淆的选题有什么区别

| 选题 | 关键区别 |
| --- | --- |
| #1 / #3 / #13 | #1 删除 postings；#3 降低分数精度；#13 改变 docID 排列。它们优化的是索引成本的不同部分。 |
| #1 / #20 | #1 更宽泛，覆盖 lexical 与 learned indexes；#20 专注 sparse neural models 和 learned expansion。一个小范围研究可能同时符合两者。 |
| #2 / #4 | #2 从多个主题 shards 中选择要搜的部分；#4 先搜第一层，再决定是否升级到后续层。 |
| #5 / #6 | #5 可比较 ANN 或融合独立 rankings；#6 用 lexical hits 决定 dense graph search 从哪里开始、向哪里扩展。 |
| #7 / #10 | #7 在 indexing 前改变 document representation；#10 在 query time 利用 feedback 改写 query。 |
| #8 / #17 | #8 为单个搜索结果生成或选择短片段；#17 根据检索到的证据生成回答。 |
| #9 / #15 | #9 找页面内部或网站间重复的组件；#15 找相似的整页 pairs。Boilerplate removal 可以作为 duplicate detection 的预处理。 |
| #11 / #13 | #11 学习新的压缩机制；#13 调整数据排列，让现有 codec 更容易压缩。 |
| #12 / #16 | #12 需要搜索引擎的排序作为 teacher；#16 比较 encoder 或 domain transfer，不必依赖该教师。 |
| #18 / #19 / #20 | #18 调整表示的维度或权重；#19 研究 SPLADE 模型族；#20 研究 learned sparse indexes 中哪些 postings 可以删除。 |
| #5 / #21 | #5 可以使用现成 ANN 配置接口；#21 在运行过程中用学习模型改变停止决策。 |

## 10. 建议优先考虑的方向

以下推荐以“范围可控、能完成有说服力的课程实验”为优先目标。目前没有确认你的硬件、组队情况、现成索引和具体兴趣，因此建议需要结合实际条件使用。

### 五个实用的起点

| 选题 | 为什么值得考虑 | 可落地的 research question | 首先确认什么 |
| --- | --- | --- | --- |
| **#3：Index Quantization** | 范围集中，存储与性能目标明确，不需要训练模型。 | 相近检索质量下，哪种 quantizer 的大小与延迟权衡最好？ | 能否获得 impact scores、实现紧凑存储并运行 query engine。 |
| **#10：Relevance Feedback** | Baseline 清晰，能够以较低成本做对照实验。 | 哪些 queries 从 feedback 中受益，简单规则能否减少 query drift？ | 带 qrels 的语料和可运行的 feedback 方法。 |
| **#15：Near-Duplicate Detection** | 算法问题清晰，可以观察规模增长带来的变化。 | 保留 duplicate-pair recall 时，MinHash/LSH 能减少多少 pair comparisons？ | 文本数据与可信的验证集合。 |
| **#5：ANN / Hybrid Retrieval** | 方向灵活，与 vector search 联系直接，容易缩小范围。 | 固定 latency budget 时，hybrid 是否优于两个单独组件？ | Embeddings，以及足够容纳目标索引的 RAM。 |
| **#16：Bi-Encoders / Cross-Encoders** | 可直接使用 pretrained models，比较质量与成本。 | 不同 domain 下，reranking depth 如何影响质量和总成本？ | 模型推理资源与固定候选 pipeline。 |

### 按想做的工作类型选择

| 你的目标 | 建议先看 |
| --- | --- |
| 索引底层、C++、性能优化 | #3、#13；有现成 index infrastructure 时再考虑 #1、#20。 |
| 基于已有 BM25 作业继续扩展 | #10；再根据系统接口考虑 #3、#7、#4。 |
| Dense embeddings 与 hybrid search | #5、#6、#16。 |
| 神经模型与 inverted index 结合 | #19、#20、#18。 |
| LLM systems | #17，或范围更集中的 #7、#8、#10 的 LLM 扩展。 |
| Crawling 与网页数据处理 | #9、#14、#15。 |
| 复现一篇论文，再加一个实验 | #6、#18、#20；满足底层实现条件时可考虑 #21。 |
| 文献综述（literature survey） | #7、#19 明确提供 survey 路线；#8 允许文献研究，但页面还提出实现与比较。 |

### 决定前先解决这些依赖

- **#11：** 先确认 compression baseline 和可行的 decoder 设计。
- **#12：** 先确认 teacher results 的来源，以及与实验语料的 document alignment。
- **#14：** 先确认 temporal snapshots，或是否有时间收集有意义的 discovery data。
- **#17：** 先固定一个实验和一套 answer evaluation，避免同时改变 retrieval、generation、prompt。
- **#21：** 先确认能否记录、修改 ANN search loop。

如果是单人、现成基础设施有限，我会先考察 **#3、#10、#15**。如果已有 embeddings 或 ANN pipeline，**#5** 很值得考虑；如果 GPU 推理方便，**#16** 是比较明确的 neural retrieval 实验。这些建议主要考虑准备成本和项目风险，不代表某个方向必然更容易得高分。

## 11. 数据、评估与选题说明准备

### 数据要匹配研究问题

| 数据来源 | 适合研究 | 选题时注意 |
| --- | --- | --- |
| 已有 homework data | 复用 indexing / retrieval infrastructure | 检查 queries 和 qrels 是否支持目标评估。 |
| [BEIR](https://github.com/beir-cellar/beir) | Retrieval quality、domain transfer | 包含多个规模、任务不同的数据集。SciFact、NFCorpus 可用于小规模试验，但小数据上的结果不能证明大规模效率。 |
| [MS MARCO](https://microsoft.github.io/msmarco/) | Passage/document retrieval、reranking | 记录具体 version、task、split 和 qrels。全量索引与神经编码成本可能较大。 |
| 老师提供的 web collections / indexes | 大规模索引与检索实验 | 写 proposal 前确认文件、标签、表示方式、存储需求及访问权限。 |
| 多站点 raw HTML | Boilerplate、snippet 研究 | 保留页面结构，并准备 content-labeling protocol。 |
| Temporal crawl snapshots | New-page discovery | 静态文本不能证明页面或链接何时出现。 |
| [BRIGHT](https://brightbenchmark.github.io/) | Reasoning-intensive retrieval | 主要是检索 benchmark，完整 RAG 研究还要补充 generation evaluation。 |
| [TREC RAG](https://trec-rag.github.io/) | Evidence retrieval、生成回答评价 | 明确 track year，并核实 corpus、可用 judgments 和 evaluation tools。 |

[BEIR 的 dataset 文档](https://github.com/beir-cellar/beir#beers-available-datasets)说明了 corpus、queries、qrels 的格式与数据可用性。本文核对了相关官方页面，但没有下载完整数据集、模型权重，也没有运行完整 pipeline。

### 指标要回答你的研究问题

| 指标（metric） | 能说明什么 |
| --- | --- |
| P@k / Precision@k | 前 k 个结果中有多少比例被标为相关。 |
| MRR@k / Mean Reciprocal Rank | 第一个相关结果出现得有多靠前，再对 queries 求平均。 |
| MAP / Mean Average Precision | 在指定评估约定下，相关文档在结果列表中的整体排序表现。 |
| nDCG@k / Normalized Discounted Cumulative Gain | 前 k 个结果的排序质量；有 graded relevance 时可利用相关性等级。 |
| 基于 qrels 的 Recall@k | 找回多少已知相关文档。若 judgments 不完整，对全部相关文档的结论也受限制。 |
| ANN Recall@k | 与固定 embedding similarity 下的 exact top-k neighbors 有多一致；与相关文档召回率是两种指标。 |
| 平均 / p95 latency | 典型查询开销与尾部延迟。 |
| Index bytes / peak RAM | 持久化存储与运行时峰值内存。 |
| Distance evaluations / postings processed | 实际做了多少工作，有助于解释硬件计时噪声。 |
| Duplicate-pair precision / recall | 近重复识别的准确程度与覆盖程度。 |
| Faithfulness / evidence coverage | 根据预先定义的 rubric，检查生成内容是否受证据支持、是否包含所需信息。 |

检索实验应保持不同 runs 的 document IDs 一致，使用相同 test queries，并在 development data 上调参。效率实验要报告硬件、线程、batch size、cache/warmup 和计时阶段。如果不把 preprocessing、encoding 或其他模型成本计入 online latency，需要单独报告。

### 把方向整理为一页 proposal

下面的结构覆盖课程说明要求的字段，并把实验设计具体化：

1. **题目与成员（title and participants）：** 写清具体方向和组员。
2. **研究问题（research question）：** 只保留一个可验证的问题，例如相近 nDCG@10 下能否降低延迟。
3. **基线（baseline）：** 与什么现有方法比较。
4. **方法（approach）：** 一项主要实现或改进，并区分必须完成的实验与可选扩展。
5. **数据（data）：** Corpus、queries、qrels、访问状态、预处理和规模。
6. **评估（evaluation）：** 质量与成本指标、调参方法、test split 和比较协议。
7. **交付物（deliverables）：** 可运行代码、可复现实验、图表与报告。

例如 #3 可以提出：在相同 bit budget 下，非线性 6-bit impact quantizer 是否比线性量化更能保留 ranking quality？然后同时测量压缩大小与查询延迟。这是待检验的 hypothesis，不能预先当作实验结论。

## 12. 论文资料与阅读范围

5 个课程选题页面已经完整阅读，本地项目说明也已阅读并核对页面。为了澄清近期方法，还检查了部分论文摘要和官方仓库文档。**本文是选题指南，不是对老师所链接全部论文的全文综述或实验复现。**

### 为解释选题而额外核对的来源

| 来源 | 核对内容与阅读程度 |
| --- | --- |
| [LADR, 2023](https://arxiv.org/abs/2307.16779) | Lexical seeds、dense neighbor exploration，以及 #5、#6、#20 的区别；已核对摘要。 |
| [Sparse neural pruning study, 2023](https://arxiv.org/abs/2304.12702) | 剪枝策略类别及其与 #1、#20 的关系；已核对摘要。 |
| [Document Expansion by Query Prediction, 2019](https://arxiv.org/abs/1904.08375) | 使用 query generation 扩展文档；已核对摘要。 |
| [Doc2Query--, 2023](https://arxiv.org/abs/2301.03266) | 在 indexing 前过滤有害扩展查询；已核对摘要。 |
| [SparTerm, 2020](https://arxiv.org/abs/2010.00768) | 学习词表权重与激活；已核对摘要。 |
| [CoDIME, SIGIR 2025](https://sigir2025.dei.unipd.it/detailed-program/paper?paper=fb7b9ffa5462084c5f4e7e85a093e6d7) | Click-based implicit feedback 与 pseudo-feedback 的区别；已核对官方会议摘要。 |
| [Unveiling DIME, 2025](https://iris.uniroma1.it/handle/11573/1775774) | DIME 变体、可复现性与泛化问题；已核对机构页面摘要。 |
| [Rational Retrieval Acts, 2025](https://arxiv.org/abs/2505.03676) | 利用 collection 信息调整 sparse weights；已核对摘要。 |
| [Learned Adaptive ANN Termination, 2020](https://experts.illinois.edu/en/publications/improving-approximate-nearest-neighbor-search-through-learned-ada/) | Runtime state、每个 query 的停止决策与学习设置；已核对机构摘要。 |
| [SPLADE 官方仓库](https://github.com/naver/splade) | Pretrained checkpoints、sparse representations、indexing、retrieval、已有 pruning code；已核对 README。 |
| [BEIR 官方仓库](https://github.com/beir-cellar/beir) | 数据选项、格式和评估支持；已核对 README。 |
| [MS MARCO](https://microsoft.github.io/msmarco/)、[BRIGHT](https://brightbenchmark.github.io/)、[TREC RAG](https://trec-rag.github.io/) | 数据集与任务定位；已核对官方项目页面。 |

### 课程提供的后续阅读链接

以下链接保留为后续阅读入口，本文没有完整审阅其全部方法：

- **#1 / #20：** [Pruning Storage-Speed Trade-offs, 2018](http://engineering.nyu.edu/~suel/papers/prunetrade-bd18.pdf)。
- **#1 / #3：** [PISA System Paper](http://engineering.nyu.edu/~suel/papers/pisa-ossirc19.pdf)。
- **#2：** [Selective Search Reference](https://dl.acm.org/doi/10.1145/2738035)。
- **#13：** [Document Reordering Reference](https://www.kdd.org/kdd2016/papers/files/rpp0883-dhulipalaAemb.pdf)。
- **#15：** [LSH / Similarity Search Reference](http://ilpubs.stanford.edu:8090/445/1/2000-23.pdf)。
- **#18：** [Original DIME](https://dl.acm.org/doi/10.1145/3626772.3657691)、[CoDIME](https://dl.acm.org/doi/10.1145/3726302.3729926)、[DIME Reproducibility and Generalization](https://dl.acm.org/doi/10.1145/3726302.3730318)。本次无法直接访问这些 ACM 页面；能够获取的机构或会议摘要已作为补充来源。
- **#21：** [Original Learned ANN Termination Paper](https://dl.acm.org/doi/10.1145/3318464.3380600)。ACM 页面无法直接访问，本次使用机构摘要核对。
