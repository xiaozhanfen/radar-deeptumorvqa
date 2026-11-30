# RADAR 在 DeepTumorVQA 上的评测

[English](README.md)

在 DeepTumorVQA v2 上评测混合流程。RADAR 从三维 CT 提取器官和异常证据，Qwen2.5-7B-Instruct 根据这些证据回答原题。

## 结果

| 作答模式 | 总体 | 识别 | 测量 | 视觉推理 | 医学推理 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 选择题 | **46.36%** | 67.62% | 33.96% | 38.97% | 52.65% |
| 自由回答 | **44.88%** | 70.10% | 65.92% | 37.50% | 11.45% |
| 题数 | 10,000 | 2,023 | 2,023 | 4,049 | 1,905 |

两种模式的响应和评分协议不同。[机器可读汇总](results.json)

## 评测协议

1. 在官方基准 CT 上运行 RADAR，将异常概率和器官统计量转换为文本证据。主结果使用预设阳性阈值 0.5。
2. 将原题和可用证据交给 Qwen2.5-7B-Instruct 作答。RADAR 成功处理 987/991 个体积。四个显存不足的体积对应 62 题，由文本模型在无视觉证据时作答，并全部保留在分母。
3. 分别对选择题和自由回答计分。原始覆盖审计记录 815 题获 RADAR 直接支持，3,100 题有器官派生的间接支持，6,085 题超出该适配器支持范围。阈值 0.10 属于使用测试集的事后敏感性分析。

本发布版提供汇总结果。数据和模型请从官方源获取，大文件走直连或合适的镜像。

## 复现从证据到答案的流程

安装 [DeepTumorVQA v2 评测包](https://github.com/Schuture/DeepTumorVQA/tree/1df7460db6b95a4fc550bf34d75571057e1d4c4b)，通过本地 vLLM 读取模型。将 `DTVQA_DATA` 指向官方数据目录、`QWEN_CHECKPOINT` 指向本地模型、`RADAR_CACHE` 指向用上游 RADAR 自行生成的逐扫描 JSON 目录。影像推理和分割阶段由上游流程单独运行。缓存字段为 `image_id`、异常名到概率的 `probs`、以及有数据时记录 `volume_mm3`、`mean_hu` 的器官统计 `organ_stats`。

```bash
python scripts/build_manifest.py --data-dir "$DTVQA_DATA" --split benchmark --out benchmark.jsonl
python scripts/cache_to_findings.py --cache "$RADAR_CACHE" --out findings --tau 0.5 --tau_lo 0.3 --topk 8
PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" \
RADAR_FINDINGS_DIR="$PWD/findings" RADAR_LLM_MODEL="$QWEN_CHECKPOINT" \
deeptumorvqa-eval --backend custom --custom-module radar_dtvqa_evaluator \
  --mode vqa --input 3d_volume --format mc --data-dir "$DTVQA_DATA" \
  --output predictions.json --label RADAR+Qwen2.5-7B-Instruct
```

自由回答模式使用 `--format freeform`，并设置 `RADAR_LLM_MAX_NEW_TOKENS=64`。病例缓存、证据和预测由复现步骤生成。

## 来源

- [RADAR 代码和许可](https://github.com/alibaba-damo-academy/damo-radar#license)和 [RADAR 模型卡](https://huggingface.co/radar-generalist/RADAR)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [DeepTumorVQA 论文](https://arxiv.org/abs/2605.09679)和 [DeepTumorVQA v2 数据及许可](https://huggingface.co/datasets/tumor-vqa/DeepTumorVQA_2.0#license)
