# vramknit

> **下载 40GB 模型权重前先精准算清会不会 OOM：纯 Go 零依赖 GGUF v2/v3 二进制头解析、GQA KV-Cache 显存精算、GPU 带宽解码速度估算与 `llama-server` / `vLLM` / `Ollama` 一键启动命令生成器。**

本地部署 `Qwen2.5-32B`、`Llama-3.3-70B`、`DeepSeek-R1-70B` 时，长上下文与高并发槽位的 **KV-Cache 显存暴涨** 最容易触发 OOM。**`vramknit`** 可毫秒级直读本地 `.gguf` 文件头或使用内置 14 款主流模型 × 14 款 GPU / Apple Silicon 统一内存预设，直接给出精确显存拆分、可卸载 GPU 层数（`-ngl`）、最大安全上下文、解码速度（tok/s）与开箱即用启动参数。

## 快速开始

```bash
go install github.com/zhaizhoux/vramknit/cmd/vramknit@latest

# 运行 100% 离线三硬件场景对比演示
vramknit demo

# 规划单卡 RTX 4090 或直读本地 GGUF 文件头
vramknit plan --model qwen2.5-coder-32b --quant Q4_K_M --kv-quant Q8_0 --ctx 16384 --gpu rtx-4090
vramknit plan --gguf ./model.gguf --ctx 32768 --gpu rtx-5090
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
