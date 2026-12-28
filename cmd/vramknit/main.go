package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/zhaizhoux/vramknit/internal/vram"
)

const version = "0.1.0"

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "plan":
		return runPlan(args[1:], stdout, stderr)
	case "list":
		return runList(stdout)
	case "demo":
		return runDemo(stdout, stderr)
	case "version", "-v", "--version":
		fmt.Fprintf(stdout, "vramknit v%s\n", version)
		return 0
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "vramknit: unknown command %q\n\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, `vramknit — Zero-Dependency GGUF Header Parser, GQA KV-Cache VRAM Calculator & Runtime Tuner

Usage:
  vramknit plan [flags]   Compute VRAM breakdown, GPU offload layers, tok/s & server commands
  vramknit list           List built-in model & GPU hardware presets
  vramknit demo           Compare 3 popular local-LLM hardware scenarios offline
  vramknit version        Print version

Plan flags:
  --model <preset>        Built-in model preset (e.g. qwen2.5-32b, llama-3.3-70b)
  --gguf <path>           Inspect real GGUF v2/v3 file header directly (overrides --model)
  --quant <Q>             Weight quant: FP16|BF16|FP8|Q8_0|Q6_K|Q5_K_M|Q4_K_M|INT4|Q3_K_M (default: Q4_K_M)
  --kv-quant <Q>          KV-cache quant: FP16|FP8|Q8_0|Q4_0 (default: FP16)
  --ctx <tokens>          Context window length per slot (default: 8192)
  --concurrency <N>       Parallel slots / batch size (default: 1)
  --gpu <preset>          GPU preset (e.g. rtx-4090, rtx-5090, a100-80g, h100-80g, m4-max-128g)
  --gpus <N>              Number of GPUs (default: 1)
  --vram <GB>             Custom VRAM GB per GPU override
  --format table|json     Output format (default: table)`)
}

func runPlan(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	fs.SetOutput(stderr)

	model := fs.String("model", "", "built-in model preset")
	ggufPath := fs.String("gguf", "", "path to GGUF v2/v3 file")
	quant := fs.String("quant", "Q4_K_M", "weight quantization")
	kvQuant := fs.String("kv-quant", "FP16", "KV cache quantization")
	ctxLen := fs.Int("ctx", 8192, "context length per slot")
	conc := fs.Int("concurrency", 1, "parallel request slots")
	gpu := fs.String("gpu", "rtx-4090", "GPU preset")
	gpuCount := fs.Int("gpus", 1, "number of GPUs")
	vramGB := fs.Float64("vram", 0, "custom VRAM GB per GPU")
	format := fs.String("format", "table", "table|json")

	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *model == "" && *ggufPath == "" {
		fmt.Fprintln(stderr, "vramknit plan: specify --model <preset> or --gguf <file>")
		return 2
	}

	rep, err := vram.Plan(vram.PlanOptions{
		ModelName:   *model,
		GGUFPath:    *ggufPath,
		Quant:       *quant,
		KVQuant:     *kvQuant,
		ContextLen:  *ctxLen,
		Concurrency: *conc,
		GPUName:     *gpu,
		GPUCount:    *gpuCount,
		VRAMGB:      *vramGB,
	})
	if err != nil {
		fmt.Fprintf(stderr, "vramknit: %v\n", err)
		return 2
	}
	if strings.EqualFold(*format, "json") {
		b, _ := vram.FormatJSON(rep)
		fmt.Fprintln(stdout, string(b))
		return 0
	}
	fmt.Fprint(stdout, vram.FormatTable(rep))
	return 0
}

func runList(stdout io.Writer) int {
	models, gpus := vram.SortedCatalogNames()
	fmt.Fprintln(stdout, "Built-in Models:", strings.Join(models, ", "))
	fmt.Fprintln(stdout, "Built-in GPUs  :", strings.Join(gpus, ", "))
	return 0
}

func runDemo(stdout, stderr io.Writer) int {
	scenarios := []vram.PlanOptions{
		{ModelName: "qwen2.5-coder-32b", Quant: "Q4_K_M", KVQuant: "Q8_0", ContextLen: 16384, Concurrency: 1, GPUName: "rtx-4090", GPUCount: 1},
		{ModelName: "llama-3.3-70b", Quant: "Q4_K_M", KVQuant: "FP16", ContextLen: 32768, Concurrency: 2, GPUName: "m3-max-64g", GPUCount: 1},
		{ModelName: "deepseek-r1-70b", Quant: "FP8", KVQuant: "FP8", ContextLen: 32768, Concurrency: 4, GPUName: "h100-80g", GPUCount: 2},
	}
	for i, opts := range scenarios {
		rep, err := vram.Plan(opts)
		if err != nil {
			fmt.Fprintf(stderr, "vramknit demo: %v\n", err)
			return 1
		}
		if i > 0 {
			fmt.Fprintln(stdout)
		}
		fmt.Fprint(stdout, vram.FormatTable(rep))
	}
	return 0
}
