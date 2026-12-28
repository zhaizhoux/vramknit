package vram

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// ModelSpec defines architectural dimensions for VRAM & GQA KV-cache math.
type ModelSpec struct {
	Name          string  `json:"name"`
	ParamsBillion float64 `json:"params_billion"`
	Layers        int     `json:"layers"`
	Heads         int     `json:"heads"`
	KVHeads       int     `json:"kv_heads"`
	HeadDim       int     `json:"head_dim"`
	MaxCtx        int     `json:"max_ctx"`
	WeightFileGB  float64 `json:"weight_file_gb,omitempty"` // Set when parsed from GGUF
}

// GPUSpec defines hardware VRAM capacity and memory bandwidth.
type GPUSpec struct {
	Name       string  `json:"name"`
	VRAMGB     float64 `json:"vram_gb"`
	BandGBs    float64 `json:"bandwidth_gbs"`
	UnifiedMem bool    `json:"unified_memory,omitempty"`
}

// PlanOptions specifies target hardware, quantization, context, and concurrency.
type PlanOptions struct {
	ModelName   string
	GGUFPath    string
	Quant       string  // FP16, BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K, INT4
	KVQuant     string  // FP16, Q8_0, Q4_0
	ContextLen  int     // e.g. 8192, 32768, 131072
	Concurrency int     // parallel slots / batch size (default 1)
	GPUName     string  // built-in GPU preset
	VRAMGB      float64 // explicit VRAM per GPU override
	GPUCount    int     // number of GPUs (default 1)
	BandGBs     float64 // explicit bandwidth override
}

// PlanReport contains exact VRAM math, offload guidance, speed estimate, and runtime commands.
type PlanReport struct {
	Model            ModelSpec `json:"model"`
	Quant            string    `json:"quant"`
	KVQuant          string    `json:"kv_quant"`
	ContextLen       int       `json:"context_len"`
	Concurrency      int       `json:"concurrency"`
	GPU              GPUSpec   `json:"gpu"`
	GPUCount         int       `json:"gpu_count"`
	TotalVRAMGB      float64   `json:"total_vram_gb"`
	UsableVRAMGB     float64   `json:"usable_vram_gb"`
	WeightsGB        float64   `json:"weights_gb"`
	KVCacheGB        float64   `json:"kv_cache_gb"`
	OverheadGB       float64   `json:"overhead_gb"`
	TotalRequiredGB  float64   `json:"total_required_gb"`
	HeadroomGB       float64   `json:"headroom_gb"`
	Status           string    `json:"status"` // FULL_GPU, PARTIAL_OFFLOAD, OOM
	OffloadLayers    int       `json:"offload_layers"`
	MaxSafeCtx       int       `json:"max_safe_ctx"`
	EstDecodeTokSec  float64   `json:"est_decode_tok_sec"`
	LlamaServerCmd   string    `json:"llama_server_cmd"`
	VLLMServeCmd     string    `json:"vllm_serve_cmd"`
	OllamaModelfile  string    `json:"ollama_modelfile"`
	Recommendation   string    `json:"recommendation"`
	GGUFSourceLoaded bool      `json:"gguf_source_loaded,omitempty"`
}

var ModelCatalog = map[string]ModelSpec{
	"llama-3.1-8b":      {Name: "llama-3.1-8b", ParamsBillion: 8.03, Layers: 32, Heads: 32, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"llama-3.3-70b":     {Name: "llama-3.3-70b", ParamsBillion: 70.6, Layers: 80, Heads: 64, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"qwen2.5-7b":        {Name: "qwen2.5-7b", ParamsBillion: 7.6, Layers: 28, Heads: 28, KVHeads: 4, HeadDim: 128, MaxCtx: 131072},
	"qwen2.5-14b":       {Name: "qwen2.5-14b", ParamsBillion: 14.8, Layers: 48, Heads: 40, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"qwen2.5-32b":       {Name: "qwen2.5-32b", ParamsBillion: 32.8, Layers: 64, Heads: 40, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"qwen2.5-coder-32b": {Name: "qwen2.5-coder-32b", ParamsBillion: 32.8, Layers: 64, Heads: 40, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"qwen2.5-72b":       {Name: "qwen2.5-72b", ParamsBillion: 72.7, Layers: 80, Heads: 64, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"deepseek-r1-8b":    {Name: "deepseek-r1-8b", ParamsBillion: 8.03, Layers: 32, Heads: 32, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"deepseek-r1-32b":   {Name: "deepseek-r1-32b", ParamsBillion: 32.8, Layers: 64, Heads: 40, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"deepseek-r1-70b":   {Name: "deepseek-r1-70b", ParamsBillion: 70.6, Layers: 80, Heads: 64, KVHeads: 8, HeadDim: 128, MaxCtx: 131072},
	"gemma-3-12b":       {Name: "gemma-3-12b", ParamsBillion: 12.2, Layers: 48, Heads: 16, KVHeads: 8, HeadDim: 256, MaxCtx: 131072},
	"gemma-3-27b":       {Name: "gemma-3-27b", ParamsBillion: 27.4, Layers: 62, Heads: 32, KVHeads: 16, HeadDim: 128, MaxCtx: 131072},
	"mistral-small-24b": {Name: "mistral-small-24b", ParamsBillion: 24.0, Layers: 40, Heads: 32, KVHeads: 8, HeadDim: 128, MaxCtx: 32768},
	"phi-4-14b":         {Name: "phi-4-14b", ParamsBillion: 14.7, Layers: 40, Heads: 40, KVHeads: 10, HeadDim: 128, MaxCtx: 16384},
}

var GPUCatalog = map[string]GPUSpec{
	"rtx-3090":    {Name: "RTX 3090 24GB", VRAMGB: 24, BandGBs: 936},
	"rtx-4090":    {Name: "RTX 4090 24GB", VRAMGB: 24, BandGBs: 1008},
	"rtx-5090":    {Name: "RTX 5090 32GB", VRAMGB: 32, BandGBs: 1792},
	"l4":          {Name: "NVIDIA L4 24GB", VRAMGB: 24, BandGBs: 300},
	"l40s":        {Name: "NVIDIA L40S 48GB", VRAMGB: 48, BandGBs: 864},
	"a100-40g":    {Name: "NVIDIA A100 40GB", VRAMGB: 40, BandGBs: 1555},
	"a100-80g":    {Name: "NVIDIA A100 80GB", VRAMGB: 80, BandGBs: 2039},
	"h100-80g":    {Name: "NVIDIA H100 80GB", VRAMGB: 80, BandGBs: 3350},
	"h200-141g":   {Name: "NVIDIA H200 141GB", VRAMGB: 141, BandGBs: 4800},
	"m2-max-64g":  {Name: "Apple M2 Max 64GB", VRAMGB: 64, BandGBs: 400, UnifiedMem: true},
	"m3-max-64g":  {Name: "Apple M3 Max 64GB", VRAMGB: 64, BandGBs: 400, UnifiedMem: true},
	"m3-max-128g": {Name: "Apple M3 Max 128GB", VRAMGB: 128, BandGBs: 400, UnifiedMem: true},
	"m4-pro-48g":  {Name: "Apple M4 Pro 48GB", VRAMGB: 48, BandGBs: 273, UnifiedMem: true},
	"m4-max-128g": {Name: "Apple M4 Max 128GB", VRAMGB: 128, BandGBs: 546, UnifiedMem: true},
}

var quantBitsPerParam = map[string]float64{
	"FP16":   16.0,
	"BF16":   16.0,
	"Q8_0":   8.5,
	"FP8":    8.2,
	"Q6_K":   6.56,
	"Q5_K_M": 5.65,
	"Q4_K_M": 4.85,
	"INT4":   4.5,
	"AWQ":    4.5,
	"Q3_K_M": 3.89,
	"Q2_K":   2.96,
}

var kvBytesPerElem = map[string]float64{
	"FP16": 2.0,
	"BF16": 2.0,
	"Q8_0": 1.0625,
	"FP8":  1.0,
	"Q4_0": 0.5625,
}

// Plan computes exact VRAM breakdown, GPU offload layers, max safe context, speed estimate, and runtime commands.
func Plan(opts PlanOptions) (*PlanReport, error) {
	if opts.ContextLen <= 0 {
		opts.ContextLen = 8192
	}
	if opts.Concurrency <= 0 {
		opts.Concurrency = 1
	}
	if opts.GPUCount <= 0 {
		opts.GPUCount = 1
	}
	quant := strings.ToUpper(strings.TrimSpace(opts.Quant))
	if quant == "" {
		quant = "Q4_K_M"
	}
	bpp, ok := quantBitsPerParam[quant]
	if !ok {
		return nil, fmt.Errorf("unsupported quant %q (expected FP16|BF16|FP8|Q8_0|Q6_K|Q5_K_M|Q4_K_M|INT4|Q3_K_M|Q2_K)", quant)
	}
	kvq := strings.ToUpper(strings.TrimSpace(opts.KVQuant))
	if kvq == "" {
		kvq = "FP16"
	}
	kvBytes, ok := kvBytesPerElem[kvq]
	if !ok {
		return nil, fmt.Errorf("unsupported kv-quant %q (expected FP16|FP8|Q8_0|Q4_0)", kvq)
	}

	var spec ModelSpec
	ggufLoaded := false
	if opts.GGUFPath != "" {
		g, err := ParseGGUF(opts.GGUFPath)
		if err != nil {
			return nil, err
		}
		if g.Layers <= 0 || g.Heads <= 0 || g.EmbeddingLen <= 0 {
			return nil, fmt.Errorf("GGUF %s missing required architecture metadata (layers=%d heads=%d emb=%d)", opts.GGUFPath, g.Layers, g.Heads, g.EmbeddingLen)
		}
		name := g.Name
		if name == "" {
			name = g.Architecture
		}
		spec = ModelSpec{
			Name:         name,
			Layers:       g.Layers,
			Heads:        g.Heads,
			KVHeads:      g.KVHeads,
			HeadDim:      g.EmbeddingLen / g.Heads,
			MaxCtx:       g.ContextLength,
			WeightFileGB: float64(g.FileBytes) / (1024 * 1024 * 1024),
		}
		if spec.MaxCtx == 0 {
			spec.MaxCtx = 32768
		}
		ggufLoaded = true
	} else {
		key := strings.ToLower(strings.TrimSpace(opts.ModelName))
		m, found := ModelCatalog[key]
		if !found {
			return nil, fmt.Errorf("unknown model %q (run `vramknit list` to see built-in models or pass --gguf <file>)", opts.ModelName)
		}
		spec = m
	}

	var gpu GPUSpec
	if opts.GPUName != "" {
		g, found := GPUCatalog[strings.ToLower(strings.TrimSpace(opts.GPUName))]
		if !found {
			return nil, fmt.Errorf("unknown GPU %q (run `vramknit list` or pass --vram <GB>)", opts.GPUName)
		}
		gpu = g
	} else if opts.VRAMGB > 0 {
		bw := opts.BandGBs
		if bw <= 0 {
			bw = 900
		}
		gpu = GPUSpec{Name: fmt.Sprintf("Custom %.0fGB GPU", opts.VRAMGB), VRAMGB: opts.VRAMGB, BandGBs: bw}
	} else {
		gpu = GPUCatalog["rtx-4090"]
	}
	if opts.VRAMGB > 0 {
		gpu.VRAMGB = opts.VRAMGB
	}
	if opts.BandGBs > 0 {
		gpu.BandGBs = opts.BandGBs
	}

	// Exact weights GB
	weightsGB := spec.WeightFileGB
	if weightsGB <= 0 {
		weightsGB = (spec.ParamsBillion * 1e9 * (bpp / 8.0)) / (1024 * 1024 * 1024)
	}

	// Exact GQA KV-Cache GB: 2 (K+V) * layers * kv_heads * head_dim * ctx * concurrency * kvBytes
	kvBytesPerToken := 2.0 * float64(spec.Layers) * float64(spec.KVHeads) * float64(spec.HeadDim) * kvBytes
	kvGB := (kvBytesPerToken * float64(opts.ContextLen) * float64(opts.Concurrency)) / (1024 * 1024 * 1024)

	// Runtime/CUDA activation workspace buffer
	overheadGB := 0.8 + weightsGB*0.03
	if opts.GPUCount > 1 {
		overheadGB += 0.4 * float64(opts.GPUCount-1)
	}

	totalVRAM := gpu.VRAMGB * float64(opts.GPUCount)
	usableVRAM := totalVRAM * 0.94
	if gpu.UnifiedMem {
		// macOS Metal default wired limit (~75% of Unified Memory)
		usableVRAM = totalVRAM * 0.75
	}

	totalReq := weightsGB + kvGB + overheadGB
	headroom := usableVRAM - totalReq

	// Compute layer offload & max safe context
	status := "FULL_GPU"
	offloadLayers := spec.Layers
	if headroom < 0 {
		availForWeights := usableVRAM - kvGB - overheadGB
		if availForWeights <= 0 {
			status = "OOM"
			offloadLayers = 0
		} else {
			ratio := availForWeights / weightsGB
			offloadLayers = int(math.Floor(ratio * float64(spec.Layers)))
			if offloadLayers <= 0 {
				status = "OOM"
				offloadLayers = 0
			} else {
				status = "PARTIAL_OFFLOAD"
			}
		}
	}

	// Max safe context per slot if full weights on GPU
	maxSafeCtx := 0
	availForKV := usableVRAM - weightsGB - overheadGB
	if availForKV > 0 && kvBytesPerToken > 0 {
		maxSafeCtx = int((availForKV * 1024 * 1024 * 1024) / (kvBytesPerToken * float64(opts.Concurrency)))
		if spec.MaxCtx > 0 && maxSafeCtx > spec.MaxCtx {
			maxSafeCtx = spec.MaxCtx
		}
	}

	// Decode throughput estimate (memory-bandwidth bound at ~72% real utilization; multi-GPU scaling 0.85)
	effBW := gpu.BandGBs * 0.72
	if opts.GPUCount > 1 {
		effBW *= float64(opts.GPUCount) * 0.85
	}
	estTokSec := 0.0
	if weightsGB > 0 {
		if status == "FULL_GPU" {
			estTokSec = effBW / (weightsGB + kvGB*0.25)
		} else if status == "PARTIAL_OFFLOAD" && spec.Layers > 0 {
			// CPU RAM bandwidth penalty (~60 GB/s DDR5) for offloaded layers
			gpuFrac := float64(offloadLayers) / float64(spec.Layers)
			cpuFrac := 1.0 - gpuFrac
			timePerTok := (weightsGB*gpuFrac)/effBW + (weightsGB*cpuFrac)/55.0
			if timePerTok > 0 {
				estTokSec = 1.0 / timePerTok
			}
		}
	}

	// Generate copy-paste server commands
	kvFlagLlama := ""
	if kvq == "Q8_0" {
		kvFlagLlama = " -ctk q8_0 -ctv q8_0"
	} else if kvq == "Q4_0" {
		kvFlagLlama = " -ctk q4_0 -ctv q4_0"
	}
	modelRef := spec.Name + "-" + quant + ".gguf"
	if opts.GGUFPath != "" {
		modelRef = opts.GGUFPath
	}
	llamaCmd := fmt.Sprintf("llama-server -m %s -c %d -np %d -ngl %d%s --flash-attn",
		modelRef, opts.ContextLen*opts.Concurrency, opts.Concurrency, offloadLayers, kvFlagLlama)

	vllmKV := ""
	if kvq == "FP8" || kvq == "Q8_0" {
		vllmKV = " --kv-cache-dtype fp8"
	}
	vllmCmd := fmt.Sprintf("vllm serve %s --tensor-parallel-size %d --max-model-len %d --max-num-seqs %d --gpu-memory-utilization 0.92%s",
		spec.Name, opts.GPUCount, opts.ContextLen, opts.Concurrency, vllmKV)

	ollamaMF := fmt.Sprintf("FROM %s\nPARAMETER num_ctx %d\nPARAMETER num_gpu %d",
		spec.Name, opts.ContextLen, offloadLayers)

	rec := fmt.Sprintf("Fits cleanly on %dx %s with %.2f GB headroom (~%.1f tok/s decode).", opts.GPUCount, gpu.Name, headroom, estTokSec)
	if status == "PARTIAL_OFFLOAD" {
		rec = fmt.Sprintf("Exceeds VRAM by %.2f GB. Offload %d/%d layers to GPU (~%.1f tok/s) or quantize KV cache to Q8_0 / lower quant.", -headroom, offloadLayers, spec.Layers, estTokSec)
	} else if status == "OOM" {
		rec = fmt.Sprintf("Exceeds VRAM by %.2f GB (KV cache alone is %.2f GB). Lower --ctx / --concurrency, enable --kv-quant q8_0, or add GPUs.", -headroom, kvGB)
	}

	return &PlanReport{
		Model:            spec,
		Quant:            quant,
		KVQuant:          kvq,
		ContextLen:       opts.ContextLen,
		Concurrency:      opts.Concurrency,
		GPU:              gpu,
		GPUCount:         opts.GPUCount,
		TotalVRAMGB:      round2(totalVRAM),
		UsableVRAMGB:     round2(usableVRAM),
		WeightsGB:        round2(weightsGB),
		KVCacheGB:        round2(kvGB),
		OverheadGB:       round2(overheadGB),
		TotalRequiredGB:  round2(totalReq),
		HeadroomGB:       round2(headroom),
		Status:           status,
		OffloadLayers:    offloadLayers,
		MaxSafeCtx:       maxSafeCtx,
		EstDecodeTokSec:  round1(estTokSec),
		LlamaServerCmd:   llamaCmd,
		VLLMServeCmd:     vllmCmd,
		OllamaModelfile:  ollamaMF,
		Recommendation:   rec,
		GGUFSourceLoaded: ggufLoaded,
	}, nil
}

// SortedCatalogNames returns sorted model & GPU preset keys.
func SortedCatalogNames() (models []string, gpus []string) {
	for k := range ModelCatalog {
		models = append(models, k)
	}
	for k := range GPUCatalog {
		gpus = append(gpus, k)
	}
	sort.Strings(models)
	sort.Strings(gpus)
	return models, gpus
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }
func round2(v float64) float64 { return math.Round(v*100) / 100 }
