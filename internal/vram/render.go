package vram

import (
	"encoding/json"
	"fmt"
	"strings"
)

// FormatTable renders a crisp terminal VRAM & runtime command card.
func FormatTable(r *PlanReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "vramknit — Local LLM VRAM, GQA KV-Cache & Runtime Tuner\n")
	fmt.Fprintf(&b, "============================================================\n")
	fmt.Fprintf(&b, "Model          : %s (%d layers, %d Q-heads, %d KV-heads, dim=%d)\n",
		r.Model.Name, r.Model.Layers, r.Model.Heads, r.Model.KVHeads, r.Model.HeadDim)
	fmt.Fprintf(&b, "Config         : quant=%s | kv=%s | ctx=%d | slots=%d\n",
		r.Quant, r.KVQuant, r.ContextLen, r.Concurrency)
	fmt.Fprintf(&b, "Hardware       : %dx %s (%.1f GB total, %.1f GB usable)\n",
		r.GPUCount, r.GPU.Name, r.TotalVRAMGB, r.UsableVRAMGB)
	fmt.Fprintf(&b, "Fit Verdict    : %s  (GPU layers: %d/%d | Est. decode: %.1f tok/s)\n",
		r.Status, r.OffloadLayers, r.Model.Layers, r.EstDecodeTokSec)

	b.WriteString("\nMemory Breakdown\n------------------------------------------------------------\n")
	fmt.Fprintf(&b, "  Model Weights    : %6.2f GB\n", r.WeightsGB)
	fmt.Fprintf(&b, "  GQA KV-Cache     : %6.2f GB\n", r.KVCacheGB)
	fmt.Fprintf(&b, "  CUDA/Act Buffer  : %6.2f GB\n", r.OverheadGB)
	fmt.Fprintf(&b, "  Total Required   : %6.2f GB  (Headroom: %+.2f GB | Max safe ctx: %d)\n",
		r.TotalRequiredGB, r.HeadroomGB, r.MaxSafeCtx)

	fmt.Fprintf(&b, "\nRecommendation : %s\n", r.Recommendation)

	b.WriteString("\nCopy-Paste Launch Commands\n------------------------------------------------------------\n")
	fmt.Fprintf(&b, "  llama.cpp : %s\n", r.LlamaServerCmd)
	fmt.Fprintf(&b, "  vLLM      : %s\n", r.VLLMServeCmd)
	fmt.Fprintf(&b, "  Ollama    : %s\n", strings.ReplaceAll(r.OllamaModelfile, "\n", " ; "))
	return b.String()
}

// FormatJSON marshals a PlanReport to indented JSON.
func FormatJSON(r *PlanReport) ([]byte, error) {
	return json.MarshalIndent(r, "", "  ")
}
