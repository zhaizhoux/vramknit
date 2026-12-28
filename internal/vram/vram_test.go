package vram

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPlanCatalogModelsFullPartialAndOOM(t *testing.T) {
	// 1. Qwen2.5-32B Q4_K_M on RTX 4090 24GB @ 8K ctx -> FULL_GPU
	r1, err := Plan(PlanOptions{
		ModelName:   "qwen2.5-32b",
		Quant:       "Q4_K_M",
		KVQuant:     "Q8_0",
		ContextLen:  8192,
		Concurrency: 1,
		GPUName:     "rtx-4090",
	})
	if err != nil {
		t.Fatalf("Plan r1 failed: %v", err)
	}
	if r1.Status != "FULL_GPU" || r1.OffloadLayers != 64 || r1.EstDecodeTokSec <= 25 {
		t.Fatalf("expected FULL_GPU for qwen2.5-32b Q4_K_M on 4090, got %+v", r1)
	}
	if !strings.Contains(r1.LlamaServerCmd, "-ctk q8_0") {
		t.Fatalf("expected Q8_0 kv flags in llama command: %s", r1.LlamaServerCmd)
	}

	// 2. Llama-3.3-70B Q4_K_M on RTX 4090 24GB -> PARTIAL_OFFLOAD
	r2, err := Plan(PlanOptions{
		ModelName:   "llama-3.3-70b",
		Quant:       "Q4_K_M",
		ContextLen:  8192,
		Concurrency: 1,
		GPUName:     "rtx-4090",
	})
	if err != nil {
		t.Fatalf("Plan r2 failed: %v", err)
	}
	if r2.Status != "PARTIAL_OFFLOAD" || r2.OffloadLayers <= 0 || r2.OffloadLayers >= 80 {
		t.Fatalf("expected PARTIAL_OFFLOAD, got %+v", r2)
	}

	// 3. Llama-3.3-70B FP8 on 2x H100 80GB @ 32K ctx x 4 slots -> FULL_GPU with huge headroom
	r3, err := Plan(PlanOptions{
		ModelName:   "llama-3.3-70b",
		Quant:       "FP8",
		KVQuant:     "FP8",
		ContextLen:  32768,
		Concurrency: 4,
		GPUName:     "h100-80g",
		GPUCount:    2,
	})
	if err != nil {
		t.Fatalf("Plan r3 failed: %v", err)
	}
	if r3.Status != "FULL_GPU" || !strings.Contains(r3.VLLMServeCmd, "--tensor-parallel-size 2") {
		t.Fatalf("expected 2x H100 FP8 FULL_GPU, got %+v", r3)
	}

	// 4. Apple M3 Max Unified Memory (75% wired limit)
	r4, err := Plan(PlanOptions{
		ModelName:  "qwen2.5-coder-32b",
		Quant:      "Q6_K",
		ContextLen: 16384,
		GPUName:    "m3-max-64g",
	})
	if err != nil || r4.UsableVRAMGB != 48.0 {
		t.Fatalf("expected 48.0 GB usable on M3 Max 64GB, got err=%v rep=%+v", err, r4)
	}

	// Renderers
	if !strings.Contains(FormatTable(r1), "Copy-Paste Launch Commands") {
		t.Fatalf("unexpected table output")
	}
	if js, err := FormatJSON(r1); err != nil || !json.Valid(js) {
		t.Fatalf("FormatJSON failed: %v", err)
	}
	models, gpus := SortedCatalogNames()
	if len(models) < 10 || len(gpus) < 10 {
		t.Fatalf("expected rich catalogs, got %d models / %d gpus", len(models), len(gpus))
	}
}

func TestParseRealBinaryGGUFv3Header(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny-qwen3.gguf")
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))  // version 3
	_ = binary.Write(&buf, binary.LittleEndian, uint64(42)) // tensor count
	_ = binary.Write(&buf, binary.LittleEndian, uint64(7))  // kv count

	writeKVStr := func(k, v string) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(k)))
		buf.WriteString(k)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(8)) // STRING
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(v)))
		buf.WriteString(v)
	}
	writeKVU32 := func(k string, v uint32) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(k)))
		buf.WriteString(k)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(4)) // UINT32
		_ = binary.Write(&buf, binary.LittleEndian, v)
	}
	writeKVStr("general.architecture", "qwen2")
	writeKVStr("general.name", "Qwen2.5-32B-Custom")
	writeKVU32("qwen2.block_count", 64)
	writeKVU32("qwen2.attention.head_count", 40)
	writeKVU32("qwen2.attention.head_count_kv", 8)
	writeKVU32("qwen2.embedding_length", 5120)
	writeKVU32("qwen2.context_length", 131072)

	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}

	g, err := ParseGGUF(path)
	if err != nil {
		t.Fatalf("ParseGGUF failed: %v", err)
	}
	if g.Architecture != "qwen2" || g.Layers != 64 || g.Heads != 40 || g.KVHeads != 8 || g.EmbeddingLen != 5120 {
		t.Fatalf("unexpected GGUF parsed info: %+v", g)
	}

	rep, err := Plan(PlanOptions{GGUFPath: path, ContextLen: 32768, GPUName: "rtx-4090"})
	if err != nil || !rep.GGUFSourceLoaded || rep.Model.HeadDim != 128 {
		t.Fatalf("Plan from GGUF failed: err=%v rep=%+v", err, rep)
	}
}
