package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestCLIVersionListDemoAndPlan(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := run([]string{"version"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "vramknit v") {
		t.Fatalf("version failed: %d %s %s", code, out.String(), errBuf.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"list"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "rtx-4090") {
		t.Fatalf("list failed: %d %s", code, out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"demo"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "llama-server") {
		t.Fatalf("demo failed: %d %s", code, errBuf.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"plan", "--model", "qwen2.5-32b", "--gpu", "rtx-4090", "--format", "json"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), `"FULL_GPU"`) {
		t.Fatalf("plan json failed: %d out=%s err=%s", code, out.String(), errBuf.String())
	}
}
