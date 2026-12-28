package vram

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// GGUFInfo holds parsed architecture metadata from a GGUF v2/v3 binary header.
type GGUFInfo struct {
	Path          string
	FileBytes     int64
	Version       uint32
	TensorCount   uint64
	Architecture  string
	Name          string
	Layers        int
	Heads         int
	KVHeads       int
	EmbeddingLen  int
	ContextLength int
	FileType      uint32
}

// ParseGGUF reads only the header metadata KV pairs of a GGUF v2/v3 file (never loads weights).
func ParseGGUF(path string) (*GGUFInfo, error) {
	infoStat, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("stat gguf: %w", err)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open gguf: %w", err)
	}
	defer f.Close()

	r := bufio.NewReaderSize(f, 64*1024)
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return nil, fmt.Errorf("read magic: %w", err)
	}
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("not a GGUF file (magic=%q)", string(magic[:]))
	}

	var version uint32
	var tensorCount, kvCount uint64
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("unsupported GGUF version %d (expected 2 or 3)", version)
	}
	if err := binary.Read(r, binary.LittleEndian, &tensorCount); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &kvCount); err != nil {
		return nil, err
	}
	if kvCount > 100000 {
		return nil, fmt.Errorf("suspiciously large GGUF metadata count: %d", kvCount)
	}

	meta := make(map[string]any)
	for i := uint64(0); i < kvCount; i++ {
		k, err := readGGUFString(r)
		if err != nil {
			return nil, fmt.Errorf("read kv[%d] key: %w", i, err)
		}
		var vtype uint32
		if err := binary.Read(r, binary.LittleEndian, &vtype); err != nil {
			return nil, fmt.Errorf("read kv[%d] type: %w", i, err)
		}
		val, err := readGGUFValue(r, vtype)
		if err != nil {
			return nil, fmt.Errorf("read kv[%d] (%s): %w", i, k, err)
		}
		meta[k] = val
	}

	out := &GGUFInfo{
		Path:        path,
		FileBytes:   infoStat.Size(),
		Version:     version,
		TensorCount: tensorCount,
	}
	if s, ok := meta["general.architecture"].(string); ok {
		out.Architecture = s
	}
	if s, ok := meta["general.name"].(string); ok {
		out.Name = s
	}
	if v, ok := toInt(meta["general.file_type"]); ok {
		out.FileType = uint32(v)
	}
	arch := out.Architecture
	if arch == "" {
		arch = "llama"
	}
	if v, ok := toInt(meta[arch+".block_count"]); ok {
		out.Layers = v
	}
	if v, ok := toInt(meta[arch+".attention.head_count"]); ok {
		out.Heads = v
	}
	if v, ok := toInt(meta[arch+".attention.head_count_kv"]); ok {
		out.KVHeads = v
	} else {
		out.KVHeads = out.Heads
	}
	if v, ok := toInt(meta[arch+".embedding_length"]); ok {
		out.EmbeddingLen = v
	}
	if v, ok := toInt(meta[arch+".context_length"]); ok {
		out.ContextLength = v
	}
	return out, nil
}

func readGGUFString(r *bufio.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 16*1024*1024 {
		return "", fmt.Errorf("gguf string too large: %d", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func readGGUFValue(r *bufio.Reader, vtype uint32) (any, error) {
	switch vtype {
	case 0: // UINT8
		var v uint8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 1: // INT8
		var v int8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 2: // UINT16
		var v uint16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 3: // INT16
		var v int16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 4: // UINT32
		var v uint32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 5: // INT32
		var v int32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 6: // FLOAT32
		var v float32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 7: // BOOL
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v != 0, err
	case 8: // STRING
		return readGGUFString(r)
	case 9: // ARRAY (skip/consume elements without allocating huge tokenizer tables)
		var elemType uint32
		var elemCount uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &elemCount); err != nil {
			return nil, err
		}
		for i := uint64(0); i < elemCount; i++ {
			if _, err := readGGUFValue(r, elemType); err != nil {
				return nil, err
			}
		}
		return fmt.Sprintf("[array:%d]", elemCount), nil
	case 10: // UINT64
		var v uint64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 11: // INT64
		var v int64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 12: // FLOAT64
		var v float64
		return v, binary.Read(r, binary.LittleEndian, &v)
	default:
		return nil, fmt.Errorf("unknown GGUF value type %d", vtype)
	}
}

func toInt(v any) (int, bool) {
	switch x := v.(type) {
	case uint8:
		return int(x), true
	case int8:
		return int(x), true
	case uint16:
		return int(x), true
	case int16:
		return int(x), true
	case uint32:
		return int(x), true
	case int32:
		return int(x), true
	case uint64:
		return int(x), true
	case int64:
		return int(x), true
	default:
		return 0, false
	}
}
