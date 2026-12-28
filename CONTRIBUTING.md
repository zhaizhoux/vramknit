# Contributing to vramknit

Contributions are welcome! Please follow these guidelines:

1. Keep `go.mod` strictly zero-dependency (Go 1.22+ standard library only).
2. Format code with `gofmt -w .` and verify `go vet ./...`.
3. Add or update unit tests and verify `go test -count=1 -race -cover ./...` and `./scripts/smoke.sh` pass cleanly.
4. Keep PRs focused, minimal, and easy to review.
