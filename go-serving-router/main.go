package main

import (
	"encoding/json"
	"fmt"
	"os"
)

type CombinedBench struct {
	RoundRobin   RouterBenchResult `json:"http_round_robin_measured"`
	KVAware      RouterBenchResult `json:"http_kv_aware_measured"`
	Speculative  SpecBenchResult   `json:"speculative_measured"`
	Crossover    []CrossoverPoint  `json:"disagg_crossover_analytical"`
	KVRatioFP8   float64           `json:"kv_compression_fp8_vs_fp16"`
	KVRatioNVFP4 float64           `json:"kv_compression_nvfp4_vs_fp16"`
}

func main() {
	rr := RunHTTPBench("round_robin", 400, 8)
	kv := RunHTTPBench("kv_aware", 400, 8)
	spec := RunSpeculativeBenchmark(200_000)
	b16 := KVBytesPerTokenPerLayer(KVFP16, 8, 128)
	b8 := KVBytesPerTokenPerLayer(KVFP8, 8, 128)
	b4 := KVBytesPerTokenPerLayer(KVNVFP4, 8, 128)

	out := CombinedBench{
		RoundRobin:   rr,
		KVAware:      kv,
		Speculative:  spec,
		Crossover:    ComputeDisaggCrossover(),
		KVRatioFP8:   b16 / b8,
		KVRatioNVFP4: b16 / b4,
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(out); err != nil {
		fmt.Fprintf(os.Stderr, "encode error: %v\n", err)
		os.Exit(1)
	}
}
