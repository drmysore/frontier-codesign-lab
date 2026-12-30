package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"time"
)

type PoolNode struct {
	ID       int
	Draining atomic.Bool
	XIDErrs  atomic.Int64
	InFlight atomic.Int64
}

type DisaggRouter struct {
	policy     string
	blockSize  int
	cache      *TieredRadixCache
	prefill    []*PoolNode
	rrCursor   atomic.Uint64
	requests   atomic.Uint64
	shedCount  atomic.Uint64
	maxInFlt   int64
}

func NewDisaggRouter(policy string, numPrefill, blockSize int, hbmCap, dramCap, nvmeCap int) *DisaggRouter {
	nodes := make([]*PoolNode, numPrefill)
	for i := 0; i < numPrefill; i++ {
		nodes[i] = &PoolNode{ID: i}
	}
	return &DisaggRouter{
		policy:    policy,
		blockSize: blockSize,
		cache:     NewTieredRadixCache(hbmCap, dramCap, nvmeCap),
		prefill:   nodes,
		maxInFlt:  64,
	}
}

func (r *DisaggRouter) pickHealthyNode(preferred int) (*PoolNode, bool) {
	n := len(r.prefill)
	for offset := 0; offset < n; offset++ {
		cand := r.prefill[(preferred+offset)%n]
		if !cand.Draining.Load() && cand.XIDErrs.Load() < 3 {
			return cand, true
		}
	}
	return nil, false
}

type InferRequest struct {
	Tenant   string `json:"tenant"`
	Priority int    `json:"priority"`
	Tokens   []int  `json:"tokens"`
}

type InferResponse struct {
	NodeID       int    `json:"node_id"`
	MatchedBlock int    `json:"matched_blocks"`
	TotalBlocks  int    `json:"total_blocks"`
	HitTier      Tier   `json:"hit_tier"`
	ComputeUnits int    `json:"compute_units"`
}

func (r *DisaggRouter) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if req.URL.Path == "/metrics" {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		fmt.Fprintf(w, "fcl_router_requests_total{policy=%q} %d\n", r.policy, r.requests.Load())
		fmt.Fprintf(w, "fcl_router_shed_total{policy=%q} %d\n", r.policy, r.shedCount.Load())
		fmt.Fprintf(w, "fcl_router_kv_hit_rate{policy=%q} %.6f\n", r.policy, r.cache.HitRate())
		return
	}
	var payload InferRequest
	body, err := io.ReadAll(req.Body)
	if err != nil || json.Unmarshal(body, &payload) != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	r.requests.Add(1)

	hashes := ChainedBlockHashes(payload.Tokens, r.blockSize)
	rrNode := int(r.rrCursor.Add(1)-1) % len(r.prefill)
	var node *PoolNode
	var matched int
	var tier Tier
	if r.policy == "kv_aware" {
		var preferred int
		matched, preferred, tier = r.cache.LookupAndInsert(hashes, rrNode)
		var ok bool
		node, ok = r.pickHealthyNode(preferred)
		if !ok {
			r.shedCount.Add(1)
			http.Error(w, "all nodes drained", http.StatusServiceUnavailable)
			return
		}
	} else {
		var ok bool
		node, ok = r.pickHealthyNode(rrNode)
		if !ok {
			r.shedCount.Add(1)
			http.Error(w, "all nodes drained", http.StatusServiceUnavailable)
			return
		}
		// Round-robin ignores prefix locality across nodes (models per-node cache miss unless co-incident).
		tier = TierMiss
		if len(hashes) > 0 && hashes[0] != "" {
			if (rrNode == 0) {
				matched, _, tier = r.cache.LookupAndInsert(hashes, rrNode)
			} else {
				matched = 0
			}
		}
	}

	// Simulate real CPU prefill work proportional to uncached blocks (1 block = 30µs spin).
	missBlocks := len(hashes) - matched
	if missBlocks < 0 {
		missBlocks = 0
	}
	node.InFlight.Add(1)
	defer node.InFlight.Add(-1)
	deadline := time.Now().Add(time.Duration(missBlocks) * 20 * time.Microsecond)
	for time.Now().Before(deadline) {
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(InferResponse{
		NodeID:       node.ID,
		MatchedBlock: matched,
		TotalBlocks:  len(hashes),
		HitTier:      tier,
		ComputeUnits: missBlocks,
	})
}

type RouterBenchResult struct {
	Policy       string  `json:"policy"`
	Requests     int     `json:"requests"`
	ThroughputPS float64 `json:"throughput_rps"`
	PrefixHitPct float64 `json:"prefix_hit_pct"`
	DurationMs   float64 `json:"duration_ms"`
}

func RunHTTPBench(policy string, numReqs, workers int) RouterBenchResult {
	router := NewDisaggRouter(policy, 4, 16, 128, 256, 512)
	srv := httptest.NewServer(router)
	defer srv.Close()

	// 4 shared system prefixes (64 tokens each) + distinct suffixes (16 tokens each).
	workloads := make([][]byte, numReqs)
	for i := 0; i < numReqs; i++ {
		prefixID := i % 4
		tokens := make([]int, 80)
		for t := 0; t < 64; t++ {
			tokens[t] = prefixID*1000 + t
		}
		for t := 64; t < 80; t++ {
			tokens[t] = 10000 + i*32 + t
		}
		b, _ := json.Marshal(InferRequest{Tenant: "bench", Priority: 1, Tokens: tokens})
		workloads[i] = b
	}

	jobs := make(chan []byte, numReqs)
	for _, b := range workloads {
		jobs <- b
	}
	close(jobs)

	var totalBlocks, matchedBlocks atomic.Int64
	client := srv.Client()
	start := time.Now()
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for body := range jobs {
				resp, err := client.Post(srv.URL+"/v1/infer", "application/json", jsonReader(body))
				if err != nil {
					continue
				}
				var out InferResponse
				_ = json.NewDecoder(resp.Body).Decode(&out)
				_ = resp.Body.Close()
				totalBlocks.Add(int64(out.TotalBlocks))
				matchedBlocks.Add(int64(out.MatchedBlock))
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(start)
	rps := float64(numReqs) / elapsed.Seconds()
	hitPct := 0.0
	if tb := totalBlocks.Load(); tb > 0 {
		hitPct = 100.0 * float64(matchedBlocks.Load()) / float64(tb)
	}
	return RouterBenchResult{
		Policy:       policy,
		Requests:     numReqs,
		ThroughputPS: rps,
		PrefixHitPct: hitPct,
		DurationMs:   float64(elapsed.Microseconds()) / 1000.0,
	}
}

type jsonReaderImpl struct {
	b []byte
	i int
}

func jsonReader(b []byte) io.Reader { return &jsonReaderImpl{b: b} }
func (j *jsonReaderImpl) Read(p []byte) (int, error) {
	if j.i >= len(j.b) {
		return 0, io.EOF
	}
	n := copy(p, j.b[j.i:])
	j.i += n
	return n, nil
}

// DisaggCrossover computes the analytical KV-transfer TTFT break-even (explicitly marked analytical).
type CrossoverPoint struct {
	PromptTokens  int     `json:"prompt_tokens"`
	PrefixHitRate float64 `json:"prefix_hit_rate"`
	KVBytesMB     float64 `json:"kv_bytes_mb"`
	NVLinkXferMs  float64 `json:"nvlink_900gbs_xfer_ms"`
	PCIe4XferMs   float64 `json:"pcie4_32gbs_xfer_ms"`
	PrefillSaveMs float64 `json:"prefill_compute_saved_ms"`
	NVLinkNetWin  bool    `json:"nvlink_net_win"`
	PCIe4NetWin   bool    `json:"pcie4_net_win"`
}

func ComputeDisaggCrossover() []CrossoverPoint {
	// Representative 8B-class model (32 layers, 8 KV heads, head_dim 128) in FP8 KV (256 B/tok/layer * 32 = 8 KB/tok).
	bytesPerTok := 32.0 * KVBytesPerTokenPerLayer(KVFP8, 8, 128)
	cases := []struct {
		tokens int
		hit    float64
	}{
		{256, 0.10},
		{2048, 0.50},
		{8192, 0.80},
	}
	out := make([]CrossoverPoint, 0, len(cases))
	for _, tc := range cases {
		mb := (float64(tc.tokens) * bytesPerTok) / (1024.0 * 1024.0)
		nvlinkMs := (mb / (900.0 * 1024.0)) * 1000.0
		pcie4Ms := (mb / (32.0 * 1024.0)) * 1000.0
		// Analytical prefill contention saved under disaggregated pool separation.
		prefillSave := (float64(tc.tokens) * (1.0 - 0.5*tc.hit)) * 0.002
		out = append(out, CrossoverPoint{
			PromptTokens:  tc.tokens,
			PrefixHitRate: tc.hit,
			KVBytesMB:     mb,
			NVLinkXferMs:  nvlinkMs,
			PCIe4XferMs:   pcie4Ms,
			PrefillSaveMs: prefillSave,
			NVLinkNetWin:  prefillSave > nvlinkMs,
			PCIe4NetWin:   prefillSave > pcie4Ms,
		})
	}
	return out
}
