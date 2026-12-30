package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestChainedRadixAndKVCompression(t *testing.T) {
	a := ChainedBlockHashes([]int{1, 2, 3, 4, 5}, 2)
	b := ChainedBlockHashes([]int{1, 2, 3, 4, 9}, 2)
	if len(a) != 3 || a[0] != b[0] || a[1] != b[1] || a[2] == b[2] {
		t.Fatalf("chained prefix mismatch: a=%v b=%v", a, b)
	}
	c := NewTieredRadixCache(2, 2, 2)
	c.LookupAndInsert(a, 0)
	matched, node, _ := c.LookupAndInsert(a, 3)
	if matched != 3 || node != 0 {
		t.Fatalf("expected 3 matched on node 0, got matched=%d node=%d", matched, node)
	}
	r := KVBytesPerTokenPerLayer(KVFP16, 8, 128) / KVBytesPerTokenPerLayer(KVNVFP4, 8, 128)
	if r < 3.5 || r > 3.6 {
		t.Fatalf("unexpected NVFP4 compression ratio: %.4f", r)
	}
}

func TestLosslessSpeculativeTVDistance(t *testing.T) {
	res := RunSpeculativeBenchmark(100_000)
	if res.TotalVariationDist > 0.01 {
		t.Fatalf("TV distance too high: %.5f", res.TotalVariationDist)
	}
	if res.DFlashSpeedup <= res.DraftSpeedup {
		t.Fatalf("expected DFlash speedup > sequential draft: %.2f vs %.2f", res.DFlashSpeedup, res.DraftSpeedup)
	}
}

func TestRouterDrainAndMetrics(t *testing.T) {
	router := NewDisaggRouter("kv_aware", 2, 4, 16, 16, 16)
	router.prefill[0].Draining.Store(true)
	router.prefill[1].XIDErrs.Store(5)

	req := httptest.NewRequest(http.MethodPost, "/v1/infer", bytes.NewBufferString(`{"tenant":"t","priority":1,"tokens":[1,2,3,4]}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when all nodes drained/XID, got %d", rec.Code)
	}

	mreq := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	mrec := httptest.NewRecorder()
	router.ServeHTTP(mrec, mreq)
	if !strings.Contains(mrec.Body.String(), "fcl_router_shed_total") {
		t.Fatalf("metrics missing shed counter: %s", mrec.Body.String())
	}
}

func TestKVAwareBeatsRoundRobinOnSharedPrefixes(t *testing.T) {
	rr := RunHTTPBench("round_robin", 80, 4)
	kv := RunHTTPBench("kv_aware", 80, 4)
	if kv.PrefixHitPct <= rr.PrefixHitPct {
		t.Fatalf("expected kv_aware hit pct > round_robin: %.2f vs %.2f", kv.PrefixHitPct, rr.PrefixHitPct)
	}
}
