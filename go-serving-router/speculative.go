package main

import (
	"math"
	"math/rand"
)

func sampleCategorical(probs []float64, rng *rand.Rand) int {
	u := rng.Float64()
	acc := 0.0
	for i, p := range probs {
		acc += p
		if u <= acc {
			return i
		}
	}
	return len(probs) - 1
}

// LosslessSpeculativeStep executes exact Leviathan/Chen rejection sampling so the
// emitted token follows target P(x) identically regardless of draft Q(x).
// Returns (accepted, emittedToken).
func LosslessSpeculativeStep(p, q []float64, rng *rand.Rand) (bool, int) {
	draftTok := sampleCategorical(q, rng)
	ratio := 1.0
	if q[draftTok] > 0 {
		ratio = p[draftTok] / q[draftTok]
	}
	if ratio > 1.0 {
		ratio = 1.0
	}
	if rng.Float64() <= ratio {
		return true, draftTok
	}
	// Residual distribution: normalize(max(0, P - Q))
	residual := make([]float64, len(p))
	sum := 0.0
	for i := range p {
		d := p[i] - q[i]
		if d > 0 {
			residual[i] = d
			sum += d
		}
	}
	if sum <= 0 {
		return false, sampleCategorical(p, rng)
	}
	for i := range residual {
		residual[i] /= sum
	}
	return false, sampleCategorical(residual, rng)
}

type SpecBenchResult struct {
	Samples               int     `json:"samples"`
	AcceptanceRate        float64 `json:"acceptance_rate"`
	TotalVariationDist    float64 `json:"total_variation_dist"`
	ExpectedDraftTokens   float64 `json:"expected_tokens_per_verify_draft"`
	ExpectedDFlashTokens  float64 `json:"expected_tokens_per_verify_dflash"`
	DraftSpeedup          float64 `json:"draft_target_speedup"`
	DFlashSpeedup         float64 `json:"dflash_block_speedup"`
	TheoreticalAcceptProb float64 `json:"theoretical_accept_prob"`
}

func RunSpeculativeBenchmark(samples int) SpecBenchResult {
	// Target P vs slightly shifted Draft Q over vocab size 6.
	p := []float64{0.42, 0.23, 0.14, 0.10, 0.07, 0.04}
	q := []float64{0.35, 0.25, 0.16, 0.11, 0.07, 0.06}

	theoryAccept := 0.0
	for i := range p {
		theoryAccept += math.Min(p[i], q[i])
	}

	rng := rand.New(rand.NewSource(20261230))
	counts := make([]int, len(p))
	accepted := 0
	for i := 0; i < samples; i++ {
		ok, tok := LosslessSpeculativeStep(p, q, rng)
		if ok {
			accepted++
		}
		counts[tok]++
	}

	tv := 0.0
	for i := range p {
		emp := float64(counts[i]) / float64(samples)
		tv += 0.5 * math.Abs(emp-p[i])
	}

	alpha := float64(accepted) / float64(samples)
	gammaDraft := 5.0
	// Geometric expected tokens per verify step: (1 - alpha^(gamma+1)) / (1 - alpha)
	expDraft := (1.0 - math.Pow(alpha, gammaDraft+1.0)) / (1.0 - alpha)
	draftCost := 1.0 + gammaDraft*0.08 // 5 sequential draft calls at 8% target latency
	draftSpeedup := expDraft / draftCost

	// Block-diffusion (DFlash-style): generates gamma=8 parallel draft tokens in ~1.2x one draft pass.
	gammaDFlash := 8.0
	expDFlash := (1.0 - math.Pow(alpha, gammaDFlash+1.0)) / (1.0 - alpha)
	dflashCost := 1.0 + 0.14
	dflashSpeedup := expDFlash / dflashCost

	return SpecBenchResult{
		Samples:               samples,
		AcceptanceRate:        alpha,
		TotalVariationDist:    tv,
		ExpectedDraftTokens:   expDraft,
		ExpectedDFlashTokens:  expDFlash,
		DraftSpeedup:          draftSpeedup,
		DFlashSpeedup:         dflashSpeedup,
		TheoreticalAcceptProb: theoryAccept,
	}
}
