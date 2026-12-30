package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync"
)

// KVFormat tracks per-token KV cache footprint relative to FP16 baseline.
type KVFormat string

const (
	KVFP16  KVFormat = "fp16"
	KVFP8   KVFormat = "fp8"
	KVNVFP4 KVFormat = "nvfp4" // ~4.5 bits effective (E2M1 + E4M3FN/16)
)

func KVBytesPerTokenPerLayer(format KVFormat, numKVHeads, headDim int) float64 {
	// K + V = 2 tensors
	elems := float64(2 * numKVHeads * headDim)
	switch format {
	case KVFP8:
		return elems * 1.0
	case KVNVFP4:
		return elems * (4.5 / 8.0)
	default:
		return elems * 2.0
	}
}

// ChainedBlockHashes computes prefix-chained SHA-256 hashes over fixed-size token blocks
// (Mooncake / SGLang / Dynamo Radix prefix identity semantics).
func ChainedBlockHashes(tokens []int, blockSize int) []string {
	if blockSize <= 0 || len(tokens) == 0 {
		return nil
	}
	nBlocks := (len(tokens) + blockSize - 1) / blockSize
	hashes := make([]string, 0, nBlocks)
	prev := "genesis"
	for start := 0; start < len(tokens); start += blockSize {
		end := start + blockSize
		if end > len(tokens) {
			end = len(tokens)
		}
		h := sha256.New()
		h.Write([]byte(prev))
		for _, t := range tokens[start:end] {
			fmt.Fprintf(h, "|%d", t)
		}
		digest := hex.EncodeToString(h.Sum(nil))[:24]
		hashes = append(hashes, digest)
		prev = digest
	}
	return hashes
}

type Tier string

const (
	TierHBM  Tier = "hbm"
	TierDRAM Tier = "dram"
	TierNVMe Tier = "nvme"
	TierMiss Tier = "miss"
)

type cacheEntry struct {
	hash     string
	tier     Tier
	nodeID   int
	lastUsed uint64
}

// TieredRadixCache simulates thread-safe HBM/DRAM/NVMe KV block residency with LRU eviction.
type TieredRadixCache struct {
	mu       sync.Mutex
	hbmCap   int
	dramCap  int
	nvmeCap  int
	tick     uint64
	entries  map[string]*cacheEntry
	hitsHBM  uint64
	hitsDRAM uint64
	hitsNVMe uint64
	misses   uint64
}

func NewTieredRadixCache(hbmCap, dramCap, nvmeCap int) *TieredRadixCache {
	return &TieredRadixCache{
		hbmCap:  hbmCap,
		dramCap: dramCap,
		nvmeCap: nvmeCap,
		entries: make(map[string]*cacheEntry),
	}
}

func (c *TieredRadixCache) tierCountLocked(t Tier) int {
	n := 0
	for _, e := range c.entries {
		if e.tier == t {
			n++
		}
	}
	return n
}

func (c *TieredRadixCache) evictOldestLocked(t Tier) {
	var oldest *cacheEntry
	for _, e := range c.entries {
		if e.tier == t && (oldest == nil || e.lastUsed < oldest.lastUsed) {
			oldest = e
		}
	}
	if oldest == nil {
		return
	}
	switch t {
	case TierHBM:
		if c.tierCountLocked(TierDRAM) >= c.dramCap {
			c.evictOldestLocked(TierDRAM)
		}
		oldest.tier = TierDRAM
	case TierDRAM:
		if c.tierCountLocked(TierNVMe) >= c.nvmeCap {
			c.evictOldestLocked(TierNVMe)
		}
		oldest.tier = TierNVMe
	case TierNVMe:
		delete(c.entries, oldest.hash)
	}
}

// LookupAndInsert returns (matchedPrefixBlocks, dominantNodeID, hitTier).
func (c *TieredRadixCache) LookupAndInsert(hashes []string, preferredNode int) (int, int, Tier) {
	c.mu.Lock()
	defer c.mu.Unlock()
	matched := 0
	dominantNode := preferredNode
	bestTier := TierMiss

	for _, h := range hashes {
		c.tick++
		if e, ok := c.entries[h]; ok {
			matched++
			dominantNode = e.nodeID
			e.lastUsed = c.tick
			switch e.tier {
			case TierHBM:
				c.hitsHBM++
				if bestTier == TierMiss {
					bestTier = TierHBM
				}
			case TierDRAM:
				c.hitsDRAM++
				if bestTier == TierMiss || bestTier == TierNVMe {
					bestTier = TierDRAM
				}
			case TierNVMe:
				c.hitsNVMe++
				if bestTier == TierMiss {
					bestTier = TierNVMe
				}
			}
			// Promote warm blocks back to HBM on hit.
			if e.tier != TierHBM {
				if c.tierCountLocked(TierHBM) >= c.hbmCap {
					c.evictOldestLocked(TierHBM)
				}
				e.tier = TierHBM
			}
		} else {
			c.misses++
			if c.tierCountLocked(TierHBM) >= c.hbmCap {
				c.evictOldestLocked(TierHBM)
			}
			c.entries[h] = &cacheEntry{
				hash:     h,
				tier:     TierHBM,
				nodeID:   dominantNode,
				lastUsed: c.tick,
			}
		}
	}
	return matched, dominantNode, bestTier
}

func (c *TieredRadixCache) HitRate() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	hits := c.hitsHBM + c.hitsDRAM + c.hitsNVMe
	tot := hits + c.misses
	if tot == 0 {
		return 0
	}
	return float64(hits) / float64(tot)
}
