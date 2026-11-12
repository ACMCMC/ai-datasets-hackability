export const FULL = import.meta.env.MODE === "full"  // the Interpretable detector tab only exists in the local build
export const SRC = ["DetectorScope feature", "shared substring"]
export const JUDGE = ["not judged", "artifact", "not artifact", "judge passes disagreed"]
export const cname = (id: number, src: number) => (src === 1 ? `S${id - 10_000_000}` : `L${Math.floor(id / 100000)}.${id % 100000}`)
export const f2 = (v: number) => (v >= 0 ? "+" : "-") + Math.abs(v).toFixed(2)
export const f3 = (v: number) => (v >= 0 ? "+" : "-") + Math.abs(v).toFixed(3)
export const fmt = (n: number) => n.toLocaleString("en-US")
// DetectorScope features are measured on the 20,000-document val and test samples of their caches, shared substrings on the full splits: the documents of a stratum to divide by depend on the source
export const nTest = (D: Concepts, c: Concepts["cols"], i: number, t: number) => (c.src[i] === 0 ? D.strata[t].n_test_s : D.strata[t].n_test)
export const withPct = (n: number, total: number) => `${fmt(n)} (${total ? ((100 * n) / total).toFixed(1) : "0.0"}%)`

// test sample documents per stratum: labels, and for every concept (row index) the documents of its dominant stratum it fires in (gaps between sorted document numbers)
export type Coverage = { y: string[]; fire: Record<string, number[]> }
export type Stratum = {
  name: string; n_val: number; n_test: number; base_val: number; base_test: number; n_val_s: number; n_test_s: number
}
export type Cols = {
  id: number[]; stratum: number[]; n_fire: number[]; entropy: number[]; desc: string[]
  fidelity: number[]; n_in_val: number[]; ai_val: number[]; base_val: number[]; out_val: number[]; outlo_val: number[]
  nout_val: number[]; n_in_test: number[]; ai_test: number[]; base_test: number[]; out_test: number[]; outlo_test: number[]
  nout_test: number[]; cluster: number[]; src: number[]; judge: number[]
}
export type Concepts = {
  strata: Stratum[]; cols: Cols; fire_val: number[][]; ai_val: number[][]; fire_test: number[][]; ai_test: number[][]
  defaults: { min_skew: number }
}
export type Cluster = {
  id: number; type: string; name: string; desc: string; stratum: number; n: number; concepts: number[]; rep: number
  coverage_test: number; cov_lo_test: number; cov_hi_test: number; ai_test: number | null; ai_lo_test: number | null; ai_hi_test: number | null
  skew_val: number | null; skew_test: number | null; repl: boolean
  cov_k: number; cov_ai: number; cov_n: number
  // linked pairs: feature id, substring-group id, shared documents, class-adjusted correlation, pooled correlation, documents each fires in (val+test sample of the stratum)
  links: [number, number, number, number, number, number, number][]
}
// examples: [doc, role (0 fires, 1 not), split (0 val, 1 test), label, activation, ?, ?, excerpt, a, b]
export type Example = [number, number, number, number, number, number, number, string, number, number]

// data files are shipped gzipped; the browser inflates them
const cache = new Map<string, Promise<any>>()
export function load<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`${import.meta.env.BASE_URL}data/${name}.json.gz`).then(async (r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${name}`)
      // a proxy or server that adds Content-Encoding: gzip makes the browser inflate the file before we see it: only inflate what still starts with the gzip magic bytes
      const b = new Uint8Array(await r.arrayBuffer())
      if (b[0] !== 0x1f || b[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(b))
      return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).json()
    }))
  }
  return cache.get(name)!
}
export const loadDoc = async (id: number) => {
  const shard = await load<Record<string, [number, number, string]>>(`docs/${Math.floor(id / 1000)}`)
  return shard[id]
}


// the interpretable-detector tab (DetectorScope runs; local build only): the threshold sweep and one row per described feature
export type DsSweepRow = { tau: number; n_usable: number; n_weighted: number; active: number; auroc: number; accuracy: number; recall_at_5_fpr: number; recall_at_1_fpr: number; per_dataset: Record<string, number> }
export type DsSweep = { taus: number[]; paper: { main: number; default: number }; n_test: number; n_human: number; n_ai: number; datasets: { name: string; n: number; ai: number }[]; rows: DsSweepRow[] }
export type DsFeatures = { layer: number[]; feature: number[]; terse: string[]; long: string[]; score: (number | null)[]; lor: number[]; density: number[]; fire_h: number[]; fire_ai: number[]; weights: number[][] }
export type DsArtifact = { stratum: string[]; n_val: number[]; n_test: number[]; skew_val: number[]; skew_test: number[]; out_lo_val: number[]; passes: number[]; replicates: number[]; gates: { min_fire: number; min_skew: number; max_out_ratio: number } }
export type DsTags = { tag: string[]; reason_0: string[]; reason_1: string[] }
