export const FULL = import.meta.env.MODE === "full"  // Parts B and C only exist in the local build
export const KIND = ["content", "format", "template", "mixed"]
export const SRC = ["SAE concept", "shared substring"]
export const JUDGE = ["not judged", "artifact", "not artifact", "judge passes disagreed"]
export const f2 = (v: number) => (v >= 0 ? "+" : "-") + Math.abs(v).toFixed(2)
export const f3 = (v: number) => (v >= 0 ? "+" : "-") + Math.abs(v).toFixed(3)
export const fmt = (n: number) => n.toLocaleString("en-US")
export const withPct = (n: number, total: number) => `${fmt(n)} (${total ? ((100 * n) / total).toFixed(1) : "0.0"}%)`

// test documents per stratum: labels, and for every template or format concept (row index) the documents of its dominant stratum it fires in (gaps between sorted document numbers)
export type Coverage = { y: string[]; fire: Record<string, number[]> }
export type Stratum = {
  name: string; n_val: number; n_test: number; base_val: number; n_art_default: number; cov_test: number
}
export type Cols = {
  id: number[]; stratum: number[]; n_fire: number[]; entropy: number[]; kind: number[]; desc: string[]; quotes_ok: boolean[]
  fidelity: number[]; look: number[]; n_in_val: number[]; ai_val: number[]; base_val: number[]; out_val: number[]; outlo_val: number[]
  nout_val: number[]; n_in_test: number[]; ai_test: number[]; base_test: number[]; out_test: number[]; outlo_test: number[]
  nout_test: number[]; cluster: number[]; src: number[]; judge: number[]
}
export type Concepts = {
  strata: Stratum[]; cols: Cols; fire_val: number[][]; ai_val: number[][]; fire_test: number[][]; ai_test: number[][]
  defaults: { min_skew: number; max_out_ratio: number; min_fire: number }
}
export type Cluster = {
  id: number; type: string; name: string; desc: string; quotes_ok: boolean; stratum: number; n: number; concepts: number[]; rep: number
  coverage_test: number; cov_lo_test: number; cov_hi_test: number; ai_test: number | null; ai_lo_test: number | null; ai_hi_test: number | null
  skew_val: number | null; skew_test: number | null; repl: boolean
}
export type Regex = {
  id: number; has: boolean; pattern: string; variant: string; repaired: boolean; val: number[] | null; test: number[] | null
  ex?: Record<string, any>
}
export type Det = { g: string; det: boolean; n: number; shift_ai_diff: number | null; shift_ai_diff_lo: number; shift_ai_diff_hi: number
  shift_human_diff: number | null; shift_human_diff_lo: number; shift_human_diff_hi: number; flag_ai_orig: number; flag_ai_clean: number; flag_ai_random: number
  auc_orig: number; auc_clean: number; auc_random: number; auc_diff: number; auc_diff_lo: number; auc_diff_hi: number }
export type DetSet = { name: string; rows: Det[] }
export type Why = { title: string; note: string; cols: string[]; rows: string[][] }
export type RemovalDoc = { label: number; text: string; margin: number[]; art: [number, number][]; rnd: [number, number][] }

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

// per concept: its smallest and largest activation over all documents, and for its top strata [stratum, human activations, AI activations] (sorted; at most 40 per class)
export type Acts = { lo: number; hi: number; bars: [number, number[], number[]][] }

// the interpretable-detector tab (DetectorScope runs; local build only): the threshold sweep and one row per described feature
export type DsSweepRow = { tau: number; n_usable: number; n_weighted: number; active: number; auroc: number; accuracy: number; recall_at_5_fpr: number; recall_at_1_fpr: number; per_dataset: Record<string, number> }
export type DsSweep = { taus: number[]; paper: { main: number; default: number }; n_test: number; n_human: number; n_ai: number; datasets: { name: string; n: number; ai: number }[]; rows: DsSweepRow[] }
export type DsFeatures = { layer: number[]; feature: number[]; terse: string[]; long: string[]; score: (number | null)[]; lor: number[]; density: number[]; fire_h: number[]; fire_ai: number[]; weights: number[][] }
export type DsArtifact = { stratum: string[]; n_val: number[]; n_test: number[]; skew_val: number[]; skew_test: number[]; out_lo_val: number[]; passes: number[]; replicates: number[]; gates: { min_fire: number; min_skew: number; max_out_ratio: number } }
export type DsTags = { tag: string[]; reason_0: string[]; reason_1: string[] }
