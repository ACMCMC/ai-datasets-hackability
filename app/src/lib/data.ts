export const fmt = (n: number) => n.toLocaleString("en-US")
export const f2 = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : v.toFixed(2))
export const pct = (v: number) => `${(100 * v).toFixed(0)}%`

export type Validation = { precision: number | null; recall: number | null; f1: number | null; ci: Record<"precision" | "recall" | "f1", (number | null)[]>; matched: number; unmatched_firing: number; judged: { M: number; U: number }; confirmed: { M: number; U: number } }
export type Artifact = {
  id: string; layer: number; feature: number; name: string; description: string; causes: string[]; strata: string; regex: string; reason: string; verdict_reason: string | null
  validation: Validation | null; validation_error: string | null; canonical: boolean
  n_val_matched: number; variant: number; type: number
  examples: [string, number, number][]  // excerpt, start and end of the match in it
}
export type Group = { label: number; canonical: string; coverage: number; members: string[] }
export type Data = { artifacts: Artifact[]; groups: { variant: Group[]; type: Group[] }; cuts: { variant: number; type: number } }

export const cname = (a: Artifact) => `L${a.layer}.${a.feature}`

// the data file is gzipped; a server that adds Content-Encoding: gzip makes the browser inflate it before we see it
const cache = new Map<string, Promise<any>>()
export function load<T>(name: string): Promise<T> {
  if (!cache.has(name)) cache.set(name, (async () => {
    const r = await fetch(`${import.meta.env.BASE_URL}data/${name}.json.gz`)
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${name}`)
    const b = new Uint8Array(await r.arrayBuffer())
    if (b[0] !== 0x1f || b[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(b))
    return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).json()
  })())
  return cache.get(name)!
}

// the text of an example marks the tokens where the feature is active as <<token>>: the plain text and the marked ranges
export function parseMarks(t: string): { text: string; spans: [number, number][] } {
  let text = ""; const spans: [number, number][] = []; let last = 0
  for (const m of t.matchAll(/<<(.*?)>>/gs)) { text += t.slice(last, m.index); spans.push([text.length, text.length + m[1].length]); text += m[1]; last = m.index + m[0].length }
  return { text: text + t.slice(last), spans }
}

// the internals, in files of `shard` rows each that are loaded when a feature or artifact is opened
export type Snippet = [string, number, number, number, string]  // text with the active tokens as <<token>>, activation in standard deviations, stratum skew and stratum share in percentage points, stratum
export type Evidence = { human: Snippet[]; ai: Snippet[] }
export type Round = { round: number; is_artifact: boolean | null; verdict_reason: string | null; artifact: string | null; description: string | null; regex: string | null; error: string | null; precision: number | null; recall: number | null; f1: number | null
  chosen: boolean; feedback: string | null; reasoning: string | null; reply: string | null; finish: string | null; tokens: number | null; attempts: number | null }
export type Stage2 = { verdict: string; verdict_reason: string | null; rounds: Round[]; neighbours: [string, number][]; disagreements: [string, string, number, number, string][] }  // disagreements: kind (M matched, U unmatched where the feature fires), text, match start and end (-1 for none), judge reply
export type Matrices = Record<string, { members: string[]; jaccard: number[] }>
export type Quartiles = [number, number, number]
export type Where = { n: number; bins: number; range: [number, number]; strata: [number, number, [number, number][], [number, number][]][] }  // firing val documents, number of activation bins, weakest and strongest activation, then per stratum: index, firing documents, human and AI [bin, documents] pairs
export const wilson = (k: number, n: number, z = 1.96): [number, number] => {
  const p = k / n, d = 1 + (z * z) / n, c = (p + (z * z) / (2 * n)) / d, h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d
  return [Math.max(0, c - h), Math.min(1, c + h)]
}
// documents and characters of the test split by stratum and class (human, AI); `hit[k]` and `hit_chars[k]` the contaminated ones when only artifacts matching at most caps[k] of all validation documents count; `ci_chars[level][name][k][class]` a 95% bootstrap interval of the contaminated share of characters; per canonical artifact, its prevalence and [stratum, human docs, AI docs, human characters, AI characters] matched
export type Contamination = { strata: string[]; docs: [number, number][]; chars: [number, number][]; caps: number[]; hit: [number, number][][]; hit_chars: [number, number][][]; ci_chars: Record<string, Record<string, [number, number][][]>>; artifacts: { id: string; prevalence: number; cells: [number, number, number, number, number][] }[] }
export type Overview = {
  stages: {
    stage1: { features: number; artifacts: number; regions: { region: string; features: number; artifacts: number; ci: [number, number] }[]; layers: Record<string, [number, number]> }
    stage2: { features: number; accepted: number; rejected: number; failed: number; regions: { region: string; accepted: number; rejected: number }[]; rounds: Record<string, number> }
    validation: { artifacts: number; errors: number; precision: Quartiles; recall: Quartiles; f1: Quartiles; f1_at_least_08: number; f1_below_05: number; judged_per_sample: number }
    stage3: Record<"variant" | "type", { groups: number; alone: number; largest: number[]; low_coverage: number }>
  }
  // one point per annotated feature: absolute stratum skew against the number of strata that hold half of its activations; verdict 0 not a stage 1 artifact, 1 kept by stage 2, 2 rejected by stage 2, 3 failed
  points: { layer: number[]; feature: number[]; k_half: number[]; skew: number[]; stage1: number[]; verdict: number[]; threshold: number; median_k: number }
  strata: { names: string[]; docs: number[] }
  prompts: { stage1: string; stage2: string; validation: string }; shard: number
}
