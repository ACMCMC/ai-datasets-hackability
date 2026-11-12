import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react"
import { load, type Concepts, type Cluster, type Regex } from "@/lib/data"

export type Filters = {
  q: string; stratum: string; kind: string; source: string; topK: number; onlyArt: boolean
}
type Ctx = {
  D: Concepts; sk: number[]; skT: number[]; score: Float64Array; rank: Int32Array; art: Uint8Array; rep: Uint8Array; rows: number[]; per: number[]
  clusters: Cluster[] | null; rx: Record<number, Regex>
  f: Filters; set: (p: Partial<Filters>) => void; reset: () => void
  sel: number | null; select: (i: number | null) => void; tab: string; setTab: (t: string) => void
  openCl: number | null; setOpenCl: (i: number | null) => void
}
const C = createContext<Ctx>(null as never)
export const useApp = () => useContext(C)

// Instead of gates, one score per concept (val only): the one-sided 95% lower bound of its skew inside the dominant stratum, minus its skew in unrelated strata in the same direction (none: no penalty).
// The artifacts are the best TOP_K by score among the concepts the judge did not rule out: an SAE concept it called content or mixed, a shared substring it tagged not an artifact.
const TOP_K = 400
export const scoreOf = (skew: number, n: number, out: number) => Math.abs(skew) - 1.645 * 0.5 / Math.sqrt(Math.max(n, 1)) - Math.max(0, out)

export function Provider({ D, children }: { D: Concepts; children: ReactNode }) {
  const def: Filters = { q: "", stratum: "all", kind: "all", source: "all", topK: TOP_K, onlyArt: true }
  const [f, setF] = useState(def)
  const [sel, select] = useState<number | null>(null)
  const [tab, setTab] = useState("concepts")
  const [openCl, setOpenCl] = useState<number | null>(null)
  const [clusters, setClusters] = useState<Cluster[] | null>(null)
  const [rx, setRx] = useState<Record<number, Regex>>({})
  useEffect(() => {
    load<Cluster[]>("clusters").then(setClusters).catch(() => setClusters([]))
    load<Regex[]>("regexes").then((x) => setRx(Object.fromEntries(x.map((e) => [e.id, e])))).catch(() => {})
  }, [])
  const c = D.cols
  const sk = useMemo(() => c.ai_val.map((v, i) => v - c.base_val[i]), [c])
  const skT = useMemo(() => c.ai_test.map((v, i) => v - c.base_test[i]), [c])
  const derived = useMemo(() => {
    const n = c.id.length, art = new Uint8Array(n), rep = new Uint8Array(n), per = new Array(D.strata.length).fill(0)
    const score = new Float64Array(n).fill(-Infinity), rank = new Int32Array(n)
    const eligible: number[] = []
    for (let i = 0; i < n; i++) {
      if (c.n_in_val[i] > 0) score[i] = scoreOf(sk[i], c.n_in_val[i], c.out_val[i])
      if (c.n_in_val[i] > 0 && (c.src[i] === 1 ? c.judge[i] !== 2 : (c.kind[i] === 1 || c.kind[i] === 2))) eligible.push(i)
    }
    eligible.sort((a, b) => score[b] - score[a])
    eligible.forEach((i, r) => { rank[i] = r + 1 })
    for (const i of eligible.slice(0, f.topK)) {
      art[i] = 1; per[c.stratum[i]]++
      if (c.n_in_test[i] > 0 && Math.sign(skT[i]) === Math.sign(sk[i]) && Math.abs(skT[i]) >= D.defaults.min_skew) rep[i] = 1
    }
    const q = f.q.trim().toLowerCase(), rows: number[] = []
    for (let i = 0; i < n; i++) {
      if (f.onlyArt && !art[i]) continue
      if (f.stratum !== "all" && c.stratum[i] !== +f.stratum) continue
      if (f.kind !== "all" && c.kind[i] !== +f.kind) continue
      if (f.source !== "all" && c.src[i] !== +f.source) continue
      if (c.n_in_val[i] < D.defaults.min_fire) continue
      if (q && !(String(c.id[i]) === q || c.desc[i].toLowerCase().includes(q))) continue
      rows.push(i)
    }
    return { score, rank, art, rep, per, rows }
  }, [c, D.strata.length, D.defaults.min_skew, D.defaults.min_fire, f, sk, skT])
  const value: Ctx = {
    D, sk, skT, ...derived, clusters, rx, f, sel, select, tab, setTab, openCl, setOpenCl,
    set: (p) => setF((o) => ({ ...o, ...p })), reset: () => setF(def),
  }
  return <C.Provider value={value}>{children}</C.Provider>
}
