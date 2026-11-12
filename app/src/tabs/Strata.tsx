import { useEffect, useMemo, useState } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { DataTable, num } from "@/components/DataTable"
import { Ci, Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { useApp } from "@/lib/filters"
import { FULL, fmt, load, type Coverage } from "@/lib/data"

type T = Record<string, number>
type Row = { k: number; name: string; nTest: number; arts: number; human: number | null; ai: number | null; ft: T | null }
const NA = <span className="text-muted-foreground">n&lt;20</span>

export function Strata() {
  const { D, per, art, set, setTab } = useApp()
  const [fts, setFts] = useState<(T | null)[]>([])
  const [cov, setCov] = useState<Coverage | null>(null)
  useEffect(() => { load<Coverage>("coverage").then(setCov).catch(() => {}) }, [])
  // share of the test documents of each class in which at least one artifact concept of the stratum fires, at the current filters
  const share = useMemo(() => {
    if (!cov) return null
    const hit = cov.y.map((y) => new Uint8Array(y.length))
    for (const [r, gaps] of Object.entries(cov.fire)) {
      if (!art[+r]) continue
      const h = hit[D.cols.stratum[+r]]
      let d = 0
      for (const g of gaps) { d += g; h[d] = 1 }
    }
    return cov.y.map((y, k) => {
      const n = [0, 0], c = [0, 0]
      for (let j = 0; j < y.length; j++) { const l = y.charCodeAt(j) - 48; n[l]++; c[l] += hit[k][j] }
      return [n[0] ? c[0] / n[0] : null, n[1] ? c[1] / n[1] : null]
    })
  }, [cov, art, D])
  useEffect(() => { if (FULL) load<(T | null)[]>("strata_ft").then(setFts).catch(() => {}) }, [])
  const data = useMemo<Row[]>(() => D.strata.map((s, k) => ({ k, name: s.name, nTest: s.n_test, arts: per[k], human: share ? share[k][0] : null, ai: share ? share[k][1] : null, ft: fts[k] ?? null })), [D, per, fts, share])
  const ft = (id: string, header: string, get: (t: T) => number | undefined, cell: (t: T) => React.ReactNode): ColumnDef<Row, any> => ({
    id, header, accessorFn: (r) => (r.ft ? get(r.ft) : undefined), sortUndefined: "last", cell: (x) => (x.row.original.ft ? cell(x.row.original.ft) : <span className="text-muted-foreground">none</span>), ...num })
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "name", header: "Stratum", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "nTest", header: "Docs", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "arts", header: "Artifact concepts", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    ...(["human", "ai"] as const).map((k): ColumnDef<Row, any> => ({ accessorKey: k, header: `Contaminated ${k === "ai" ? "AI" : "human"} docs`, sortUndefined: "last",
      cell: (x) => <Num>{x.getValue() == null ? "" : (x.getValue() * 100).toFixed(1) + "%"}</Num>, ...num })),
    ...(FULL ? [
    ft("edited", "Edited test docs", (t) => t.n_edited, (t) => <Num>{fmt(t.n_edited)}</Num>),
    ft("flag", "AI flagged: original / removed / control", (t) => (t.n_ai >= 20 ? t.flag_ai_orig : undefined), (t) => t.n_ai >= 20 ? <Num>{[t.flag_ai_orig, t.flag_ai_clean, t.flag_ai_random].map((x) => Math.round(x * 100)).join(" / ")}</Num> : NA),
    ft("shiftAi", "Margin shift, AI docs", (t) => (t.n_ai >= 20 ? t.shift_ai_diff : undefined), (t) => t.n_ai >= 20 ? <Ci v={t.shift_ai_diff} lo={t.shift_ai_diff_lo} hi={t.shift_ai_diff_hi} /> : NA),
    ft("shiftHu", "Margin shift, human docs", (t) => (t.n_human >= 20 ? t.shift_human_diff : undefined), (t) => t.n_human >= 20 ? <Ci v={t.shift_human_diff} lo={t.shift_human_diff_lo} hi={t.shift_human_diff_hi} /> : NA),
    ft("auc", "AUROC change", (t) => t.auc_d_clean_vs_random ?? undefined, (t) => <Num>{t.auc_d_clean_vs_random == null ? "n/a" : (t.auc_d_clean_vs_random >= 0 ? "+" : "-") + Math.abs(t.auc_d_clean_vs_random).toFixed(3)}</Num>),
  ] : []),
  ]
  return (
    <div className="flex flex-col gap-3">
      <Note>{FULL ? "Edited test documents are scored with a RoBERTa fine-tuned on our train split (mean of 3 seeds). Flagged shares use a 1% false-positive threshold. Margin shift is the artifact removal minus the control, with 95% intervals. " : "Contaminated documents are the share of test documents, per class, in which at least 1 artifact concept of the stratum fires; it follows the filters above. "}Select a row to list its concepts.</Note>
      <DataTable columns={columns} data={data} sorting={[{ id: "arts", desc: true }]} rowId={(r) => String(r.k)} onRowClick={(r) => { set({ stratum: String(r.k) }); setTab("concepts") }} />
    </div>
  )
}
