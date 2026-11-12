import { useEffect, useMemo, useState } from "react"
import type { ColumnDef } from "@tanstack/react-table"
import { RiSearchLine } from "@remixicon/react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { DataTable, num } from "@/components/DataTable"
import { TableCell, TableRow } from "@/components/ui/table"
import { Pick } from "@/components/Pick"
import { Block, Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { f2, fmt, load, type DsArtifact, type DsFeatures, type DsSweep, type DsSweepRow, type DsTags } from "@/lib/data"

const W = 640, H = 260, M = { l: 52, r: 16, t: 14, b: 40 }
type Row = { i: number; layer: number; feature: number; terse: string; score: number | null; stratum: string; skewV: number; skewT: number; pass: boolean; repl: boolean; tag: string; lor: number; density: number; h: number; ai: number; share: number | null; weight: number }
const pct = (v: number) => (100 * v).toFixed(1) + "%"

function Sweep({ S, tau, setTau }: { S: DsSweep; tau: number; setTau: (t: number) => void }) {
  const xs = (t: number) => M.l + (t / 0.95) * (W - M.l - M.r), ys = (v: number) => H - M.b - v * (H - M.t - M.b)
  const line = (k: "auroc" | "recall_at_5_fpr") => S.rows.map((r, j) => `${j ? "L" : "M"}${xs(r.tau)},${ys(r[k])}`).join("")
  const columns: ColumnDef<DsSweepRow, any>[] = [
    { accessorKey: "tau", header: "Threshold", cell: (x) => <Num>{x.getValue().toFixed(2)}</Num>, ...num },
    { accessorKey: "n_usable", header: "Features it may use", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "n_weighted", header: "With a weight", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "active", header: "Active per document", cell: (x) => <Num>{x.getValue().toFixed(1)}</Num>, ...num },
    { accessorKey: "auroc", header: "AUROC", cell: (x) => <Num>{x.getValue().toFixed(3)}</Num>, ...num },
    { accessorKey: "accuracy", header: "Accuracy", cell: (x) => <Num>{x.getValue().toFixed(3)}</Num>, ...num },
    { accessorKey: "recall_at_5_fpr", header: "Recall at 5% FPR", cell: (x) => <Num>{x.getValue().toFixed(3)}</Num>, ...num },
    { accessorKey: "recall_at_1_fpr", header: "Recall at 1% FPR", cell: (x) => <Num>{x.getValue().toFixed(3)}</Num>, ...num },
  ]
  return (
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <div className="border p-2">
        <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full select-none" role="img" aria-label="Test AUROC and recall at 5% false-positive rate against the threshold">
          <g className="stroke-border" strokeWidth={1}>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => <line key={v} x1={M.l} x2={W - M.r} y1={ys(v)} y2={ys(v)} />)}
          </g>
          <g className="fill-muted-foreground font-mono" fontSize={12}>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => <text key={v} x={M.l - 6} y={ys(v) + 4} textAnchor="end">{v.toFixed(2)}</text>)}
            {[0, 0.2, 0.4, 0.6, 0.8].map((t) => <text key={t} x={xs(t)} y={H - M.b + 16} textAnchor="middle">{t.toFixed(1)}</text>)}
            <text x={xs(0.95)} y={H - M.b + 16} textAnchor="middle">0.95</text>
          </g>
          <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize={12} className="fill-muted-foreground">Threshold on the description score</text>
          <line x1={xs(tau)} x2={xs(tau)} y1={M.t} y2={H - M.b} className="stroke-foreground" strokeWidth={1} strokeDasharray="3 3" />
          <path d={line("auroc")} fill="none" className="stroke-foreground" strokeWidth={2} />
          <path d={line("recall_at_5_fpr")} fill="none" className="stroke-muted-foreground" strokeWidth={2} strokeDasharray="6 3" />
          {S.rows.map((r) => <rect key={r.tau} x={xs(r.tau) - 11} y={M.t} width={22} height={H - M.t - M.b} fill="transparent" className="cursor-pointer" onClick={() => setTau(r.tau)} />)}
          <g fontSize={12}><line x1={M.l + 8} x2={M.l + 30} y1={M.t + 10} y2={M.t + 10} className="stroke-foreground" strokeWidth={2} /><text x={M.l + 36} y={M.t + 14} className="fill-foreground">AUROC</text>
            <line x1={M.l + 100} x2={M.l + 122} y1={M.t + 10} y2={M.t + 10} className="stroke-muted-foreground" strokeWidth={2} strokeDasharray="6 3" /><text x={M.l + 128} y={M.t + 14} className="fill-foreground">Recall at 5% FPR</text></g>
        </svg>
      </div>
      <DataTable columns={columns} data={S.rows} rowId={(r) => String(r.tau)} selected={tau.toFixed(2)} onRowClick={(r) => setTau(r.tau)} />
    </div>
  )
}

export function Interpretable() {
  const [S, setS] = useState<DsSweep | null>(null), [F, setF] = useState<DsFeatures | null>(null), [A, setA] = useState<DsArtifact | null>(null), [T, setT] = useState<DsTags | null>(null), [err, setErr] = useState(false), [onlyArt, setOnlyArt] = useState(false), [onlyJudged, setOnlyJudged] = useState(false)
  const [tau, setTau] = useState(0.85), [layer, setLayer] = useState("all"), [used, setUsed] = useState(true), [q, setQ] = useState(""), [open, setOpen] = useState<string | null>(null)
  useEffect(() => { Promise.all([load<DsSweep>("ds_sweep"), load<DsFeatures>("ds_features"), load<DsArtifact>("ds_artifact"), load<DsTags>("ds_tags")]).then(([s, f, a, t]) => { setS(s); setF(f); setA(a); setT(t); setTau(s.paper.default) }).catch(() => setErr(true)) }, [])
  const j = S ? S.taus.indexOf(tau) : 0
  const rows = useMemo<Row[]>(() => {
    if (!F || !A || !T) return []
    const out: Row[] = [], s = q.trim().toLowerCase()
    for (let i = 0; i < F.layer.length; i++) {
      const w = F.weights[i][j]
      if ((used && w === 0) || (onlyArt && !A.passes[i]) || (onlyJudged && T.tag[i] !== "artifact") || (layer !== "all" && F.layer[i] !== +layer) || (s && !F.terse[i].toLowerCase().includes(s) && !F.long[i].toLowerCase().includes(s))) continue
      const t = F.fire_h[i] + F.fire_ai[i]
      out.push({ i, layer: F.layer[i], feature: F.feature[i], terse: F.terse[i], score: F.score[i], stratum: A.stratum[i], skewV: A.skew_val[i], skewT: A.skew_test[i], pass: !!A.passes[i], repl: !!A.replicates[i], tag: T.tag[i], lor: F.lor[i], density: F.density[i], h: F.fire_h[i], ai: F.fire_ai[i], share: t ? F.fire_ai[i] / t : null, weight: w })
    }
    return out
  }, [F, A, T, j, layer, used, q, onlyArt, onlyJudged])
  if (err) return <p className="text-muted-foreground">The interpretable-detector results could not be loaded.</p>
  if (!S || !F || !A || !T) return <p className="text-muted-foreground">Loading the interpretable-detector results.</p>
  const D = S.rows[j]
  let wAll = 0, wArt = 0, used_n = 0
  F.weights.forEach((w, i) => { const v = Math.abs(w[j]); wAll += v; if (T.tag[i] === "artifact") { wArt += v; if (v) used_n++ } })
  const artShare = wAll ? wArt / wAll : 0
  const columns: ColumnDef<Row, any>[] = [
    { accessorKey: "layer", header: "Layer", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "feature", header: "Feature", cell: (x) => <Num>{x.getValue()}</Num>, ...num },
    { accessorKey: "terse", header: "Description", cell: (x) => <span className="whitespace-normal">{x.getValue()}</span> },
    { accessorKey: "score", header: "Description score", sortUndefined: "last", cell: (x) => <Num>{x.getValue() === null ? "n/a" : x.getValue().toFixed(2)}</Num>, ...num },
    { accessorKey: "weight", header: "Head weight (+ AI)", cell: (x) => <Num>{f2(x.getValue())}</Num>, sortingFn: (a, b) => Math.abs(a.original.weight) - Math.abs(b.original.weight), ...num },
    { accessorKey: "stratum", header: "Dominant dataset and domain", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "skewV", header: "Skew inside, val / test", cell: (x) => <Num>{f2(x.getValue())} / {f2(x.row.original.skewT)}</Num>, sortingFn: (a, b) => Math.abs(a.original.skewV) - Math.abs(b.original.skewV), ...num },
    { accessorKey: "tag", header: "Judge tag", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "pass", header: "Numeric artifact tests", cell: (x) => <Num>{x.getValue() ? (x.row.original.repl ? "pass, replicates" : "pass") : "fail"}</Num> },
    { accessorKey: "lor", header: "Log odds ratio (+ human)", cell: (x) => <Num>{x.getValue().toFixed(2)}</Num>, ...num },
    { accessorKey: "density", header: "Train docs it fires in", cell: (x) => <Num>{pct(x.getValue())}</Num>, ...num },
    { accessorKey: "h", header: "Test human docs firing", cell: (x) => <Num>{pct(x.getValue() / S.n_human)}</Num>, ...num },
    { accessorKey: "ai", header: "Test AI docs firing", cell: (x) => <Num>{pct(x.getValue() / S.n_ai)}</Num>, ...num },
    { accessorKey: "share", header: "AI share of firing docs", sortUndefined: "last", cell: (x) => <Num>{x.getValue() === null ? "n/a" : x.getValue().toFixed(2)}</Num>, ...num },
  ]
  const per = S.datasets.map((d) => ({ ...d, auroc: D.per_dataset[d.name] ?? null }))
  const dcols: ColumnDef<(typeof per)[number], any>[] = [
    { accessorKey: "name", header: "Dataset", cell: (x) => <Num>{x.getValue()}</Num> },
    { accessorKey: "n", header: "Test docs", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "ai", header: "AI share", cell: (x) => <Num>{x.getValue().toFixed(2)}</Num>, ...num },
    { accessorKey: "auroc", header: "AUROC at this threshold", sortUndefined: "last", cell: (x) => <Num>{x.getValue() === null ? "n/a" : x.getValue().toFixed(3)}</Num>, ...num },
  ]
  return (
    <div className="flex flex-col gap-4">
      <Note>A sparse autoencoder per layer (7, 13, 17, 22) reads the residual stream of Gemma-2-2b fine-tuned as a detector on our train split. Each feature is described by the Qwen judge, and its description score is how well the description predicts the feature's activation quantile. The head is a sparse logistic regression over the features whose score is at least the threshold. Features chosen for description are the top {fmt(F.layer.length)} by absolute log odds ratio. Documents are the {fmt(S.n_test)} test documents sampled by stratum ({fmt(S.n_human)} human, {fmt(S.n_ai)} AI). Thresholds {S.paper.main.toFixed(2)} and {S.paper.default.toFixed(2)} are the ones of the DetectorScope paper's main tables and released detectors.</Note>
      <section aria-label="Threshold" className="grid grid-cols-[repeat(auto-fit,minmax(14rem,1fr))] items-end gap-4 border bg-muted p-4">
        <div className="flex flex-col gap-2"><Label className="font-mono text-xs text-muted-foreground">Threshold <b className="ml-1 text-foreground">{tau.toFixed(2)}</b></Label>
          <Slider min={0} max={0.95} step={0.05} value={[tau]} onValueChange={(v) => setTau(+(Array.isArray(v) ? v[0] : v).toFixed(2))} aria-label="Description-score threshold" /></div>
        <div className="flex gap-2">{[S.paper.main, S.paper.default].map((t) => <Button key={t} variant={tau === t ? "default" : "outline"} onClick={() => setTau(t)} aria-pressed={tau === t}>{t.toFixed(2)}</Button>)}</div>
        <Pick id="dslayer" label="Layer" value={layer} onChange={setLayer} options={[{ value: "all", label: "All layers" }, ...[7, 13, 17, 22].map((l) => ({ value: String(l), label: `Layer ${l}` }))]} />
        <div className="flex flex-col gap-1.5"><Label htmlFor="dsq" className="font-mono text-xs text-muted-foreground">Search descriptions</Label>
          <div className="relative"><RiSearchLine className="absolute top-2.5 left-2 size-4 text-muted-foreground" /><Input id="dsq" className="pl-8" value={q} onChange={(e) => setQ(e.target.value)} /></div></div>
        <div className="flex flex-wrap gap-2"><Button variant={used ? "default" : "outline"} onClick={() => setUsed(!used)} aria-pressed={used}>Only features with a weight</Button>
          <Button variant={onlyArt ? "default" : "outline"} onClick={() => setOnlyArt(!onlyArt)} aria-pressed={onlyArt}>Only passing the numeric tests</Button>
          <Button variant={onlyJudged ? "default" : "outline"} onClick={() => setOnlyJudged(!onlyJudged)} aria-pressed={onlyJudged}>Only tagged artifact</Button></div>
      </section>
      <Note>Numeric artifact tests, the gates of the SAE analysis applied to these features: at least {A.gates.min_fire} firing val documents in the dominant dataset and domain, skew of at least {A.gates.min_skew.toFixed(2)} there, and the skew elsewhere at most {(100 * A.gates.max_out_ratio).toFixed(0)}% of it (one-sided 95% bound). {fmt(A.passes.reduce((a, b) => a + b, 0))} of {fmt(F.layer.length)} described features pass on val and {fmt(A.replicates.reduce((a, b) => a + b, 0))} replicate on test. Of the {fmt(rows.length)} features listed below, {fmt(rows.filter((r) => r.pass).length)} pass.</Note>
      <Note>Judge tags (Qwen, two passes per feature, tagged only when both agree): {["artifact", "not artifact", "disagree"].map((t) => `${fmt(T.tag.filter((x) => x === t).length)} ${t}`).join(", ")} of {fmt(T.tag.length)} features. At threshold {tau.toFixed(2)} the head gives a weight to {fmt(D.n_weighted)} features, {fmt(used_n)} of them tagged artifact, and {(100 * artShare).toFixed(1)}% of its total absolute weight sits on features tagged artifact.</Note>
      <Sweep S={S} tau={tau} setTau={setTau} />
      <DataTable key={`${tau}${layer}${used}${q}${onlyArt}${onlyJudged}`} columns={columns} data={rows} sorting={[{ id: "weight", desc: true }]} pageSize={25} rowId={(r) => String(r.i)} selected={open}
        onRowClick={(r) => setOpen(open === String(r.i) ? null : String(r.i))} empty="No feature matches."
        expanded={(r) => open !== String(r.i) ? null : <TableRow><TableCell colSpan={columns.length}><Block>{`${F.long[r.i] || F.terse[r.i]}\n\nJudge, pass 1: ${T.reason_0[r.i]}\nJudge, pass 2: ${T.reason_1[r.i]}`}</Block></TableCell></TableRow>} />
      <DataTable columns={dcols} data={per} sorting={[{ id: "name", desc: false }]} rowId={(r) => r.name} />
    </div>
  )
}
