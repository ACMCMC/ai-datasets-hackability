import { DataTable, num } from "@/components/DataTable"
import { Num } from "@/components/Stat"
import { Note } from "@/components/Text"
import { fmt, pct, type Data, type Overview as O } from "@/lib/data"
import type { ColumnDef } from "@tanstack/react-table"

const Stat = ({ n, t }: { n: string; t: string }) => <div><div className="font-mono text-2xl font-medium tabular-nums">{n}</div><div className="text-sm text-muted-foreground">{t}</div></div>
const Stage = ({ title, lead, children }: { title: string; lead: string; children: React.ReactNode }) => (
  <section className="flex flex-col gap-3 border p-4"><div><h2 className="text-lg font-semibold">{title}</h2><p className="text-sm text-muted-foreground">{lead}</p></div>{children}</section>
)
type Region = O["stages"]["stage1"]["regions"][number]
type Verdict = O["stages"]["stage2"]["regions"][number]

export function Overview({ D, O }: { D: Data; O: O }) {
  const s = O.stages, v = s.validation, f = (q: number[]) => q.map((x) => x.toFixed(2))
  const regions: ColumnDef<Region, any>[] = [
    { accessorKey: "region", header: "Features", cell: (x) => x.getValue() },
    { accessorKey: "features", header: "Number", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "artifacts", header: "Shortlisted features", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { id: "share", header: "Share (95% CI)", accessorFn: (r) => r.artifacts / r.features, cell: (x) => <Num>{pct(x.getValue())} <span className="text-muted-foreground">({pct(x.row.original.ci[0])}, {pct(x.row.original.ci[1])})</span></Num>, ...num },
  ]
  const verdicts: ColumnDef<Verdict, any>[] = [
    { accessorKey: "region", header: "Shortlisted features in", cell: (x) => x.getValue() },
    { accessorKey: "accepted", header: "Kept", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { accessorKey: "rejected", header: "Rejected", cell: (x) => <Num>{fmt(x.getValue())}</Num>, ...num },
    { id: "share", header: "Rejected share", accessorFn: (r) => r.rejected / Math.max(1, r.accepted + r.rejected), cell: (x) => <Num>{pct(x.getValue())}</Num>, ...num },
  ]
  return (
    <div className="flex flex-col gap-5">
      <Stage title="Stage 1: shortlist the features" lead="A judge model (Qwen3.8-27B) reads examples where a feature fires, in human and AI documents, and decides whether it could be a generation artifact. The features it says yes to are shortlisted.">
        <div className="flex flex-wrap gap-x-10 gap-y-3"><Stat n={fmt(s.stage1.features)} t="features read" /><Stat n={fmt(s.stage1.artifacts)} t={`shortlisted features (${pct(s.stage1.artifacts / s.stage1.features)})`} /></div>
        <DataTable columns={regions} data={s.stage1.regions} rowId={(r) => r.region} />
        <Note>Both filters: skewed inside a stratum and concentrated in few strata. Shortlisted features by layer: {Object.entries(s.stage1.layers).map(([l, [n, a]]) => `${a} of ${fmt(n)} at layer ${l}`).join(", ")}.</Note>
      </Stage>
      <Stage title="Stage 2: decide, describe, write a regular expression" lead="A second model (Qwen4) decides whether each shortlisted feature really is an artifact. If it is, the model describes it, lists likely causes, and writes a regular expression that it revises for up to 4 rounds.">
        <div className="flex flex-wrap gap-x-10 gap-y-3"><Stat n={fmt(s.stage2.accepted)} t="artifacts" /><Stat n={fmt(s.stage2.rejected)} t={`rejected (${pct(s.stage2.rejected / s.stage2.features)})`} />{s.stage2.failed > 0 && <Stat n={fmt(s.stage2.failed)} t="without a valid reply" />}</div>
        <DataTable columns={verdicts} data={s.stage2.regions} rowId={(r) => r.region} />
        <Note>The model's reasoning and every reply are saved and shown for each feature.</Note>
      </Stage>
      <Stage title="Stage 3: choose the canonical artifacts" lead="Artifacts whose expressions match nearly the same documents form a group. The canonical artifact of a group is the one with the most near-duplicates, and every member overlaps it by at least the cut.">
        <div className="flex flex-wrap gap-x-10 gap-y-3">{(["variant", "type"] as const).map((k) => <Stat key={k} n={fmt(s.stage3[k].groups)} t={`${k === "variant" ? "variants" : "types"} (overlap ${D.cuts[k]} or more), ${fmt(s.stage3[k].alone)} alone, largest ${s.stage3[k].largest.join(", ")}; the canonical artifact covers under 80% in ${s.stage3[k].low_coverage}`} />)}</div>
        <Note>Variants are the groups that give the canonical artifacts. Types are looser groups, so one canonical artifact often covers only part of them. Overlap is the Jaccard overlap of the matched documents.</Note>
      </Stage>
      <Stage title="Validation: does the expression find the canonical artifact" lead="An independent judge (Qwen3.8) reads only the description and a whole test document and says whether the pattern appears. For each canonical artifact it judges up to 50 documents the expression matches and up to 50 unmatched documents where the feature fires. Both samples are scaled to the size of their group.">
        <div className="flex flex-wrap gap-x-10 gap-y-3"><Stat n={v.f1[1].toFixed(2)} t={`median F1 (quartiles ${f(v.f1)[0]} to ${f(v.f1)[2]})`} /><Stat n={v.precision[1].toFixed(2)} t={`median precision (${f(v.precision)[0]} to ${f(v.precision)[2]})`} /><Stat n={v.recall[1].toFixed(2)} t={`median recall (${f(v.recall)[0]} to ${f(v.recall)[2]})`} />
          <Stat n={`${v.f1_at_least_08} of ${v.artifacts}`} t={`canonical artifacts with F1 of 0.8 or more; ${v.f1_below_05} are below 0.5`} /></div>
        <Note>Recall is relative to where the feature fires, so these F1 values are an upper bound over the whole corpus.{v.errors > 0 ? ` ${v.errors} expression${v.errors > 1 ? "s" : ""} could not be validated.` : ""}</Note>
      </Stage>
    </div>
  )
}
