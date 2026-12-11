import { Badge } from "@/components/ui/badge"
import { Block, Marked, Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { Stage1, Stage2 } from "@/components/Internals"
import { cname, f2, fmt, type Artifact, type Data, type Overview } from "@/lib/data"

const Field = ({ title, children }: { title: string; children: React.ReactNode }) => <div className="flex flex-col gap-1"><h3 className="text-sm font-medium">{title}</h3>{children}</div>
const ci = (v: number | null, c: (number | null)[]) => <Num>{f2(v)} <span className="text-muted-foreground">({f2(c[0])}, {f2(c[1])})</span></Num>

// Everything the study found out about one artifact; `onSelect` opens another artifact (the other members of its group).
export function Detail({ D, O, a, byId, point, reasons, onSelect }: { D: Data; O: Overview; a: Artifact; byId: Map<string, Artifact>; point: Map<string, number>; reasons: string[] | null; onSelect: (id: string) => void }) {
  const group = D.groups.variant.find((g) => g.label === a.variant)!, type = D.groups.type.find((g) => g.label === a.type)!, v = a.validation
  const idx = point.get(`${a.layer}.${a.feature}`)!
  return (
    <div className="flex min-w-0 flex-col gap-4 border p-4">
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2"><Num className="text-sm">{cname(a)}</Num>{a.canonical && <Badge variant="outline" className="border-primary text-primary">canonical</Badge>}</div>
        <h2 className="text-lg font-semibold">{a.name}</h2>
        <p className="text-sm">{a.description}</p>
      </div>
      <Field title="Regular expression"><Block className="max-h-40">{a.regex}</Block></Field>
      <Field title="Likely causes"><ol className="list-decimal pl-5 text-sm">{a.causes.map((c, i) => <li key={i}>{c}</li>)}</ol></Field>
      <Field title="Where it occurs"><p className="text-sm">{a.strata}</p></Field>
      {a.verdict_reason && <Field title="Why it is an artifact"><p className="text-sm">{a.verdict_reason}</p></Field>}
      <Field title="Stage 1 reason"><p className="text-sm">{a.reason}</p></Field>
      {v ? <Field title="Test scores (95% confidence interval)">
        <div className="grid grid-cols-3 gap-2 text-sm"><div>Precision {ci(v.precision, v.ci.precision)}</div><div>Recall {ci(v.recall, v.ci.recall)}</div><div>F1 {ci(v.f1, v.ci.f1)}</div></div>
        <Note>Judged by Qwen3.8 on {v.judged.M} matched and {v.judged.U} unmatched test documents where the feature fires. Recall is relative to where the feature fires.</Note></Field>
        : <Field title="Test scores"><Note>{a.validation_error ? `Not validated: ${a.validation_error}.` : "Not validated, it is merged into the canonical artifact of its group."}</Note></Field>}
      <Field title={`Matched documents (${fmt(a.n_val_matched)} in val)`}>
        {a.examples.length ? a.examples.map(([text, s, e], i) => <Block key={i} className="max-h-40"><Marked text={text} spans={[[s, e]]} /></Block>) : <Note>No val document matches.</Note>}
      </Field>
      <Field title={`Group of ${group.members.length}`}>
        <Note>The canonical artifact covers {Math.round(100 * group.coverage)}% of the documents that any member matches.{type.members.length > group.members.length ? ` It is in a looser type group of ${type.members.length}.` : ""}</Note>
        <ul className="flex flex-col gap-1 text-sm">{group.members.slice(0, 12).map((id) => <li key={id}><button type="button" className="text-left hover:underline" onClick={() => onSelect(id)}><Num>{cname(byId.get(id)!)}</Num> {byId.get(id)!.name}{id === group.canonical ? " (canonical)" : ""}</button></li>)}
          {group.members.length > 12 && <li className="text-muted-foreground">and {group.members.length - 12} more</li>}</ul>
      </Field>
      <details className="border-t pt-3"><summary className="cursor-pointer text-sm font-medium">How it was decided</summary>
        <div className="mt-3 flex flex-col gap-6"><Stage1 O={O} idx={idx} reason={reasons?.[idx]} /><Stage2 D={D} O={O} idx={idx} open={onSelect} /></div></details>
    </div>
  )
}
