import { Badge } from "@/components/ui/badge"
import { Block, Marked, Note } from "@/components/Text"
import { Num } from "@/components/Stat"
import { WhereItFires } from "@/components/WhereItFires"
import { cname, f2, fmt, parseMarks, type Artifact, type Data, type Evidence, type Overview, type Snippet, type Stage2 as S2, type Validation } from "@/lib/data"
import { useShard } from "@/lib/useShard"

const Title = ({ children }: { children: React.ReactNode }) => <h3 className="text-sm font-medium">{children}</h3>
const Fold = ({ title, text, className = "max-h-80" }: { title: string; text: string; className?: string }) => <details className="text-sm"><summary className="cursor-pointer text-muted-foreground hover:text-foreground">{title}</summary><Block className={`mt-2 ${className}`}>{text}</Block></details>

function Snip({ s }: { s: Snippet }) {
  const { text, spans } = parseMarks(s[0])
  return (
    <div className="flex flex-col gap-1">
      <Num className="text-xs text-muted-foreground">{s[4]}, activation {s[1] > 0 ? "+" : ""}{s[1].toFixed(2)}, stratum skew {s[2] > 0 ? "+" : ""}{s[2].toFixed(1)} points, {s[3].toFixed(1)}% of the feature's firing</Num>
      <Block className="max-h-40"><Marked text={text} spans={spans} /></Block>
    </div>
  )
}

// What the stage 1 judge read for a feature and what it concluded.
export function Stage1({ O, idx, reason }: { O: Overview; idx: number; reason: string | undefined }) {
  const e = useShard<Evidence>("evidence", idx, O.shard), artifact = O.points.stage1[idx] === 1
  return (
    <section className="flex flex-col gap-3">
      <Title>Stage 1: what the judge read</Title>
      <div className="flex items-center gap-2">{artifact ? <Badge variant="outline" className="border-primary text-primary">shortlisted</Badge> : <Badge variant="outline">not shortlisted</Badge>}<span className="text-sm text-muted-foreground">Qwen3.8-27B, 1 run</span></div>
      <p className="text-sm">{reason ?? "Loading."}</p>
      <Fold title="Instructions" text={O.prompts.stage1} />
      <Title>Where it fires</Title>
      <WhereItFires O={O} idx={idx} />
      {e ? <div className="grid gap-4 xl:grid-cols-2">{(["human", "ai"] as const).map((who) => <div key={who} className="flex min-w-0 flex-col gap-3"><Title>{who === "ai" ? "AI examples" : "Human examples"}</Title>{e[who].map((s, i) => <Snip key={i} s={s} />)}</div>)}</div> : <Note>Loading.</Note>}
    </section>
  )
}

const score = (v: number | null) => (v === null ? "n/a" : v.toFixed(2))
const ci = (v: number | null, c: (number | null)[]) => <Num>{score(v)} <span className="text-muted-foreground">({score(c[0])}, {score(c[1])})</span></Num>

function Validated({ O, v, d }: { O: Overview; v: Validation; d: S2 }) {
  return (
    <section className="flex flex-col gap-3">
      <Title>Validation on the test split</Title>
      <Note>Qwen3.8 saw only the description and the whole document. It judged {v.judged.M} of the {fmt(v.matched)} test documents the expression matches and {v.judged.U} of the {fmt(v.unmatched_firing)} unmatched ones where the feature fires. It confirmed the pattern in {v.confirmed.M} and {v.confirmed.U}. Both samples are scaled to the size of their group.</Note>
      <div className="grid grid-cols-3 gap-2 text-sm"><div>Precision {ci(v.precision, v.ci.precision)}</div><div>Recall {ci(v.recall, v.ci.recall)}</div><div>F1 {ci(v.f1, v.ci.f1)}</div></div>
      {d.disagreements.length ? <>
        <Title>Documents where the judge and the expression differ</Title>
        {d.disagreements.map(([kind, text, s, e, reply], i) => <div key={i} className="flex flex-col gap-1"><Num className="text-xs text-muted-foreground">{kind === "M" ? "the expression matches, the judge says absent" : "the feature fires and the expression does not match, the judge says present"} (judge: {reply})</Num>
          <Block className="max-h-40">{s >= 0 ? <Marked text={text} spans={[[s, e]]} /> : text}</Block></div>)}</> : null}
      <Fold title="Instructions" text={O.prompts.validation} />
    </section>
  )
}

// How stage 2 decided about a feature and wrote its regular expression: every round with the model's reasoning and reply, the validation of the expression, and the closest artifacts.
export function Stage2({ D, O, idx, open }: { D: Data; O: Overview; idx: number; open: (id: string) => void }) {
  const d = useShard<S2>("stage2", idx, O.shard), a: Artifact | undefined = D.artifacts.find((x) => x.layer === O.points.layer[idx] && x.feature === O.points.feature[idx])
  const by = new Map(D.artifacts.map((x) => [x.id, x]))
  if (!d) return <Note>Loading.</Note>
  const group = a && D.groups.variant.find((g) => g.label === a.variant)
  return (
    <>
      <section className="flex flex-col gap-3">
        <Title>Stage 2: verdict and revisions</Title>
        <div className="flex items-center gap-2">{d.verdict === "artifact" ? <Badge variant="outline" className="border-primary text-primary">artifact</Badge> : <Badge variant="outline">{d.verdict === "failed" ? "no valid reply" : "rejected, not an artifact"}</Badge>}<span className="text-sm text-muted-foreground">Qwen4-35B-A3B</span></div>
        {d.verdict_reason && <p className="text-sm">{d.verdict_reason}</p>}
        <Note>The model saw the examples and, after each proposal, how the expression did on the val documents (precision, recall and F1 against where the feature fires, a development score). It could change its verdict at any round. The round with the best val F1 among those that kept the verdict is used.</Note>
        {d.rounds.map((r) => (
          <div key={r.round} className={`flex flex-col gap-2 border p-3 ${r.chosen ? "border-primary" : ""}`}>
            <div className="flex flex-wrap items-center gap-2"><Num className="text-sm">Round {r.round}</Num>{r.chosen && <Badge variant="outline" className="border-primary text-primary">used</Badge>}
              {r.is_artifact !== null && <Badge variant="outline">{r.is_artifact ? "artifact" : "not an artifact"}</Badge>}
              {r.error ? <span className="text-sm text-destructive">{r.error}</span> : r.f1 !== null && <Num className="text-sm">precision {score(r.precision)}, recall {score(r.recall)}, F1 {score(r.f1)}</Num>}
              {r.tokens !== null && <Num className="text-xs text-muted-foreground">{fmt(r.tokens)} tokens{r.attempts && r.attempts > 1 ? `, ${r.attempts} attempts` : ""}</Num>}</div>
            {r.verdict_reason && <p className="text-sm">{r.verdict_reason}</p>}
            {r.artifact && <p className="text-sm font-medium">{r.artifact}</p>}
            {r.description && <p className="text-sm">{r.description}</p>}
            {r.regex && <Block className="max-h-32">{r.regex}</Block>}
            {r.feedback && <Fold title="What it was sent before this round" text={r.feedback} />}
            {r.reasoning && <Fold title="Reasoning" text={r.reasoning} className="max-h-96" />}
            {r.reply && <Fold title="Reply" text={r.reply} />}
          </div>))}
        <Fold title="Instructions" text={O.prompts.stage2} />
      </section>
      {a?.validation && <Validated O={O} v={a.validation} d={d} />}
      {a && !a.validation && <section className="flex flex-col gap-2"><Title>Validation</Title>
        {a.validation_error ? <Note>The expression could not be validated: {a.validation_error}.</Note>
          : group && <Note>Only the canonical artifact of a group is validated. This one is merged with <button type="button" className="underline hover:text-foreground" onClick={() => open(group.canonical)}>{cname(by.get(group.canonical)!)} {by.get(group.canonical)!.name}</button>.</Note>}</section>}
      {d.neighbours.length > 0 && <section className="flex flex-col gap-3">
        <Title>Stage 3: closest artifacts</Title>
        <ul className="flex flex-col gap-1 text-sm">{d.neighbours.map(([id, v]) => <li key={id}><button type="button" className="flex w-full items-center gap-3 text-left hover:underline" onClick={() => open(id)}>
          <span className="inline-block h-2 bg-primary" style={{ width: `${Math.round(120 * v)}px` }} /><Num className="w-10 text-xs">{f2(v)}</Num><span><Num>{cname(by.get(id)!)}</Num> {by.get(id)!.name}</span></button></li>)}</ul>
        <Note>Jaccard overlap of the matched val documents{a ? ` (${fmt(a.n_val_matched)} for this artifact)` : ""}.</Note>
      </section>}
    </>
  )
}
