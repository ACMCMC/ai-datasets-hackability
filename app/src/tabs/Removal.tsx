import { useEffect, useState } from "react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Pick } from "@/components/Pick"
import { Block, Marked, Note } from "@/components/Text"
import { f2, fmt, load, type RemovalDoc } from "@/lib/data"

export function Removal() {
  const [R, setR] = useState<Record<string, RemovalDoc[]> | null>(null)
  const [st, setSt] = useState(""), [n, setN] = useState(0), [err, setErr] = useState(false)
  useEffect(() => { load<Record<string, RemovalDoc[]>>("removal").then((r) => { setR(r); setSt(Object.keys(r).sort()[0]) }).catch(() => setErr(true)) }, [])
  if (err) return <p className="text-muted-foreground">The examples could not be loaded.</p>
  if (!R) return <p className="text-muted-foreground">Loading examples.</p>
  const list = R[st] ?? [], d = list[n]
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2 border p-4"><h2 className="text-base font-semibold">How the artifact text is removed</h2>
        <Note>We delete the 16-token cells where an artifact concept fires, plus one neighbor on each side. The control deletes the same number of random cells that are not artifact cells. Yellow marks the artifact removal, blue the control. Scores are logit margins (AI minus human) of our RoBERTa, so positive leans AI.</Note></div>
      <div><Pick id="rmstratum" label="Stratum" value={st} onChange={(v) => { setSt(v); setN(0) }} options={Object.keys(R).sort().map((k) => ({ value: k, label: k }))} /></div>
      <div className="flex flex-wrap gap-2">{list.map((x, i) => <Button key={i} variant={i === n ? "default" : "outline"} onClick={() => setN(i)}>{x.label ? "AI" : "Human"} document {i + 1}</Button>)}</div>
      {!d ? <p className="text-muted-foreground">No example for this stratum.</p> : (
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap gap-1.5">
            <Badge className={d.label ? "bg-ai text-background" : "bg-human text-background"}>{d.label ? "AI" : "human"} document</Badge>
            <Badge variant="outline">original {f2(d.margin[0])}</Badge><Badge variant="outline">artifact removed {f2(d.margin[1])}</Badge><Badge variant="outline">control {f2(d.margin[2])}</Badge>
            <Badge variant="outline">{fmt(d.text.length)} characters</Badge></div>
          <div className="flex flex-col gap-1.5"><h3 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">Artifact removal, highlighted text is deleted</h3><Block className="max-h-88"><Marked text={d.text} spans={d.art} /></Block></div>
          <div className="flex flex-col gap-1.5"><h3 className="font-mono text-xs uppercase tracking-wide text-muted-foreground">Random control, highlighted text is deleted</h3><Block className="max-h-88"><Marked text={d.text} spans={d.rnd} ctl /></Block></div>
        </div>)}
    </div>
  )
}
