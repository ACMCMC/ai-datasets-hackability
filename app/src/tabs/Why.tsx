import { useEffect, useState } from "react"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Note } from "@/components/Text"
import { load, type Why } from "@/lib/data"

export function WhyTab() {
  const [W, setW] = useState<Why[] | null>(null), [err, setErr] = useState(false)
  useEffect(() => { load<Why[]>("why").then(setW).catch(() => setErr(true)) }, [])
  if (err) return <p className="text-muted-foreground">The follow-up results could not be loaded.</p>
  if (!W) return <p className="text-muted-foreground">Loading follow-up results.</p>
  if (!W.length) return <p className="text-muted-foreground">Not run yet.</p>
  return (
    <div className="flex flex-col gap-6">
      <Note>Detectors trained on original text, artifact-removed text, and random-removed text. Intervals are 95% bootstrap.</Note>
      {W.map((b) => (
        <div key={b.title} className="flex flex-col gap-2"><h2 className="text-base font-semibold">{b.title}</h2><Note>{b.note}</Note>
          <div className="overflow-x-auto border"><Table><TableHeader><TableRow>{b.cols.map((c) => <TableHead key={c} className="font-mono text-xs uppercase">{c}</TableHead>)}</TableRow></TableHeader>
            <TableBody>{b.rows.map((r, i) => <TableRow key={i}>{r.map((v, j) => <TableCell key={j}>{v}</TableCell>)}</TableRow>)}</TableBody></Table></div></div>))}
    </div>
  )
}
