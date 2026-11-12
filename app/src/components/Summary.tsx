import { useApp } from "@/lib/filters"
import { fmt } from "@/lib/data"

export function Summary() {
  const { D, art, rep, rows, per } = useApp()
  const na = art.reduce((a, b) => a + b, 0), nr = rep.reduce((a, b) => a + b, 0), nsub = D.cols.src.reduce((a, s, i) => a + (s === 1 ? art[i] : 0), 0)
  const items: [string, string][] = [
    [fmt(na), `artifacts in the top K by score (${fmt(na - nsub)} DetectorScope features, ${fmt(nsub)} shared substrings)`],
    [fmt(nr) + (na ? ` (${Math.round((100 * nr) / na)}%)` : ""), "of those replicate on test"],
    [fmt(rows.length), "concepts match the filters"],
    [`${per.filter((x) => x > 0).length} of ${D.strata.length}`, "strata with at least 1 artifact"],
  ]
  return (
    <section className="flex flex-wrap items-baseline gap-x-10 gap-y-3" aria-live="polite">
      {items.map(([n, t]) => <div key={t}><div className="font-mono text-2xl font-medium tabular-nums">{n}</div><div className="text-sm text-muted-foreground">{t}</div></div>)}
    </section>
  )
}
