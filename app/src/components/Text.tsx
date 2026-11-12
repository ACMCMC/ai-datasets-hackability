import { Fragment } from "react"

// text with some character ranges marked; ranges are [start, end) and may be unsorted
export function Marked({ text, spans, ctl }: { text: string; spans: [number, number][]; ctl?: boolean }) {
  const out: React.ReactNode[] = []
  let last = 0
  for (const [a, b] of [...spans].sort((x, y) => x[0] - y[0])) {
    if (a < last) continue
    out.push(<Fragment key={a}>{text.slice(last, a)}<mark className={ctl ? "ctl" : ""}>{text.slice(a, b)}</mark></Fragment>)
    last = b
  }
  out.push(text.slice(last))
  return <>{out}</>
}

export const Block = ({ children, className = "" }: { children: React.ReactNode; className?: string }) => (
  <div className={`overflow-y-auto whitespace-pre-wrap break-words border bg-muted p-3 font-mono text-xs leading-relaxed ${className}`}>{children}</div>
)
export const Note = ({ children }: { children: React.ReactNode }) => <p className="text-sm text-muted-foreground">{children}</p>
