export const Legend = ({ items }: { items: [string, string][] }) => (
  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
    {items.map(([c, t]) => <span key={t} className="inline-flex items-center gap-1.5"><i className="inline-block size-2.5" style={{ background: c }} />{t}</span>)}
  </div>
)
