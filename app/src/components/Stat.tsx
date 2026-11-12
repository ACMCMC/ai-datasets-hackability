export const Num = ({ children, className = "" }: { children: React.ReactNode; className?: string }) => <span className={`font-mono tabular-nums ${className}`}>{children}</span>
export function Ci({ v, lo, hi, d = 2 }: { v: number; lo: number; hi: number; d?: number }) {
  const s = (x: number) => (x >= 0 ? "+" : "-") + Math.abs(x).toFixed(d)
  return <Num>{s(v)} <span className="text-muted-foreground">({s(lo)}, {s(hi)})</span></Num>
}
