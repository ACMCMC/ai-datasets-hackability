import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Label } from "@/components/ui/label"

type Opt = { value: string; label: string }
export function Pick({ label, value, onChange, options, id }: { label: string; value: string; onChange: (v: string) => void; options: Opt[]; id: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <Label htmlFor={id} className="font-mono text-xs text-muted-foreground">{label}</Label>
      <Select value={value} onValueChange={(v) => v !== null && onChange(String(v))} items={options}>
        <SelectTrigger id={id} className="w-full"><SelectValue /></SelectTrigger>
        <SelectContent>{options.map((o) => <SelectItem key={o.value} value={o.value}>{o.label}</SelectItem>)}</SelectContent>
      </Select>
    </div>
  )
}
