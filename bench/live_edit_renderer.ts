import { Spacer, Text } from "@earendil-works/pi-tui";

function collectStreamingEdits(args: any): Array<{ oldText?: string; newText?: string }> {
  if (!args || typeof args !== "object") return [];
  const out: Array<{ oldText?: string; newText?: string }> = [];
  if (Array.isArray(args.edits)) {
    for (const e of args.edits) {
      if (e && typeof e === "object") {
        out.push({
          oldText: typeof e.oldText === "string" ? e.oldText : undefined,
          newText: typeof e.newText === "string" ? e.newText : undefined,
        });
      }
    }
  } else if (typeof args.oldText === "string" || typeof args.newText === "string") {
    out.push({
      oldText: typeof args.oldText === "string" ? args.oldText : undefined,
      newText: typeof args.newText === "string" ? args.newText : undefined,
    });
  }
  return out;
}

function formatStreamingDiff(args: any, theme: any, expanded: boolean): string | null {
  const edits = collectStreamingEdits(args);
  if (edits.length === 0) return null;

  const lines: string[] = [];
  for (let idx = 0; idx < edits.length; idx++) {
    const e = edits[idx];
    if (edits.length > 1) {
      lines.push(theme.fg("muted", `@@ edit ${idx + 1} @@`));
    }
    if (e.oldText) {
      const oldLines = e.oldText.replace(/\r\n/g, "\n").replace(/\t/g, "  ").split("\n");
      for (const l of oldLines) {
        lines.push(theme.fg("toolDiffRemoved", `- ${l}`));
      }
    }
    if (e.newText) {
      const newLines = e.newText.replace(/\r\n/g, "\n").replace(/\t/g, "  ").split("\n");
      for (const l of newLines) {
        lines.push(theme.fg("toolDiffAdded", `+ ${l}`));
      }
    }
  }
  if (lines.length === 0) return null;

  const maxLines = expanded ? 14 : 10;
  if (lines.length > maxLines) {
    const omitted = lines.length - maxLines;
    return [
      theme.fg("muted", `... (${omitted} earlier diff lines)`),
      ...lines.slice(-maxLines),
    ].join("\n");
  }
  return lines.join("\n");
}

export default function liveEditRendererExtension(pi: any) {
  pi.registerToolRenderer((toolName: string, next: () => any) => {
    const base = next();
    if (toolName !== "edit" || !base) return base;

    return {
      ...base,
      renderCall(args: any, theme: any, context: any) {
        const comp = base.renderCall(args, theme, context);
        if (comp && !comp.preview) {
          const body = formatStreamingDiff(args, theme, Boolean(context?.expanded));
          if (body) {
            comp.addChild(new Spacer(1));
            comp.addChild(new Text(body, 0, 0));
          }
        }
        return comp;
      },
    };
  });
}
