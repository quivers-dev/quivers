const MAX_TEX = 10_000;

// Use the same escaped wrappers as the MkDocs arithmatex extension.
export function dollarMath(md) {
    md.inline.ruler.after("escape", "qv_math_inline", (state, silent) => {
        const { src, pos, posMax } = state;
        if (src[pos] !== "$" || /[\s$]/.test(src[pos + 1] ?? " ")) return false;
        let end = pos + 1;
        const limit = Math.min(posMax, pos + MAX_TEX + 1);
        for (; end < limit; end++) {
            if (src[end] === "\n") return false;
            if (src[end] === "\\") end++;
            else if (src[end] === "$") break;
        }
        if (end >= limit || /\s/.test(src[end - 1]) || /[\d$]/.test(src[end + 1] ?? "")) return false;
        if (!silent) state.push("qv_math_inline", "span", 0).content = src.slice(pos + 1, end);
        state.pos = end + 1;
        return true;
    });

    md.block.ruler.after("fence", "qv_math_block", (state, start, end, silent) => {
        const line = index => state.src.slice(state.bMarks[index] + state.tShift[index], state.eMarks[index]);
        const opening = line(start);
        if (state.sCount[start] - state.blkIndent >= 4 || !opening.startsWith("$$")) return false;
        const parts = [opening.slice(2)];
        let last = start;
        while (!/(?<!\\)\$\$\s*$/.test(parts.at(-1))) {
            if (++last >= end || state.eMarks[last] - state.bMarks[start] > MAX_TEX) return false;
            parts.push(line(last));
        }
        parts[parts.length - 1] = parts.at(-1).replace(/\$\$\s*$/, "");
        const tex = parts.join("\n").trim();
        if (!tex || tex.length > MAX_TEX) return false;
        if (!silent) {
            const token = state.push("qv_math_block", "div", 0);
            token.content = tex;
            token.block = true;
            state.line = last + 1;
        }
        return true;
    }, { alt: ["paragraph", "reference", "blockquote", "list"] });

    md.renderer.rules.qv_math_inline = (tokens, i) =>
        '<span class="arithmatex">\\(' + md.utils.escapeHtml(tokens[i].content) + '\\)</span>';
    md.renderer.rules.qv_math_block = (tokens, i) =>
        '<div class="arithmatex">\\[' + md.utils.escapeHtml(tokens[i].content) + '\\]</div>\n';
}
