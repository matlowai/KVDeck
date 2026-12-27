/** The text of an answer as a person reads it: paragraphs, lists, tables and code. What a model writes is text, never a part of the page:
 *  everything is escaped, links lead only to the web, and pictures are not loaded, because that would tell a stranger's server that somebody reads. */
import { escapeHtml } from "./utils.js";

const FENCE = /^\s*(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const HEAD = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const LINE = /^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/;
const TABLE = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;
const INLINE = new RegExp([
  "\\uE000(\\d+)\\uE001", // 1: a piece of code, see codeOut
  "!?\\[([^\\]\\n]{1,400})\\]\\((https?:\\/\\/[^\\s()<>\"]+(?:\\([^\\s()<>\"]*\\)[^\\s()<>\"]*)*)\\)", // 2, 3: a link
  "(https?:\\/\\/[^\\s<>\"`*|\\uE000]+)", // 4: a bare one
  "\\*\\*(?=\\S)((?:[^*\\n]|\\*(?!\\*)[^*\\n]+\\*(?!\\*(?!\\*)))+?)(?<=\\S)\\*\\*(?!\\*)", // 5: strong, also with emphasis inside
  "~~([^\\s~](?:[^~\\n]*[^\\s~])?)~~", // 6: struck out
  "(?<![*\\w])\\*([^\\s*](?:[^*\\n]*[^\\s*])?)\\*(?![*\\w])", // 7: emphasis; 2*3*4 is none
  "<(br)\\s*\\/?>", // 8
  "(?<![\\w\\\\])_(?=[^\\s_])([^_\\n]*[^\\s_])_(?!\\w)", // 9: emphasis with _; a_b_c is none
].join("|"), "g");

const link = (to, words) => `<a href="${escapeHtml(to)}" target="_blank" rel="noopener noreferrer">${words}</a>`;

/** Code ends at as many ` as it began with, so it can hold others: `` a `b` c ``. It is taken out first, because no mark counts inside. */
function codeOut(text, pieces) {
  const runs = [...text.matchAll(/`+/g)], next = new Map(), closes = [];
  for (let k = runs.length - 1; k >= 0; k -= 1) {
    closes[k] = next.get(runs[k][0].length);
    next.set(runs[k][0].length, k);
  }
  let out = "", at = 0;
  for (let k = 0; k < runs.length; k += 1) {
    if (closes[k] === undefined) continue;
    const from = runs[k].index, end = runs[closes[k]].index, wide = runs[k][0].length;
    out += `${text.slice(at, from)}\uE000${pieces.push(text.slice(from + wide, end).replace(/^ (.*\S.*) $/, "$1")) - 1}\uE001`;
    at = end + wide;
    k = closes[k];
  }
  return out + text.slice(at);
}

function inline(text) {
  const pieces = [];
  return marks(codeOut(text.replace(/[\uE000\uE001]/g, " "), pieces), pieces);
}

function marks(text, pieces) {
  let out = "", at = 0;
  for (const m of text.matchAll(INLINE)) {
    out += escapeHtml(text.slice(at, m.index));
    at = m.index + m[0].length;
    if (m[1]) out += `<code>${escapeHtml(pieces[m[1]])}</code>`;
    else if (m[3]) out += link(m[3], marks(m[2], pieces));
    else if (m[4]) {
      const to = m[4].replace(/[.,;:!?'\])}]+$/, "");
      out += link(to, escapeHtml(to)) + escapeHtml(m[4].slice(to.length));
    } else if (m[5]) out += `<strong>${marks(m[5], pieces)}</strong>`;
    else if (m[6]) out += `<s>${marks(m[6], pieces)}</s>`;
    else if (m[7]) out += `<em>${marks(m[7], pieces)}</em>`;
    else if (m[9]) out += `<em>${marks(m[9], pieces)}</em>`;
    else out += "<br>";
  }
  return out + escapeHtml(text.slice(at));
}

const cells = (row) => row.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim().replaceAll("\\|", "|"));
const isTable = (lines, i) => lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && TABLE.test(lines[i + 1]) && cells(lines[i]).length === cells(lines[i + 1]).length;
const begins = (lines, i) => FENCE.test(lines[i]) || HEAD.test(lines[i]) || LINE.test(lines[i]) || ITEM.test(lines[i]) || /^\s{0,3}>/.test(lines[i]) || isTable(lines, i);
const indent = (line) => line.match(/^\s*/)[0].replaceAll("\t", "    ").length;

function code(lines, language) {
  return `<div class="ans-code"><div class="ans-code-head"><span>${escapeHtml(language)}</span><button type="button" class="msg-act-btn" data-copy-code>Copy</button></div><pre tabindex="0"><code>${escapeHtml(lines.join("\n"))}</code></pre></div>`;
}

function table(rows) {
  const sides = cells(rows[1]).map((c) => (/^:-+:$/.test(c) ? "center" : /-:$/.test(c) ? "right" : ""));
  const row = (line, tag) => `<tr>${cells(line).slice(0, sides.length).map((c, k) => `<${tag}${sides[k] ? ` style="text-align:${sides[k]}"` : ""}>${inline(c)}</${tag}>`).join("")}</tr>`;
  return `<div class="ans-table"><table><thead>${row(rows[0], "th")}</thead><tbody>${rows.slice(2).map((r) => row(r, "td")).join("")}</tbody></table></div>`;
}

/** `depth`: a list in a list in a list; at some point it is only text. */
function blocks(lines, depth = 0) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }
    const fence = line.match(FENCE), head = line.match(HEAD), item = line.match(ITEM);
    if (fence) {
      const inside = [], left = indent(line);
      for (i += 1; i < lines.length; i += 1) {
        const end = lines[i].trim();
        if (end.length >= fence[1].length && end === fence[1][0].repeat(end.length)) break;
        inside.push(lines[i].slice(Math.min(left, indent(lines[i]))));
      }
      i += 1;
      out.push(code(inside, fence[2]));
    } else if (head) {
      const size = Math.min(6, head[1].length + 2); // the page has its own first and second
      out.push(`<h${size}>${inline(head[2])}</h${size}>`);
      i += 1;
    } else if (LINE.test(line)) {
      out.push("<hr>");
      i += 1;
    } else if (isTable(lines, i)) {
      const from = i;
      for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i += 1);
      out.push(table(lines.slice(from, i)));
    } else if (/^\s{0,3}>/.test(line) && depth < 8) {
      const from = i;
      for (; i < lines.length && /^\s{0,3}>/.test(lines[i]); i += 1);
      out.push(`<blockquote>${blocks(lines.slice(from, i).map((l) => l.replace(/^\s{0,3}> ?/, "")), depth + 1)}</blockquote>`);
    } else if (item && depth < 8) {
      const left = indent(line), numbered = /\d/.test(item[2]), items = [];
      for (; i < lines.length; i += 1) {
        const next = lines[i].match(ITEM);
        if (next && indent(lines[i]) <= left + 1) {
          if (/\d/.test(next[2]) !== numbered || indent(lines[i]) < left) break;
          items.push([next[3]]);
        } else if (lines[i].trim() && indent(lines[i]) <= left) {
          if (!lines[i - 1].trim() || begins(lines, i)) break;
          items.at(-1).push(lines[i]); // the sentence of this point goes on
        } else {
          items.at(-1).push(lines[i].slice(Math.min(indent(lines[i]), left + item[2].length + 1)));
        }
      }
      const tag = numbered ? "ol" : "ul", from = numbered && parseInt(item[2], 10) !== 1 ? ` start="${parseInt(item[2], 10)}"` : "";
      out.push(`<${tag}${from}>${items.map((it) => `<li>${blocks(it, depth + 1).replace(/^<p>([\s\S]*?)<\/p>/, "$1")}</li>`).join("")}</${tag}>`);
    } else {
      const from = i;
      for (i += 1; i < lines.length && lines[i].trim() && !begins(lines, i); i += 1);
      out.push(`<p>${lines.slice(from, i).map((l) => inline(l.trimEnd())).join("<br>")}</p>`);
    }
  }
  return out.join("");
}

export const answerHtml = (text) => blocks(String(text ?? "").replaceAll("\r\n", "\n").split("\n"));

/** Put this into the box and leave alone what stands there already: text that a person has marked stays marked while the answer grows. */
export function growInto(box, html) {
  if (typeof document === "undefined" || !box.childNodes) {
    box.innerHTML = html;
    return;
  }
  const made = document.createElement("template");
  made.innerHTML = html;
  const now = [...box.childNodes], next = [...made.content.childNodes];
  let same = 0;
  while (same < now.length && same < next.length && now[same].isEqualNode(next[same])) same += 1;
  now.slice(same).forEach((n) => n.remove());
  box.append(...next.slice(same));
}
