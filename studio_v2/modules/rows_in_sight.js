/** A long list of rows that are equally high (`--row` in the styles). Only those in sight are in the page, and ten more on each side. */
export const rowHeight = (list) => parseFloat(globalThis.getComputedStyle?.(list)?.getPropertyValue("--row")) || 24;

/** `html(i)`: the row with this number. */
export function drawRows(list, count, html) {
  const high = rowHeight(list);
  const seen = list.clientHeight || Infinity; // a page without a screen draws all
  const top = Math.max(0, Math.min(list.scrollTop || 0, count * high - seen)); // the list may have become shorter
  const first = Math.max(0, Math.floor(top / high) - 10);
  const last = Math.min(count, Math.ceil((top + seen) / high) + 10);
  let rows = "";
  for (let i = first; i < last; i++) rows += html(i);
  list.innerHTML = `<div class="ws-rows" role="none" style="height:${count * high}px"><div role="none" style="transform:translateY(${first * high}px)">${rows}</div></div>`;
}

/** Scroll as little as needed until this row is in sight. */
export function bringIntoSight(list, i) {
  const high = rowHeight(list);
  if (i * high < list.scrollTop) list.scrollTop = i * high;
  else if ((i + 1) * high > list.scrollTop + list.clientHeight) list.scrollTop = (i + 1) * high - list.clientHeight;
}
