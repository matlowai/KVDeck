/**
 * The answer that is being written. Words come faster than the screen shows pictures, so the page draws once for each picture,
 * and only the texts of this answer: the rest of the conversation, and what the person has opened or marked there, stays as it is.
 */

/** Put the texts into the row of this answer. False: the row has other parts by now and has to be made anew. */
export function fillRow(row, turn, bodyHtml) {
  const think = row?.querySelector(".msg-think pre");
  const body = row?.querySelector(".msg-body");
  if (!body || Boolean(think) !== Boolean(turn.think)) return false;
  if (think && think.textContent !== turn.think) think.textContent = turn.think;
  const html = bodyHtml(turn);
  if (row.shownBody !== html) body.innerHTML = row.shownBody = html;
  return true;
}

/** `draw(turn)` at the next picture, however often it is asked for until then. */
export function createLiveAnswer(draw, nextPicture = (f) => requestAnimationFrame(f)) {
  let waiting = null;
  return (turn) => {
    if (!waiting) nextPicture(() => {
      const last = waiting;
      waiting = null;
      draw(last);
    });
    waiting = turn;
  };
}
