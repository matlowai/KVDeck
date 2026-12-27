/**
 * A question goes back into the box. With many loaded files KVDeck needs a moment for that, and the question leaves the conversation
 * meanwhile: so it stands in the box at once, and nobody can write into it until it is through.
 * `goBack()`: true if the person is still in that conversation. Otherwise, or after an error, the box has again what stood in it.
 */
export async function questionInBox(box, question, goBack) {
  const before = box?.value;
  const put = (text, waits) => {
    if (!box) return;
    box.value = text;
    box.readOnly = waits;
    box.dispatchEvent(new Event("input", { bubbles: true }));
  };
  put(question, true);
  let here = false;
  try {
    here = await goBack();
  } finally {
    put(here ? question : before, false);
  }
  if (here) box?.focus();
  return here;
}
