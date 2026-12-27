/**
 * KVDeck tells the page of each change by itself, and going back in a conversation can change fifty files at once. So all that is told
 * while the page is already asking KVDeck for its state becomes one more look after that one, not a look each: their answers held each other up.
 */
export function oneAtATime(look) {
  let running = null;
  let again = false;
  async function run() {
    do {
      again = false;
      try {
        await look();
      } catch (err) {
        if (!again) throw err;
      }
    } while (again);
  }
  return () => {
    if (running) again = true;
    else running = run().finally(() => (running = null));
    return running;
  };
}
