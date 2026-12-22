/** What each character says first. Chosen here in the browser; nothing about the user leaves the page. */
const KEY = "kvdeck.voiceGreetings";

export const GREETINGS = {
  penguin: {
    any: ["Yo! Ready when you are.", "Hey hey! What are we up to?", "Oh good, you're here! I saved you some ice.", "Flippers warmed up. Hit me!", "Hi! I was just practicing my waddle.", "Hello hello! Got any fish? No? Okay, let's talk."],
    morning: ["Morning! The ice is fresh today.", "Good morning! I've been up since fish o'clock."],
    night: ["Ooh, a late one. I like it.", "Still up? Me too. Penguins don't do bedtimes."],
    back: ["You're back! I kept your spot warm.", "Oh, hi again! Where were we?"],
    away: ["There you are! I missed you.", "Long time no see! I counted snowflakes the whole time."],
  },
  archmage: {
    any: ["Ah, there you are. The candles are lit.", "Welcome, friend. What shall we uncover today?", "Speak, and the pages will turn.", "I was just reading. Do sit down.", "The spell is ready. Your move.", "Good. The stars said you'd come."],
    morning: ["A fine morning for a little magic.", "Good morning. The kettle and the runes are both on."],
    night: ["The best spells are cast at night.", "Ah, a night owl. My favorite kind of bird, after penguins."],
    back: ["Back so soon? Excellent.", "We left a page open. Shall we go on?"],
    away: ["It has been a while. The books asked about you.", "You return! The candles nearly burned out."],
  },
  orb: { any: ["Ready when you are.", "Hi, I'm listening.", "Hello. What's on your mind?"], morning: ["Good morning."], night: ["Good evening."], back: ["Welcome back."], away: ["Good to hear from you again."] },
};

const HOUR = 3_600_000;

/** The lines that fit this moment. */
export function greetingsFor(who, { now = new Date(), lastSeen = 0 } = {}) {
  const g = GREETINGS[who] || GREETINGS.orb, h = now.getHours(), gone = lastSeen ? now.getTime() - lastSeen : 0;
  return [
    ...g.any,
    ...(h >= 5 && h < 11 ? g.morning : h >= 22 || h < 4 ? g.night : []),
    ...(gone > 72 * HOUR ? g.away : lastSeen && gone < 2 * HOUR ? g.back : []),
  ];
}

export function pickGreeting(who, { now = new Date(), random = Math.random, store = globalThis.localStorage } = {}) {
  let memory = {};
  try { memory = JSON.parse(store.getItem(KEY)) || {}; } catch { /* first time, or a private window */ }
  const mine = memory[who] || {}, recent = Array.isArray(mine.recent) ? mine.recent : [];
  const lines = greetingsFor(who, { now, lastSeen: Number(mine.at) || 0 });
  const fresh = lines.filter((l) => !recent.includes(l)), pool = fresh.length ? fresh : lines;
  const line = pool[Math.min(pool.length - 1, Math.floor(random() * pool.length))];
  try { store.setItem(KEY, JSON.stringify({ ...memory, [who]: { at: now.getTime(), recent: [line, ...recent].slice(0, 4) } })); } catch { /* private window */ }
  return line;
}
