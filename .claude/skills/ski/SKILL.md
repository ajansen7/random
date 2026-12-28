---
name: ski
description: Pull live ski conditions for Winter Park, Eldora and Copper, decide where to ski, and update the "Ski call" artifact. Use when the user types /ski (optionally with a date) or asks where to ski, how conditions are, or whether a day off is worth it.
---

# Ski call

The reader is an expert skier (big mountain, freeride, 10+ years of backcountry) with an Ikon Base Pass, driving from the Front Range, who gets about one free day a month and has not been following the season. Steep open terrain and snow quality matter most. Winter Park and Eldora are the default choices; Copper and A-Basin are a stretch for a day.

1. **Pull the facts.** `node ski-call/collect.js [YYYY-MM-DD]` (default: tomorrow, Denver time). It writes `ski-call/facts.json` in a few seconds and prints a summary with any source that failed. If hosts are blocked, the environment's network access needs to allow them.
2. **Read `facts.json`**, above all `steepOpen`, `groomedButClosed`, `narrative`, `notes`, `avy.summary` and `problems`.
3. **Look for what the feeds miss** with web search: terrain opening news from the last week or so (resort blogs, SnowBrains, resort social posts), wind holds, I-70 and US 40 closures, A-Basin if its steep terrain is open. In a holiday period check the Ikon Base blackout dates. For 2026/27 none apply at Winter Park, Eldora, Copper or A-Basin.
4. **Write `ski-call/call.json`** in the shape of the existing file, replacing every value. `pick` is `wp`, `eldora` or `copper`, and `skiDate` must match `facts.json`.
   - Make one clear pick, then say what would flip it. If the day isn't worth it, say so and name a better one.
   - Every number must be in `facts.json` or in a source you list. Label your own inferences as yours.
   - "Open" is not "good": weigh coverage, base, snowpack against normal, wind and skier comments.
   - `hints` is for terrain about to open. Closed runs already groomed are the best clue.
   - Put what you could not confirm in `unknowns`.
5. **Update the artifact**, slug `3815b2c4-1bd8-4889-8c2e-400b011eb903`: `get_artifact` for the live version, then `publish_files` with that `slug` and `base_version`, sending `facts.json` and `call.json` (and `index.html` only if it changed).
6. **Answer in chat** with the pick, the two or three facts behind it, what would change it, and the link.
