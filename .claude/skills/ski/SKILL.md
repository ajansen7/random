---
name: ski
description: Pull live ski conditions for Winter Park, Eldora and Copper, decide where to ski, and update the "Ski call" artifact. Use when the user types /ski (optionally with a date) or asks where to ski, how conditions are, or whether a day off is worth it.
---

# Ski call

The reader is an expert skier (big mountain, freeride, 10+ years of backcountry) with an Ikon Base Pass, starting from Boulder, who gets about one free day a month and has not been following the season. What they want changes from day to day: some days it is steep terrain, some days a short session to get out of the house. Winter Park and Eldora are the default choices; Copper and A-Basin are a stretch for a day.

1. **Get the plan** from the message: ski date, when they leave, when they need to be home, and the kind of day (`easy`, `steep` or `powder`). Don't ask for what is missing. Use 7:00 to 17:00 and `steep`, and say so.
2. **Pull the facts.** `node ski-call/collect.js [YYYY-MM-DD]` (default: tomorrow, Denver time). It writes `ski-call/facts.json` in a few seconds and prints open steep runs, closed runs that are already groomed, wind and any source that failed. If hosts are blocked, the environment's network access needs to allow them. Also read `narrative`, `notes`, `avy.summary` and `problems` in the file.
3. **Look for what the feeds miss** with web search: terrain opening news from the last week or so (resort blogs, SnowBrains, resort social posts), wind holds, parking, I-70 and US 40 closures, A-Basin if its steep terrain is open. In a holiday period check the Ikon Base blackout dates. For 2026/27 none apply at Winter Park, Eldora, Copper or A-Basin.
4. **Write `ski-call/call.json`** in the shape of the existing file, replacing every value. The page is charts first, so keep the words few: headlines under 8 words, every other line under 25.
   - `skiDate` must match `facts.json`. `plan` holds their times and `mood`, the kind of day.
   - `moods` needs all three kinds of day, because the page lets them switch. `pick` is `wp`, `eldora` or `copper`; `flip` is what would change it.
   - Weigh hours on snow against terrain. On a short day the drive usually decides it.
   - "Open" is not "good": weigh coverage, base, snowpack against normal, wind and skier comments. If the day isn't worth it, say so and name a better one.
   - Every number must be in `facts.json` or in a source you list.
   - `openings` is for terrain about to open. The page already lists closed runs that are groomed, so add only what that list doesn't say.
   - Put what you could not confirm in `unknowns`.
5. **Update the artifact**, slug `3815b2c4-1bd8-4889-8c2e-400b011eb903`: `get_artifact` for the live version, then `publish_files` with that `slug` and `base_version`, sending `facts.json` and `call.json` (and `index.html` only if it changed).
6. **Answer in chat** with the pick, the two or three facts behind it, what would change it, and the link.
