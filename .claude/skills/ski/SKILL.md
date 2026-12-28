---
name: ski
description: Pull live ski conditions for Eldora, Winter Park, Copper and A-Basin plus a backcountry tour check, decide where to ski, and update the "Ski call" artifact. Use when the user types /ski (optionally with a date, times and kind of day) or asks where to ski, how conditions are, or whether to tour instead.
---

# Ski call

The reader is an expert skier (big mountain, freeride, 10+ years of backcountry) with an Ikon Base Pass, starting from Boulder, who gets about one free day a month and has not been following the season. What they want changes from day to day: some days it is steep terrain, some days a short session to get out of the house. Eldora and Winter Park are the default choices; Copper and A-Basin are a stretch for a day. A tour is an option when it beats the lifts.

1. **Get the plan** from the message: ski date, when they leave, when they need to be home, and the kind of day. The page has no controls, so this is the only place their context comes in. Don't ask for what is missing. Use 7:00 to 17:00 and steep terrain, and say so.
2. **Pull the facts.** `node ski-call/collect.js [YYYY-MM-DD]` (default: tomorrow, Denver time). It writes `ski-call/facts.json` in a few seconds and prints open steep runs, closed runs that are groomed or on hold, wind, whether the Ikon Base Pass works that day, the tour zones, and any source that failed. If hosts are blocked, the environment's network access needs to allow them. Also read `narrative`, `notes`, `reports`, `avy.summary` and `problems` in the file.
3. **Look for what the feeds miss** with web search: terrain opening news from the last week or so (resort blogs, SnowBrains, Summit Daily, resort social posts), wind holds, parking, and closures on I-70, US 40 and Loveland Pass.
4. **Write `ski-call/call.json`** in the shape of the existing file, replacing every value. The page is charts first, so keep the words few: headlines under 8 words, every other line under 25.
   - `skiDate` must match `facts.json`. `plan` holds their times and the kind of `day` in a word or two.
   - `pick` is `eldora`, `wp`, `copper`, `abasin` or `tour`. `flip` is what would change it.
   - Weigh hours on snow against terrain. On a short day the drive usually decides it.
   - "Open" is not "good": weigh coverage, base, snowpack against normal, wind and skier comments. If the day isn't worth it, say so and name a better one.
   - `cards` has one line for each tab, saying how that place compares.
   - `tour` is the backcountry pulse. `zone` is the zone its tab shows: `indianpeaks`, `berthoud` or `loveland`. Set `go` to true only when coverage, danger and the slab problem all support it, and say what the data can't tell you. Never name a slope as safe; the page links the full CAIC forecast. A week without field reports is not a sign of stability.
   - Every number must be in `facts.json` or in a source you list.
   - `openings` is for terrain about to open. The page already lists closed runs that are groomed or on hold, so add only what that list doesn't say.
   - Put what you could not confirm in `unknowns`.
5. **Update the artifact**, slug `3815b2c4-1bd8-4889-8c2e-400b011eb903`: `get_artifact` for the live version, then `publish_files` with that `slug` and `base_version`, sending `facts.json` and `call.json` (and `index.html` only if it changed).
6. **Answer in chat** with the pick, the two or three facts behind it, what would change it, and the link.
