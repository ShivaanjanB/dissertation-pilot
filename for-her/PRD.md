# PRD: "For You": a scrapbook love site

## 1. Summary
A private, single-page website he sends to his girlfriend "just because". It plays out like a
handmade scrapbook. She unlocks it with a passcode, a bouquet blooms open, and she scrolls
through their photos, his poem, their story, the reasons he loves her and their songs.
It ends with a button to send a kiss back.

Inspiration: an Instagram reel (passcode → blooming flowers → polaroids → typed letter →
Spotify songs → "I love you" with hearts), restyled as a **vintage scrapbook** and built around
his own Icarus poem.

## 2. Goals
- She feels it was made *only* for her: their photos, his words, their jokes.
- It is smooth and delightful on **both phone and laptop**.
- It is easy for him to edit: every name, text and song lives in one `CONFIG` block.
- He shares it as a private link (a Claude artifact link), so no hosting or domain is needed.

Out of scope for v1: custom domain, accounts, analytics.

## 3. Audience and context
- Viewer: his girlfriend, opening a link from a message, probably on her phone first.
- Tone: tender, playful, a little cinematic. Their photos are goofy (tongues out, pouts),
  so the copy can be soft *and* silly.

## 4. Experience flow
| # | Section | What happens | Content source |
|---|---------|--------------|----------------|
| 1 | **Lock** | A sealed envelope with a wax heart and a 6-digit keypad. A wrong code shakes the dots; the right code cracks the seal. | `CONFIG.passcode`, `CONFIG.hint` |
| 2 | **Bloom** | Pink gerberas, white daisies and yellow chrysanthemums (the flowers in her bouquets) bloom outwards from the centre, then part to reveal the page. | generated |
| 3 | **Polaroid wall** | Taped polaroids with handwritten captions. On a laptop she can drag them; on a phone she taps one to lift it. | 8 photos |
| 3b | **The girl who stole my bandana** | His 5-page comic of how they met. A laptop shows full taped pages; a phone shows it panel by panel like a webtoon, with wide panels swiping sideways. | `comic/` (images git-ignored) |
| 4 | **The letter** | His poem on aged paper, each stanza writing itself in as she scrolls, with Icarus feathers drifting past. | his poem (verbatim) |
| 5 | **Our little chapters** | A scrapbook timeline of moments, each a taped photo plus a note. | 6 photos plus drafted notes |
| 6 | **Reasons I love you** | Paper cards that flip when tapped. | 9 drafted reasons |
| 7 | **Our mixtape** | A cassette illustration plus a tracklist; each song opens in Spotify. | `CONFIG.songs` |
| 8 | **Finale** | A deep wine page with floating hearts: "I love you" and the poem's last couplet. | poem |
| 9 | **Kiss back** | A button that stamps lipstick kisses all over her screen with a little note. | n/a |

## 5. Design
- **Idea:** a handmade scrapbook: blush paper, washi tape, polaroids, ink handwriting.
- **Colour:** blush paper `#f6e3dc`, wine ink `#4a1626`, lipstick red `#c62a47`,
  Icarus sky blue `#8fb8d9`, with sage and mustard tape.
- **Type:** Pinyon Script (big script), Caveat (handwriting), Special Elite (typewriter labels).
- **Motion:** blooming flowers, stanzas writing themselves in, drifting feathers and floating
  hearts. All of it is disabled when the device asks for reduced motion.

## 6. Functional requirements
- Passcode entry works by tapping the keypad or typing on a keyboard, with clear and delete
  keys. If `CONFIG.passcode` is empty, the lock is skipped.
- Optional background music: if `CONFIG.music` points to an MP3, it starts when she unlocks
  the site and a play/pause button appears.
- Fully responsive from 360px to desktop, with no sideways scroll.
- Every piece of text is in `CONFIG`, at the top of the script in `index.html`.

## 7. Constraints and known limits
- Artifact pages can't autoplay or embed Spotify players, so songs are links that open Spotify.
  Background music needs an MP3 file.
- **Kiss back is visual only in v1.** Telling him she tapped it would need her to be signed in
  to claude.ai with edit rights on the artifact, which is too fiddly for a surprise.
  Fallback idea: the finale suggests she screenshots it and sends it to him.
- The photos are private: the artifact starts private and he chooses who to share it with.

## 8. Open items (needed from him)
- [ ] Her name or nickname, and his sign-off.
- [ ] A real passcode (the default is `143143`: "I(1) love(4) you(3)", twice).
- [ ] The real songs, and optionally an MP3 for background music.
- [ ] Confirm or rewrite the drafted chapter notes and reasons, and add dates if wanted.
- [ ] Poem typo: "I'd surrender it **to** for a single moment" was changed to "it **all**"
  (revert if you meant something else).
