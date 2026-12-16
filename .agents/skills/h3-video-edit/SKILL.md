---
name: h3-video-edit
description: Write, expand, or review English prompts for MiniMax H3 Ref2AV character swap and motion transfer in LightX2V. Use for single or multiple performers, reference image mapping, shot descriptions, and per-window prompts with five-frame overlap.
---

# Write H3 character swap and motion transfer prompts

Turn the user's edit request and reference media into an English prompt that describes the finished shot. For prompt-only requests, return the prompt text. Keep setup, model settings, and reasoning outside the text sent to H3.

## Decide which scene survives

Follow explicit instructions about the cast, set, and camera. When the request is brief, use the intended background to choose the task.

| Request | Model class | Take from the pictures | Take from the driving video |
| --- | --- | --- | --- |
| “Replace the lead in this clip.” | `minimax_h3_replace` | The replacement's identity, build, hair, and wardrobe | The setting, light, framing, camera moves, cuts, performance, props, and everyone left unchanged |
| “Make the people in this photo do the dance.” | `minimax_h3_animate` | The cast, setting, light, spatial layout, and composition | The poses, paths, rhythm, pauses, and interactions. Transfer camera movement only when requested. |

Carry the selected setting through the summary, retention lines, and every shot. If both interpretations remain equally plausible, ask which background to keep.

## Bind the cast before describing movement

1. Inspect each picture in input order. Watch the start, middle, and end of the relevant video interval. Check both sides of cuts, crossings, contacts, and exits. If media is missing, use the facts supplied by the user and mark any necessary blanks in a template. Never invent a cut time or an unseen action.
2. Map each target to a stable role in the driver. For example, “the dancer who offers the scarf” remains the giver after crossing to the opposite side. Use screen position only to establish the initial match. A group photo can supply several subjects. A multi-view sheet usually supplies one.
3. Choose a few visible identity cues per target, such as a hair silhouette, a jacket collar, or a distinctive marking. Describe movement using the target's anatomy and clothing. Mention the source actor only to establish the role. For a partial swap, name who stays unchanged and keep bystanders in their original roles.
4. Translate broad instructions into visible beats. Replace “copy the movement exactly” with the starting pose, weight shift, direction, contact, release, and ending pose that you actually see. Track who holds a prop, who passes in front, and when each face leaves or re-enters the frame. Distinguish a camera pan from a performer walking.

## Write six sections in order

Use the exact lowercase headings shown in the examples, each on its own line with a trailing colon. Write in the present tense.

1. `subject_definitions` — Define each `<Subject N>` once. Use `<Picture N>` only here, numbered from 1 in input order. Give the pictured setting its own subject in motion transfer. Define `<Video 1>` by what it supplies. Number audio independently.
2. `summary` — Begin a swap with `[video editing + reference generation] The target video is an edited version of <Video 1>.` Begin a transfer with `[reference generation]`. Name the active subjects, the scene to keep, and the main change in this interval. For a reused soundtrack, append ` + audio reuse` inside the brackets.
3. `retention_analysis` — Write one line for each defined subject, video, and audio tag. List the shots where each subject appears, including partial visibility. Use `fully_preserved` for fixed identity or setting, `partially_preserved` for the video being edited, and `attribute_transfer` for a motion source. Spell out what each relation preserves.
4. `detailed_description` — Establish the target setting and framing, then write one line per shot. Use subject tags to remove ambiguity. Describe only the visible part of a person in a close-up. Keep an empty frame empty. Preserve verified captions or dialogue in the original language.
5. `overall_soundscape` — Describe ambience and physical sounds. Keep speech synchronized with visible speakers.
6. `non_diegetic_music` — State what happens to the background score. Avoid adding music, dialogue, or effects without a basis in the request or source.

The driver can supply embedded audio even when no separate audio file is provided. When H3 receives and reuses that track, define `<Audio 1>`, include `audio reuse` in the summary, and use `fully_copy` for the complete track. Omit all three for a silent input or a track added only after inference. Keep both sound sections in either case.

## Write across five-frame overlaps

Use the actual window plan when available. The [LightX2V planner](../../../lightx2v/models/runners/minimax_h3/edit/reference.py) uses 24 fps. While more than 141 frames remain, take 124 frames and advance 119. Cover the remainder in one final window.

- Write one self-contained prompt per window in playback order. Keep picture numbers, role assignments, identity cues, and scene ownership stable. Refresh the action and visible cast for each interval. Describe the overlap and omit tail padding.
- The second window starts at frame 119. Its first new output frame is 124. If the receiver already grips the scarf at frame 119, open with “Both performers still hold the scarf. The giver releases it as the receiver steps back.” Avoid replaying the reach. The runner supplies the history internally. Keep `<Video 1>` as the sole driver.
- Start each window with `[Shot 1]`. Count only cuts retained in the target. If the user wants a continuous wide shot, describe the action across the source cut in the same shot. For a cut at zero-based source frame `C`, use `(C - window.start) / 24` seconds rounded to milliseconds. A cut at frame 121 appears as `[Shot 2] At 00:05.042,` in the first window and `[Shot 2] At 00:00.083,` in the second. A cut exactly at the window start opens Shot 1.
- For a single prompt, deliver the six sections directly. For multiple windows, return an ordered list of complete prompt strings for `window_prompts`. Keep case IDs, frame ranges, and filenames outside each string.

## Examples using the same handoff

These examples share a movement. Adapt the observed details and audio to the actual inputs.

### Character swap — replace only the giver

The user wants the woman in the portrait to replace the scarf giver on a station platform. The clip includes sound and cuts to the hands at frame 54.

```text
subject_definitions:
<Subject 1> is the woman with a dark bob and a blue denim jacket from <Picture 1>, replacing the scarf giver in <Video 1>.
<Video 1> is the platform scene being edited. The receiver in the tan coat stays unchanged.
<Audio 1> is the synchronized soundtrack of <Video 1>.

summary:
[video editing + reference generation + audio reuse] The target video is an edited version of <Video 1>. On the same platform, <Subject 1> passes the red scarf to the receiver. Keep <Audio 1> in sync.

retention_analysis:
<Subject 1> (appears in [Shot 1], hand and sleeve in [Shot 2]): fully_preserved - Keep the dark bob, denim jacket, and folded cuff.
<Video 1> (original video): partially_preserved - Keep the platform, receiver, light, camera path, cut, and timing of the exchange.
<Audio 1>: fully_copy - Preserve the complete track at its original timing.

detailed_description:
Cool daylight falls across the tiled platform.
[Shot 1] The camera tracks right as <Subject 1> steps forward from screen left. She extends the red scarf in her right hand. The receiver reaches toward the loose end.
[Shot 2] At 00:02.250, cut to the hands. The receiver grips the fabric before <Subject 1> opens her fingers. Her denim cuff slips out of the left edge. Both faces stay out of frame.

overall_soundscape:
Keep the platform ambience and fabric sounds in <Audio 1>.

non_diegetic_music:
Preserve any existing score in <Audio 1>.
```

### Motion transfer — animate both people in a group photo

The photo shows two dancers with a red scarf in a sunlit studio. One wears a green wrap top with her hair tied back. The other wears a white shirt with rolled sleeves. The user wants the same exchange in the photo's wide framing. This version of the driver is silent.

```text
subject_definitions:
<Subject 1> is the dancer with tied-back hair and a green wrap top from <Picture 1>, following the scarf giver in <Video 1>.
<Subject 2> is the dancer wearing a white shirt with rolled sleeves from <Picture 1>, following the receiver in <Video 1>.
<Subject 3> is the sunlit studio with a wooden floor and tall windows from <Picture 1>.
<Video 1> supplies the timing and hand movements of the exchange.

summary:
[reference generation] Animate <Subject 1> passing the red scarf to <Subject 2> in <Subject 3>. Follow the timing of <Video 1> in a continuous wide view.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - Keep the green wrap top and tied-back hair.
<Subject 2> (appears in [Shot 1]): fully_preserved - Keep the white shirt and rolled sleeves.
<Subject 3> (appears in [Shot 1]): fully_preserved - Preserve the window light, floor reflections, and wide composition.
<Video 1> (movement and timing): attribute_transfer - Match the step, reach, shared grip, and release.

detailed_description:
A fixed wide shot shows both dancers from head to toe in <Subject 3>.
[Shot 1] <Subject 1> shifts forward and offers the scarf with her right hand. <Subject 2> leans in and closes both hands around the loose end. They hold it together for a beat. <Subject 1> releases the fabric and lowers her hand as <Subject 2> steps back with the scarf.

overall_soundscape:
Keep the scene silent.

non_diegetic_music:
No music.
```

## Check the draft

Read the shots without the summary. The intended background, role mapping, and ownership of each prop should still be clear. Check every tag against the input order and every cut against local time. Read neighboring prompts together to catch repeated actions, swapped identities, and people reappearing after an exit.
