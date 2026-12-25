# Prompt patterns for H3 edits

Use the picture order and visible changes in the user's media. These examples assume a driver with sound. The timings describe the observed clips.

## Two actors and a wardrobe change

The first two pictures are portraits, followed by the red outfit, the blue outfit and the rooftop. Both actors appear in the opening image. The shoulder wipe reveals the new outfits and location. The driver has 150 frames at 24 fps. The first window covers frames 0–123. The second starts at 119 and writes frames 124–149.

The first window below uses the wording that produced both faces from frame zero. The blue eye patches survived. The white headband disappeared. If the headband is part of the brief, specify it as a separate accessory and inspect the hairline on the next take.

### Opening and wipe

```text
subject_definitions:
<Subject 1> is the young East Asian actress on screen left with dark almond eyes, a round forehead, smooth pale skin, a slight smile and a chin-length chestnut bob from <Picture 1>.
<Subject 2> is the actress on screen right with brown skin, long black wavy hair, dark full brows and high cheekbones from <Picture 2>.
<Subject 3> is the scarlet cropped collarless jacket with round gold buttons and matching flared red miniskirt, worn only by the bob-haired woman after the spin from <Picture 3>.
<Subject 4> is the ice-blue blazer, ivory inner top and matching wide-leg blue trousers worn only by the long-haired woman after the spin from <Picture 4>.
<Subject 5> is the wooden rooftop deck overlooking the glowing city skyline at blue hour, visible after the spin from <Picture 5>.
<Video 1> is the original footage being edited.
<Audio 1> is the synchronized soundtrack embedded in <Video 1>.

summary:
[video editing + reference generation + audio reuse] <Subject 1> and <Subject 2> perform the same routine in the same room. Match the movements of <Video 1> with the faces of the two new actresses, starting on the first frame.

retention_analysis:
<Subject 1>: fully_preserved - Use the face and hair of the young East Asian woman for the person on the left throughout, including the initial close-up.
<Subject 2>: fully_preserved - Use the face and long dark curls of the woman on the right in every view.
<Subject 3>: fully_preserved - Worn by <Subject 1> after the wipe.
<Subject 4>: fully_preserved - Worn by <Subject 2> after the wipe.
<Subject 5>: fully_preserved - The setting revealed by the wipe.
<Video 1>: partially_preserved - Use the camera, hand gestures, room and caption. Both original faces and hairstyles are replaced in every shot.
<Audio 1>: fully_copy - Keep the complete track in sync.

detailed_description:
[Shot 1] In a warm room two young women in white bathrobes stand close to a fixed phone. The opening close-up shows <Subject 1> at left with a short side-parted bob, bright dark eyes and a gentle smile, and <Subject 2> at right with long black waves, high cheekbones and a wide smile. The same two faces are visible throughout. Both have small blue patches under their eyes. They face us, clap their hands in rhythm and turn towards each other. The woman with the short bob holds the other woman's hand, leans back, then spins. A white sleeve wipes the lens. Keep the small white caption in the center.
[Shot 2] At 00:03.042, as the shoulder clears, the same two friends are on <Subject 5>. The short-haired <Subject 1> now wears <Subject 3> on the left. The long-haired <Subject 2> swings into the foreground on the right wearing <Subject 4>. Both smile with bare cheeks. They let go and step back to show their outfits, hands on hips. Keep the fixed vertical phone view and small white caption.

overall_soundscape:
Keep the original sound in <Audio 1>.

non_diegetic_music:
Retain any existing score in <Audio 1>.
```

### Rooftop continuation

```text
subject_definitions:
<Subject 1> is the woman on the left with a short, straight, chin-length dark brown bob, fair skin and a soft oval face from <Picture 1>.
<Subject 2> is the woman on the right with warm brown skin, strong dark brows, high cheekbones and long black wavy hair from <Picture 2>.
<Subject 3> is the scarlet cropped collarless jacket with round gold buttons and matching flared red miniskirt, worn only by the bob-haired woman after the spin from <Picture 3>.
<Subject 4> is the ice-blue blazer, ivory inner top and matching wide-leg blue trousers worn only by the long-haired woman after the spin from <Picture 4>.
<Subject 5> is the wooden rooftop deck overlooking the glowing city skyline at blue hour, visible after the spin from <Picture 5>.
<Video 1> is the original footage being edited.
<Audio 1> is the synchronized soundtrack embedded in <Video 1>.

summary:
[video editing + reference generation + audio reuse] The target video is an edited version of <Video 1>. Replace only the specified elements.

retention_analysis:
<Subject 1>: fully_preserved - Maintain its appearance during visible shots 1.
<Subject 2>: fully_preserved - Maintain its appearance during visible shots 1.
<Subject 3>: fully_preserved - Maintain its appearance during visible shots 1.
<Subject 4>: fully_preserved - Maintain its appearance during visible shots 1.
<Subject 5>: fully_preserved - Maintain its appearance during visible shots 1.
<Video 1>: partially_preserved - Keep all untargeted details, motion, contacts, occlusions, framing, cuts and timing.
<Audio 1>: fully_copy - Keep the complete track in sync.

detailed_description:
[Shot 1] Continue the same front-facing rooftop pose on <Subject 5>. On the right <Subject 2> keeps her warm brown complexion, dark brows and long black waves over the lapels of <Subject 4>. Her hands rest on her hips above the wide blue trousers. On the left the short bob of <Subject 1> frames her smiling face above the red gold-buttoned <Subject 3>. The women step back, shift their weight and pose together. Keep both faces bright against the dusk skyline, their spacing, the fixed camera and original white caption.

overall_soundscape:
Keep the original sound in <Audio 1>.

non_diegetic_music:
Retain any existing score in <Audio 1>.
```

## Three outfits in a continuous shot

Use one action per change. For each beat, record the outfit on the model, the two empty garments and the hand that signals the switch. Avoid describing two garments sliding over her body for several seconds. Use a single shot when the camera stays fixed.

With a model, red set, blue suit, navy dress and fitting room in that order, a short direction can read as follows.

```text
[Shot 1] Full-length fixed camera in <Subject 5>. <Subject 1> wears the red skirt set <Subject 2>. The empty blue suit <Subject 3> hangs at screen left and the navy dress <Subject 4> at screen right. She raises her right palm toward the blue suit. On the flick of her wrist the whole outfit changes in one beat. She now wears the blue blazer and matching trousers down to her shoes. The navy dress hangs at screen left and the red set at screen right. Her face and feet stay in the same place.
```

Check the first frame after each change for mixed sleeves, trousers under the dress or a second pair of legs under a hanging garment. In the next window, open with the outfit already in place.

## Vertical billboard reel

The source shows a column descending behind a fixed frame. One item stops and projects toward the street. The column resumes after the item recedes. The new inputs are a soda can and a curved billboard. These are the motion directions from a two-window remake. The model produced a descending reel and also added side columns. Inspect the edges and the timing of the return.

### First window

```text
[Shot 1] A single continuous low-angle phone view from the crowd at <Subject 2>. The neon pink frame encloses a giant vertical roller. At the very first frame three identical copies of <Subject 1> are stacked vertically, equally spaced, in the same central column. Upper and lower cans are dim and partly hidden by the screen edges. The whole column scrolls DOWN rapidly like a slot machine reel. The top can enters the bright center, the middle can slides down and disappears behind the lower edge, and another can comes down from above. The cans stay upright, facing forward. At 1.45s the downward motion slows to a stop on one centered can. At 1.9s this selected can turns sideways and travels forward out of the screen, growing huge in perspective. It hangs in midair, silver base clearly above the stairs, overlapping the front lip of the display. The other two cans are in shadow inside the screen. At 3.7s the featured can rotates slowly in place to show the front label. Keep the crowd and the fixed pink border visible.
```

### Second window

```text
[Shot 1] Same uninterrupted upward view of <Subject 2>. At first the giant upright <Subject 1> is suspended in front of the curved display. Leave a clear strip of city lights and air between its silver bottom and the steps. Hold it there as it turns past the side, shows the back and turns its black lettering to face the crowd again. At 3.45s it pulls straight back to the center of the display and shrinks to match the two dim cans above and below. At 4.1s the vertical reel restarts. Three identical upright cans move DOWN together behind the bright fixed pink frame, evenly spaced. A fresh can comes down into the bright middle, the previous one drops behind the lower edge. The next appears at the top. End mid-scroll with the column still moving DOWN. The people below keep filming.
```

Use local time for the second window. Check the actual first and last frames of the motion. If a product moves at the wrong time, keep the direction and change the duration of that beat.
