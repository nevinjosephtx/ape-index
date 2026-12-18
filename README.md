# Ape Index

Estimate a person's **ape index** (arm span ÷ height) from a single photo, using only pixels from their silhouette.

## The idea

1. Take a photo of a person standing straight, facing the camera, arms stretched out horizontally (a "T-pose").
2. Run [Google MediaPipe](https://ai.google.dev/edge/mediapipe) image segmentation to cut the person out from the background as a binary silhouette mask. Only the silhouette is used: no pose or hand landmarks.
3. From the mask:
   - **Arm span** = rightmost person pixel − leftmost person pixel (horizontal extent).
   - **Height** = bottommost person pixel − topmost person pixel (vertical extent).
4. **Ape index = arm span / height.** Both measurements come from the same image at the same scale, so the ratio needs no real-world calibration.

A ratio above 1.0 means arm span is longer than height (a "positive" ape index), which is common among climbers and swimmers.

## Use it

1. Open https://nevinjosephtx.github.io/ape-index/ and allow camera access.
2. Two people stand side by side in a T-pose, arms straight out, with whole bodies in frame. MediaPipe runs in the browser with the selfie_multiclass model and cuts out each person. Camera tilt is corrected per person.
3. Hold still for about 5 seconds. Green = bigger ape index, red = smaller.

## Run locally

From the repo folder:

```
python3 -m http.server
```

Then open http://localhost:8000. The camera only works on localhost or over https.

## Tests

```
node --test tests/*.test.mjs
```
