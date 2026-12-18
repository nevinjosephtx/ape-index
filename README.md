# Ape Index

Estimate a person's **ape index** (arm span ÷ height) from a single photo, using only pixels from their silhouette.

## The idea

1. Take a photo of a person standing straight, facing the camera, arms stretched out horizontally (a "T-pose").
2. Run [Google MediaPipe](https://ai.google.dev/edge/mediapipe) image segmentation to cut the person out from the background as a binary silhouette mask. MediaPipe Pose Landmarker Lite checks the torso and both feet before capture.
3. From the mask:
   - **Arm span** = rightmost person pixel − leftmost person pixel (horizontal extent).
   - **Height** = bottommost person pixel − topmost person pixel (vertical extent).
4. **Ape index = arm span / height.** Both measurements come from the same image at the same scale, so the ratio needs no real-world calibration.

A ratio above 1.0 means arm span is longer than height (a "positive" ape index), which is common among climbers and swimmers.

## Use it

1. Open https://nevinjosephtx.github.io/ape-index/ and allow camera access.
2. Stand alone, face forward, extend both arms level and leave space below both feet.
3. Hold green for one continuous second. Red restarts the timer. The camera freezes, then the dark loading overlay gives way to arm span and height in pixels and their ratio.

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
