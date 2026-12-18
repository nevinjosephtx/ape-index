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

## Status

Planning only. No code yet.
