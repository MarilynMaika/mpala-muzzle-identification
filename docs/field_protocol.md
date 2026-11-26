# Field capture protocol

How the muzzle photos were taken. Items marked **TODO** need the field team's input; items marked *(from data)* were measured in the Week 1 EDA.

## When
- **Field days:** 7 Nov 2026 (34 cows, 477 timed photos) and 9 Nov 2026 (23 cows, 384 timed photos) *(from data: date-stamped filenames)*. **TODO:** dates for the `cattle_` photo series (Roboflow removed their EXIF dates).
- **Time of day:** early morning and afternoon natural light only. Of 861 timed photos, 423 were taken in the morning, 438 in the afternoon and none at midday *(from data)*.

## Where and how the animals were handled
- **TODO:** location(s) at MPALA, e.g. boma or crush.
- **TODO:** restraint method. Photos show cattle held by a handler or standing in a crush, with fences and other cattle in the background *(from data: sample images)*.

## Devices and settings
- *(from data)* Image sizes show at least two kinds of device:
  - **6000 × 4000 (24 MP)**, 1,675 images: typical of a dedicated camera. **TODO:** confirm the model.
  - **4032 × 3024 / 4080 × 3072 (12 MP)**: typical smartphone sizes. **TODO:** phone models.
  - **1908 × 4032**, 853 images: unusual tall shape. **TODO:** confirm the device or setting.
  - 313 photos were HEIC (iPhone format), converted to JPG by Roboflow.
- **TODO:** distance to the muzzle, flash on/off, focus mode.

## Shots per animal
- *(from data)* median 15 photos per cow (range 2–62); 7.2% are near-identical burst shots.
- **TODO:** the target number of shots per cow and the angles taken (front, left, right).

## Constraints observed
- **TODO:** confirm and add: animal movement (motion blur in the blurriest crops), wet or dirty muzzles, glare on pale muzzles in bright light, feed or mucus on the nose, crowding.

## Annotation
- Roboflow project `muzzle-annotation-0fzpo`, one class `muzzle`, bounding boxes.
- Cow ID recorded as a Roboflow tag (e.g. `M94`) or in the filename (`cattle_<ID>_<n>`).
- 570 photos not yet annotated (list in `missing_boxes.csv`).
