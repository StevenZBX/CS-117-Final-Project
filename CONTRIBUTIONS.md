# Contributions

## Boxuan Zhang

- Implemented Method A, the SIFT + ratio-test baseline in `src/method_A.py`, including the shared SIFT feature extraction and caching used by Methods A and B.
- Wrote `src/train.py`, which selects the matching and RANSAC thresholds for all three methods on the training split and saves the best settings.
- Wrote `src/evaluate.py` to visualize the comparisons of three methods.
- Prepared the train and test visualizations in `src/demo.ipynb`, comparing homography AUC across all three methods on the illumination and viewpoint subsets.
- Presentation: slides 5-9 (results and failure cases)

## Michael Jin

- Implemented Method C in `src/method_C.py`, integrating pretrained SuperPoint feature extraction with LightGlue matching.
- Developed the HPatches data-loading pipeline in `src/dataset_load.py`, including dataset acquisition, resized image-pair loading, and the corresponding ground-truth homography transforms.
- Wrote `src/evaluate.py` to evaluate the performances of three methods, including the test AUC and the confidence intervals from bootstrap.
- Wrote `src/failure_examples.py` to visualize selected failure cases, including feature matches and estimated versus ground-truth homographies.
- Wrote `src/stress_test.py` to compare the three methods under controlled changes in brightness, shadow, rotation, and tilt.
- Presentation: slides 1-3 (question and data & baseline)

## Oliver Mao

- Implemented Method B in `src/method_B.py`, adapting the SIFT features shared with Method A for the pretrained SIFT LightGlue matcher.
- Presentation: slides 4 (experiment pipline)
