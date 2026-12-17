# Local MorphoShift inference

Run from the `XAI CBM Coalations` workspace on the RTX 4050 using the project environment.

```powershell
& 'MorphoShift_Master/prelock/.venv/Scripts/python.exe' 'MorphoShift_Master/med_acceptance/runs/034_inference/predict.py' 'C:\path\to\image.png'
```

Add `--set Eccentricity 0.5` to compare the original prediction with a single named measurement edit. The result shows top classes, the 19 values used by the classifier, and each value's exact contribution to the predicted class logit. The coordinates for the three local measurements use the 384 × 384 canvas. Estimated values and pixel calculations have separate source labels.

Add `--denoise-local` to try the optional filter selected in the synthetic noise pilot. That option only changes the three local measurements when the image passes the source-calibrated noise threshold. Leave it off to replay the clean development configuration.

`example_prediction.json` comes from a local replay. The CLI verifies that the additive terms plus the intercept reproduce the classifier's logit and that class probabilities sum to one. The output confidence values are raw model probabilities. The model is a MedPlanktonSet development prototype.
