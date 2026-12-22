# Presentation images

Images for the project presentation, made with the main model (`final_gated_het`, seed 0) on one test tile,
`turkey-earthquake_00000918`. The tile is never used in training. It was **hand-picked as a good case**
(`scripts/pick_demo_tiles.py`), so it is not representative; the overall test numbers are in the report.

- `demo_screens/`: full-page screenshots of the Gradio demo (strong speckle, SAR missing, wrong optical tile).
- `demo_tile/`: five crops of the same 600 x 600 px region (rows 424-1023, columns 362-961):
  `optical_clean`, `sar_clean`, `truth_on_optical`, `model_clean`, `model_speckle_L1` (strong speckle, L = 1).

Colours: green intact, orange damaged, red destroyed, blue sent to a field team.

## Attribution

Imagery and labels: BRIGHT dataset (Chen et al., *Earth System Science Data* 17, 6217, 2025),
Türkiye 2023 earthquake subset. Optical images and labels are CC BY-NC 4.0, SAR images are CC BY 4.0.
Changes made here: cropping, contrast scaling, simulated speckle and other input corruptions, and coloured
building overlays.
