DSC 190 - revised figures (v2), built on Irina's make_figures.py

Run (needs make_figures.py in the same folder):
  python make_figures_v2.py kal2015_burned_points.csv kal2015_unburned_points.csv \
     --fullres kalimantan_burned_area_by_year_fullres.csv --grid burn_grid_005deg.json --out figures_v2

Changes vs v1
- Matching now also includes peat swamp forest (2014), because burned land had ~3x more peat
  forest than the matched comparison. Results hold; the forest->oil palm gap shrinks.
- Every figure has a headline title that states the finding, a subtitle on how the numbers were made,
  and n on the figure.
- F1: full-resolution burned area (no sampling) + 2015 burned-share map (instead of sample-point map).
- F2: before/after-matching dot plot, plus variables NOT used in matching as an honest balance check.
- F3: small multiples (rows = land cover in 2014, columns = outcome), burned vs matched with 95% bands.
- F4: distance bands 5-15 and 15+ merged into 5+; values labelled; n in the axis labels.
- F5: like-for-like comparison by fire history; pre-2015 marked as similar by design.
- F6: alluvial (flow) diagram, burned forest vs matched forest; top-path table kept as text backup.
