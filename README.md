# InterContinental New York Barclay — Public Spaces Existing Conditions 3D Report (v10)

Self-contained WebGL2 viewer and existing-conditions report for the 1st floor and mezzanine public spaces.
Live: https://markelf.github.io/ic-barclay-public-spaces-3d/

## What changed in v10
- **Concierge rebuilt from the Dec 14, 2026 photos and GA-100-01.** Damask panels sit flat on the wall between brass strips. The lit bookcase moved to the east wall, where the plan and lobby photo 03 show it. One arched screen line in two halves replaces the two free-standing screens. Desks, leather chairs, credenza, wood pilasters, wainscot and framed pieces added.
- **Lobby.** The tufted banquette is now the back-to-back oval in the photos, centred on its rug. The east wall console and wing chairs are modelled. The marble checkerboard continues into the east elevator hall.
- **Misread furniture corrected.** 35 tables had been modelled as seat cushions, three wall banquettes as tables and two ramps as benches.
- **Textures are always on.** The toggle is gone.

## What changed in v9
- **Elevators rebuilt.** The solid blocks are now shafts with doors, frames and cars: 9 openings per floor, laid out from GA-200-01 and GA-100-01.
- **Mezzanine walls checked against GA-200-01.** Walls that v7 had dropped are back: both elevator banks, the west service stair, the closets by the restrooms, the ballroom storage rooms and several back-of-house rooms. False diagonal and wavy walls at the stairs are gone.
- **Doors.** 81 mezzanine door openings were redrawn from the plan so doors, frames and headers line up with their walls. Most double doors had no header before.
- **Floors.** Finishes meet in straight lines at walls and doorways instead of a saw-tooth edge.
- **Misread furniture removed.** Door leaves, door swings, window frames and stair treads had been modelled as chairs and tables.

## What changed in v8
- **Finishes matched to the Dec 14–16, 2026 Procore photos.** Washed-out rendering fixed. Carpets, damask, chinoiserie, grasscloth and marble recoloured per room. The ballroom "parquet" border was striated woven carpet and is now shown that way.
- **New Carpet toggle.** Default view is existing conditions. Turned on, it shows the CUK14811 rug sizes, borders, seam lines, roll numbers and the 2" stair nose strips. Patterns and colours are indicative; use the shop drawings for ordering or layout.
- **Ceilings and fixtures corrected** from GA-210-02, GA-220-01, GA-230-04 and photos:

| Room | v7 | v8 |
|---|---|---|
| Grand Ballroom | 6 trays, 6 chandeliers | 4 trays, 16 chandeliers |
| Empire Ballroom | 3 trays, mirrors on one wall | 2 trays, mirror bays and sconces on all walls |
| Barclay Salon | 3 crystal rings | 6 crystal rings (2 × 3) |
| Morgan | 2 chandeliers | 3 (photos) |
| Rockefeller / Vanderbilt / Astor | 2 chandeliers each | 3 / 2 / 4 per GA-230-04, **unverified** |
| Lobby Breakout | Baby grand piano | Upright piano |

- **Field dimensions checked against the model.** 11'-5" lobby floor and 8'-0" landing agree within 1". The 7'-0" top-of-stair opening does not (model about 7'-9") and is flagged.
- **Notes** c24–c32 added; c2, c5, c12, c14, c15, c16 and c18 corrected.

## Known limits
- The 1st floor is modelled flat. The steps and ramps up to the Parlour and Club Lounge are not modelled.
- Concierge furniture sizes, panel seams and artwork are read from photos and the plan, not measured.
- Walls come from the schematic-design plans, not a survey. Elevator door and frame finishes are neutral placeholders; they were not photographed.
- The Club Lounge partitions follow GA-100-01 and are not confirmed in the field.
- Rockefeller, Vanderbilt and Astor floors are **hatched** because no photo of their existing carpet exists yet.
- Rockefeller, Vanderbilt and Astor chandeliers, and all suite sconces, are placed from the **proposed** ceiling plan GA-230-04. The existing fixtures were not photographed.
- Mirror-bay spacing, existing rug edges and defect pins marked "approximate" are not surveyed.
- Not for dimensional take-off. Verify in the field.

## Rebuild
`tools/build_v10.py` regenerates the v10 GLB and the embedded model from the v7 GLB (Python 3 and numpy):

```
python tools/build_v10.py <v7.glb> <v10.glb> index.html
```
