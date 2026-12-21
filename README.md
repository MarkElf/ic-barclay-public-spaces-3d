# InterContinental New York Barclay — Public Spaces Existing Conditions 3D Report (v5)

Interactive WebGL2 3D viewer and Existing Conditions Report covering the 1st Floor & Mezzanine public spaces (**Upgraded Model v5**, built with Sculta watertight parametric assets and Blender 5.3).

## What Was Fixed in v5 (Forensic Audit)
- **Zero Floating EXIT Signs:** Replaced hardcoded sign coordinates with real door-header detection (`MZ_Door_Headers`) — all 10 illuminated red EXIT signs mount flush across actual Mezzanine door headers.
- **Removed Doorway-Crossing / Floating Trim Bars:** Deleted `MZ_Arch_Ballroom_Trim` and `1F_Arch_Salon_Trim` (procedural wall shader handles wainscot/baseboard/chair rail strictly on real wall faces).
- **Grand Stair Full Span + Solid Landings:** Spans exact `-2.82..+5.20` with a solid 1st-floor marble landing pad, seamless Mezzanine top threshold landing, East Atrium fascia cleared out of the stair mouth (`Z=-6.66..-3.00`), and plumb vertical-sheared filigree balustrades.
- **Collision & Mirror Cleanup:** Removed Empire Ballroom North window-blocking mirrors (kept verified solid-pier mirrors only), trimmed parquet aprons strictly inside ballroom carpets, removed 3 stray beige seat-back panels intersecting the Mezzanine Atrium rim, and cleared the overlapping `v2` seating cluster under the Lobby Breakout Chesterfield banquette.
- **Solid Building Shell Default & Anti-Z-Fighting:** `Hide BOH` now defaults **OFF** so 2nd-floor exterior/BOH corridors outside the Grand Ballroom stay solid on load; added `POLYGON_OFFSET_FILL` on slabs and tightened depth frustum (`near=0.45, far=260`).
