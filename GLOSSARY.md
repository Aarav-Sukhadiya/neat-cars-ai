# Glossary

Domain terms used in the code, docs and architecture reviews.

**Track catalog**: the tracks listed in `config/track_config.json`. A track's *id* is its position in the list; its *key* is its name in the file. `TrackCatalog` in `src/tracks.py`.

**Track entry**: one track's fields in the catalog (`image`, `mask`, `checkpoints`, `start_pos`, `start_angle`, `max_frames`, `name`). See docs/TRACKS.md.

**Loaded track**: a track entry with its images and checkpoints loaded, ready to drive. `LoadedTrack` in `src/tracks.py`.

**Mask**: the collision image of a track. Defaults to the visual image.

**Wall rule**: a mask pixel is a wall when its red channel is above 200, so white and red are walls and black, grey and blue are road.

**Wall map**: the wall rule applied to a whole mask: an `(H, W)` array, 255 = wall, 0 = road. What the raycaster and the physics read every frame.

**Start pose**: where every car starts: `start_pos` (the car's centre) and `start_angle`.
