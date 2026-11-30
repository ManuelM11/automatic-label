# Automatic labeling: SAM3 pre-annotation → Roboflow

Pre-annotates images with **SAM3** from short text phrases, uploads the result to Roboflow
and leaves it ready to be fixed by hand over there. It was built for images with many small,
touching objects (the example configuration labels chicken pieces on a conveyor belt), where
the corrected dataset is then used to train a detector.

## Flow

1. `preview`: one image, saved as original | segmentation, to tune the parameters by eye.
2. `label`: SAM3 segments every piece and exports images + polygons to `data/<project>/`.
3. `upload`: sends `data/<project>/` to a Roboflow project, as pre-annotations in their own
   batch.
4. In Roboflow: assign the batch to an annotation job, fix the labels (delete false ones,
   draw missing ones, split fused ones) and approve them into the dataset.

```bash
uv sync
cp .env-template .env                       # fill in the keys
# put the images in imgs/ (or point paths.images of configs/labeling.yaml elsewhere)
./main.sh preview                           # one image -> outputs/<image>.jpg
./main.sh --limit 3                         # try with a few -> data/<project>/
./main.sh --redo                            # all of them
./main.sh upload <project> --dry-run        # what it would upload
./main.sh upload <project>
```

`./main.sh <command>` is the same as `uv run main.py <command>`; with no command it runs
`label`. On Windows run `./main.sh` from Git Bash, or use `uv run main.py` in PowerShell.

## How to run each thing

Everything is run from the project root.

| What | Command | Result |
|---|---|---|
| Install the environment | `uv sync` | `.venv/` with torch (CUDA), transformers and roboflow |
| Try the detection on one image | `./main.sh preview` | `outputs/<image>.jpg`: original and segmentation side by side |
| Try it on a specific image | `./main.sh preview imgs/some.jpg --background black` | same, masks over black |
| Label a few images | `./main.sh --limit 3` | `data/<project>/` with 3 images |
| Label every image | `./main.sh --redo` | `data/<project>/`, replacing the previous run |
| Label in YOLO-seg format | `./main.sh --format yolo_seg --project my-yolo` | `data/my-yolo/` to train directly |
| Change parameters for one run | `./main.sh --confidence 0.3 --grid 3 3` | overrides the YAML for that run |
| Use another configuration file | `./main.sh --config other.yaml` | every value comes from that YAML |
| See what would be uploaded | `./main.sh upload <project> --dry-run` | nothing is sent |
| Upload to Roboflow | `./main.sh upload <project>` | images + annotations in the Roboflow project |
| List the Roboflow projects | `./main.sh list --side dest` | slug, type and image count of each one |
| Help for any command | `uv run main.py label --help` | every parameter |

`<project>` is the folder under `data/` (`export.project`, today `trutro-ala-sam3`).

Where things go:

- Images to label: `imgs/` (subfolders included), or `paths.images` / `--images`.
- Previews: `outputs/`.
- Generated datasets: `data/<project>/<split>/` plus `data/<project>/manifest.json`.

Uploading to a project that already exists: set `export.upload_as` to its slug (take it
from `./main.sh list --side dest`). `label` stores it in the manifest and `upload` sends
the dataset there; `--as <slug>` overrides it for one upload. With `upload_as: null` the
dataset goes to a project named like `export.project`, created if missing. Before
uploading, check that the class names (the keys of `sam3.prompts`) and
`export.project_type` match the project: an unknown class name becomes a new class.

Knowing which images were already corrected: with `export.needs_review: true` the upload
goes as pre-annotations into the batch named in `export.batch`, and the images wait there
unassigned instead of entering the dataset. In Roboflow, assign the batch to an annotation
job, fix each image and approve it: approved images move to the dataset, so whatever is
still in the batch or in the job has not been corrected yet. With `needs_review: false` the
images go straight into the dataset split.

Your own values (project names, paths, batch) can live in `configs/labeling.local.yaml`: it
is not committed and is used instead of `configs/labeling.yaml` when it exists.

The migration commands (`download`, `unannotated`, `verify`) are described at the end.

## How the detection works

For each image SAM3 runs on the full image plus a grid of overlapping, zoomed tiles, once
per phrase of each class. All the candidates are then fused:

- A piece cut by the inner edge of a tile is dropped: another zone sees it whole.
- "Double" masks, which fused two or more pieces into one, are dropped.
- The same piece seen in several passes is kept once, with its best score.

Images where nothing is detected are not exported; they are listed at the end.

## What to tune in `configs/labeling.yaml`

| If this happens | Change |
|---|---|
| Pieces are missing | lower `sam3.confidence`, or `tiling.grid: [3, 3]` |
| Pieces of a different look are missing | add phrases to `sam3.prompts` |
| False chunks appear | raise `sam3.confidence` |
| Polygons are too coarse | lower `export.simplify` |
| The class has another name in Roboflow | rename the key under `sam3.prompts` |
| Fused pieces survive, or good ones are dropped | the advanced values under `merging` |

`tiling.overlap` must be larger than the biggest piece, as a fraction of the tile side.

Every value except the phrases and the advanced `merging`/`edge_margin` ones can also be
passed as a parameter, e.g. `./main.sh --format yolo_seg --grid 3 3 --confidence 0.3`. The
full list is in the header of `main.sh`.

`label` writes `data/<project>/<split>/` and `data/<project>/manifest.json`, which also
keeps the configuration the dataset was generated with. An existing `data/<project>/` is
only replaced with `--redo`.

- `export.format: coco`: images + `_annotations.coco.json`. This is what `upload` sends.
- `export.format: yolo_seg`: `images/`, `labels/<image>.txt` and `data.yaml`, to train
  directly; `upload` does not handle it.

## Keys (`.env`)

| Variable | For |
|---|---|
| `HF_TOKEN` | downloading `facebook/sam3` (gated). Not needed if the machine is logged in with `uv run hf auth login`. |
| `ROBOFLOW_WORKSPACE_DEST`, `ROBOFLOW_API_KEY_DEST` | `upload` and `verify` |
| `ROBOFLOW_WORKSPACE_SOURCE`, `ROBOFLOW_API_KEY_SOURCE` | only the migration commands |

`.env`, `imgs/`, `outputs/` and `data/` are not committed.

## Structure

```
main.py, main.sh         entry points
pyproject.toml, uv.lock  environment, managed with uv (torch from the CUDA 12.8 index)
configs/                 tunable parameters (YAML)
  labeling.yaml            paths, SAM3, tiling, merging and export
  migration.yaml           data folder, license, workers, retries
src/
  domain/                Detection, tiling, DetectionMerger, Manifest, Project: pure logic
  ports/                 the contracts (abstract classes) the use cases depend on
  application/           use cases: PieceDetector, AutoLabeler, Previewer, migration ones
  adapters/              implementations of the contracts
    sam3/                  Sam3Segmenter
    coco/                  CocoExporter, CocoExportedDataset
    yolo_seg/              YoloSegExporter
    filesystem/            FolderImageSource, FolderExporter (shared exporter base)
    roboflow/              RoboflowWorkspace, RoboflowConnector, Credentials
    cli/                   arguments and command dispatch
  config/                YAML loading, .env, and the Container that picks the adapters
  utils/                 file helpers
```

Hexagonal architecture: `domain`, `ports` and `application` never import from `adapters`
or `config`. Use cases receive contracts; `src/config/container.py` is the only place that
decides which adapter fulfils each one.

| Contract (`src/ports/`) | Adapters today | To add another |
|---|---|---|
| `Segmenter` | `Sam3Segmenter` | another model: implement `classes`, `passes_per_image`, `segment` |
| `DatasetExporter` | `CocoExporter`, `YoloSegExporter` | subclass `FolderExporter`, pick it in the `Container` |
| `ImageSource` | `FolderImageSource` | e.g. images pulled from a platform |
| `DatasetWorkspace`, `WorkspaceConnector` | `RoboflowWorkspace`, `RoboflowConnector` | e.g. CVAT |
| `ExportedDataset` | `CocoExportedDataset` | another download format |

Code style: classes in PascalCase, methods and functions in camelCase, variables and
attributes in snake_case.

## Dataset migration (secondary tool)

Roboflow does not transfer projects between workspaces. With these commands the images and
annotations are downloaded from a source workspace and uploaded to a destination one.
**Versions do not travel**: they have to be regenerated at the destination.

Fill in both sides in `.env` first: `ROBOFLOW_WORKSPACE_SOURCE` / `ROBOFLOW_API_KEY_SOURCE`
and `ROBOFLOW_WORKSPACE_DEST` / `ROBOFLOW_API_KEY_DEST`. The workspace id is the one in the
URL, `app.roboflow.com/<id>`; each key comes from *Settings > API Keys* of its workspace.

```bash
uv run main.py list                               # projects at the source
uv run main.py list --side dest                   # and at the destination
uv run main.py download my-project-ab1cd          # -> data/my-project-ab1cd/
uv run main.py unannotated my-project-ab1cd       # adds data/my-project-ab1cd/unannotated/
uv run main.py upload my-project-ab1cd --dry-run  # what it would upload
uv run main.py upload my-project-ab1cd --as my-project
uv run main.py verify my-project-ab1cd --as my-project
```

What is migrated and what is not:

- **Yes:** everything annotated *today*, whether or not it is in a version, with its
  polygons, classes and split (train/valid/test). Images are uploaded with their original
  name.
- **Annotated with no split** (annotated but never added to the dataset): goes to train in
  the `migration-no-split` batch, to be relocated by hand.
- **No:** unannotated images, versions and models trained in Roboflow. Unannotated images
  can be downloaded separately with `unannotated`; `upload` does not touch them.

Roboflow may append a suffix to the slug of a new project: use the real slug with `--as` in
`verify`. The project is created by this tool instead of the SDK's "get or create", which
can treat a missing project as existing.

## License

Apache License 2.0. See [LICENSE](LICENSE).
